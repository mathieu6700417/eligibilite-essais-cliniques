"""Exécution d'un prompt sur un split :
`uv run python -m trialmatch.run --split dev --prompt v1 --reps 3 [--limit N] [--concurrency 8]`.

Les splits heldout, trec2021 et trec2022 (tests externes TREC) sont réservés à une passe unique après
gel de la politique : ils sont refusés sans le flag explicite `--i-froze-the-policy`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .data import ROOT, load_split
from .llm import DEFAULT_MODEL, OpenRouterClient

PROMPTS_DIR = ROOT / "prompts"
POLICY_PATH = ROOT / "policies" / "policy.md"
POLICY_SLOT = "{{policy}}"
RESULTS_DIR = ROOT / "results"
SPLITS = ("dev", "heldout")  # splits du rapport principal (trialmatch.report)
GUARDED_SPLITS = ("heldout", "trec2021", "trec2022")  # passe unique après gel de la politique
ALL_SPLITS = (*SPLITS, "trec2021", "trec2022")


class HeldoutGuardError(SystemExit):
    pass


def check_split(split: str, froze_policy: bool) -> None:
    """Garde-fou : heldout, trec2021 et trec2022 interdits sans --i-froze-the-policy."""
    if split not in ALL_SPLITS:
        raise SystemExit(f"split inconnu : {split!r}")
    if split in GUARDED_SPLITS and not froze_policy:
        raise HeldoutGuardError(
            f"refus : --split {split} est réservé à une passe unique après gel de la politique. "
            "Ajoutez --i-froze-the-policy si (et seulement si) c'est le cas."
        )


def model_slug(model: str) -> str:
    return model.replace("/", "-").replace(":", "-")


def output_path(prompt: str, model: str, split: str, rep: int, results_dir: Path = RESULTS_DIR,
                policy_tag: str | None = None) -> Path:
    """policy_tag (empreinte de policies/policy.md) : une révision de la politique produit de
    nouveaux fichiers au lieu de reprendre ceux de la version précédente."""
    run_name = f"{prompt}-p{policy_tag}" if policy_tag else prompt
    return results_dir / f"{run_name}-{model_slug(model)}-{split}-rep{rep}.jsonl"


def policy_tag(policy_path: Path = POLICY_PATH) -> str:
    return hashlib.sha256(policy_path.read_bytes()).hexdigest()[:8]


def load_template(prompt: str, prompts_dir: Path = PROMPTS_DIR, policy_path: Path = POLICY_PATH) -> tuple[str, bool]:
    """Lit prompts/<prompt>.md. Si le gabarit contient {{policy}}, y injecte le texte intégral de
    policies/policy.md (seule source de la politique) et active le champ route.
    Renvoie (gabarit, with_route)."""
    template = (prompts_dir / f"{prompt}.md").read_text()
    if POLICY_SLOT not in template:
        return template, False
    return template.replace(POLICY_SLOT, policy_path.read_text().strip()), True


def render(template: str, row) -> str:
    out = template
    for k in ("trial_title", "criterion_type", "criterion_text", "note"):
        out = out.replace("{{" + k + "}}", str(row[k]))
    return out


def done_ids(path: Path) -> set[int]:
    """annotation_id déjà traités sans erreur (les lignes en erreur seront retentées)."""
    ids: set[int] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    ids.add(int(r["annotation_id"]))
    return ids


def result_record(row, res, rep: int, prompt: str) -> dict:
    j = res.judgment
    return {
        "annotation_id": int(row["annotation_id"]),
        "patient_id": row["patient_id"],
        "rep": rep,
        "prompt": prompt,
        "model": res.model,
        "label": j.label if j else None,
        "rationale": j.rationale if j else None,
        "evidence": j.evidence_sentences if j else None,
        "route": j.route if j else None,
        "latency_s": round(res.latency_s, 3),
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "reasoning_tokens": res.reasoning_tokens,
        "cost": res.cost,
        "attempts": res.attempts,
        "error": res.error,
        "raw": None if j else res.raw,
    }


def run_rep(client, df, template: str, path: Path, rep: int, prompt: str, concurrency: int,
            with_route: bool = False) -> list[dict]:
    path.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(path)
    todo = [r for _, r in df.iterrows() if int(r["annotation_id"]) not in skip]
    print(f"[rep{rep}] {path.name} : {len(skip)} déjà faits, {len(todo)} à faire", flush=True)
    lock = threading.Lock()
    out: list[dict] = []
    with path.open("a") as f, ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(client.judge, render(template, r), with_route): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = result_record(futs[fut], fut.result(), rep, prompt)
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                out.append(rec)
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--i-froze-the-policy", dest="froze", action="store_true",
                    help="obligatoire pour --split heldout / trec2021 / trec2022 (passe unique après gel de la politique)")
    a = ap.parse_args(argv)
    check_split(a.split, a.froze)  # avant toute lecture du split

    template, with_route = load_template(a.prompt)
    tag = policy_tag() if with_route else None
    if tag:
        print(f"politique injectée : {POLICY_PATH.name} (sha256 {tag}) ; champ route activé")
    df = load_split(a.split)
    if a.limit:
        df = df.head(a.limit)
    client = OpenRouterClient(model=a.model)
    new: list[dict] = []
    for rep in range(1, a.reps + 1):
        new += run_rep(client, df, template, output_path(a.prompt, a.model, a.split, rep, policy_tag=tag),
                       rep, a.prompt, a.concurrency, with_route)
    if new:
        cost = sum(r["cost"] for r in new)
        errs = sum(1 for r in new if r["error"])
        n_full = len(load_split(a.split)) if a.limit else len(df)
        per = cost / len(new)
        print(f"appels={len(new)} erreurs={errs} coût={cost:.4f}$ "
              f"(={per:.5f}$/paire ; estimation split complet ({n_full} paires) : "
              f"x1 = {per * n_full:.2f}$, x3 reps = {per * n_full * 3:.2f}$)")
    else:
        print("rien à faire")


if __name__ == "__main__":
    main(sys.argv[1:])
