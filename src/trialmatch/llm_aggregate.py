"""Agrégation LLM des labels de critères en scores d'essai (inspirée de TrialGPT-Ranking) :

`uv run python -m trialmatch.llm_aggregate --split trec2022 \
    --criteria results/<fichier critère>.jsonl --i-froze-the-policy`

Pour chaque paire patient-essai du split : un appel au même modèle, mêmes paramètres client
(`llm.OpenRouterClient`), avec le prompt `prompts/agg_llm.md` (note, titre, critères avec type,
label prédit et justification courte). Sortie JSON stricte {relevance 0..100, eligibility
-100..100, rationale}. Résultats dans results/agg-<variante>-<split>.jsonl (variante = nom du
fichier critère sans « -<split>-rep<k> »), une ligne par paire. Reprise : les paires déjà
réussies sont sautées, celles en erreur retentées.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .data import load_split
from .evaluate import read_results
from .llm import DEFAULT_MODEL, OpenRouterClient
from .run import PROMPTS_DIR, RESULTS_DIR, check_split

PROMPT_PATH = PROMPTS_DIR / "agg_llm.md"
RATIONALE_MAX = 300  # caractères de justification du critère repris dans le prompt
LABELS = ("met", "unmet", "unknown", "not_applicable")


class AggJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relevance: int = Field(ge=0, le=100)
    eligibility: int = Field(ge=-100, le=100)
    rationale: str = Field(max_length=3000)


def agg_schema() -> dict:
    props = {
        "relevance": {"type": "integer", "description": "0 to 100."},
        "eligibility": {"type": "integer", "description": "-100 to 100."},
        "rationale": {"type": "string", "description": "Two or three short sentences."},
    }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def parse_agg(raw: str | None) -> AggJudgment:
    if not raw:
        raise ValueError("contenu vide")
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("JSON non objet")
    return AggJudgment.model_validate(data)


# --- construction du prompt --------------------------------------------------------
def _clip(s, n: int = RATIONALE_MAX) -> str:
    s = " ".join(str(s).split()) if isinstance(s, str) else ""
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def format_criteria(g: pd.DataFrame) -> str:
    """g : critères d'une paire (ordre du fichier) avec colonnes criterion_type, criterion_text,
    label, rationale. Un label absent ou invalide (appel en échec) est présenté comme unknown."""
    out = []
    for ctype, title in (("inclusion", "Inclusion criteria"), ("exclusion", "Exclusion criteria")):
        s = g[g.criterion_type == ctype]
        if s.empty:
            continue
        out.append(f"{title}:")
        for i, r in enumerate(s.itertuples(index=False), 1):
            lab = r.label if isinstance(r.label, str) and r.label in LABELS else None
            out.append(f"{i}. {' '.join(str(r.criterion_text).split())}")
            if lab is None:
                out.append("   Assessment: unknown (no valid assessment available)")
            else:
                why = _clip(r.rationale)
                out.append(f"   Assessment: {lab}" + (f". Reason: {why}" if why else ""))
        out.append("")
    return "\n".join(out).rstrip()


def render(template: str, note: str, trial_title: str, criteria: str) -> str:
    return (template.replace("{{trial_title}}", str(trial_title)).replace("{{note}}", str(note))
            .replace("{{criteria}}", criteria))


def build_pairs(crit: pd.DataFrame, res: pd.DataFrame, template: str) -> list[dict]:
    """crit : lignes du split ; res : résultats critère indexés par annotation_id (read_results).
    Lève si un critère n'a pas de résultat. Une entrée par paire (patient_id, trial_id), triées."""
    missing = set(crit.annotation_id) - set(res.index)
    if missing:
        raise ValueError(f"{len(missing)} critère(s) sans résultat dans le fichier critère (passe incomplète)")
    d = crit.assign(label=res["label"].reindex(crit.annotation_id).to_numpy(),
                    rationale=res["rationale"].reindex(crit.annotation_id).to_numpy())
    pairs = []
    for (pid, tid), g in d.sort_values("annotation_id").groupby(["patient_id", "trial_id"], sort=True):
        pairs.append({"patient_id": pid, "trial_id": tid,
                      "prompt": render(template, g.note.iloc[0], g.trial_title.iloc[0], format_criteria(g))})
    return pairs


# --- appel ----------------------------------------------------------------------------
def aggregate_call(client: OpenRouterClient, prompt: str) -> dict:
    """Un appel avec les paramètres du client (`_payload`), schéma remplacé par celui de
    l'agrégation ; si la sortie n'est pas valide, un nouvel essai (comme `judge`)."""
    payload = client._payload([{"role": "user", "content": prompt}], False)
    if payload["response_format"].get("type") == "json_schema":
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "trial_scores", "strict": True, "schema": agg_schema()}}
    out = {"relevance": None, "eligibility": None, "rationale": None, "model": client.model,
           "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cost": 0.0,
           "attempts": 0, "error": None, "raw": None}
    t0 = time.perf_counter()
    try:
        for _ in range(2):
            body = client._post(payload)
            out["attempts"] += 1
            u = body.get("usage") or {}
            out["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            out["completion_tokens"] += int(u.get("completion_tokens") or 0)
            out["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            out["cost"] += float(u.get("cost") or 0.0)
            out["model"] = body.get("model", out["model"])
            raw = (body["choices"][0].get("message") or {}).get("content")
            try:
                j = parse_agg(raw)
                out.update(relevance=j.relevance, eligibility=j.eligibility, rationale=j.rationale,
                           error=None, raw=None)
                break
            except (ValueError, ValidationError) as e:
                out.update(error=f"sortie invalide: {str(e)[:300]}", raw=raw)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    out["latency_s"] = round(time.perf_counter() - t0, 3)
    return out


# --- fichiers ---------------------------------------------------------------------------
def variant_name(criteria_path: Path, split: str) -> str:
    stem = criteria_path.name.removesuffix(".jsonl")
    v = re.sub(rf"-{re.escape(split)}-rep\d+$", "", stem)
    if v == stem:
        raise SystemExit(f"nom de fichier critère inattendu pour le split {split} : {criteria_path.name}")
    return v


def output_path(criteria_path: Path, split: str, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / f"agg-{variant_name(criteria_path, split)}-{split}.jsonl"


def done_keys(path: Path) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    keys.add((r["patient_id"], r["trial_id"]))
    return keys


def read_agg(path: Path) -> pd.DataFrame:
    """Dernière ligne par paire, une ligne réussie primant sur une erreur."""
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["_ok"] = df["error"].isna()
    df = df.reset_index().sort_values(["_ok", "index"]).drop_duplicates(["patient_id", "trial_id"], keep="last")
    return df.drop(columns=["_ok", "index"]).set_index(["patient_id", "trial_id"]).sort_index()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_pairs(client, pairs: list[dict], path: Path, meta: dict, concurrency: int) -> list[dict]:
    path.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(path)
    todo = [p for p in pairs if (p["patient_id"], p["trial_id"]) not in skip]
    print(f"{path.name} : {len(pairs) - len(todo)} déjà faites, {len(todo)} à faire", flush=True)
    lock = threading.Lock()
    out: list[dict] = []
    with path.open("a") as f, ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(aggregate_call, client, p["prompt"]): p for p in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            p = futs[fut]
            rec = {"patient_id": p["patient_id"], "trial_id": p["trial_id"], **meta, **fut.result()}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                out.append(rec)
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--criteria", type=Path, required=True, help="fichier de résultats critère (trialmatch.run)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="défaut : results/agg-<variante>-<split>.jsonl")
    ap.add_argument("--pairs", nargs="*", default=None, metavar="PATIENT:TRIAL",
                    help="restreindre à ces paires (essai de format)")
    ap.add_argument("--i-froze-the-policy", dest="froze", action="store_true",
                    help="obligatoire pour les splits gardés (heldout, trec2021, trec2022)")
    a = ap.parse_args(argv)
    check_split(a.split, a.froze)  # avant toute lecture du split
    out = a.out or output_path(a.criteria, a.split)
    variant_name(a.criteria, a.split)  # vérifie que le fichier critère correspond au split

    crit = load_split(a.split)
    if a.pairs:
        keep = {tuple(s.split(":", 1)) for s in a.pairs}
        crit = crit[[(p, t) in keep for p, t in zip(crit.patient_id, crit.trial_id)]]
        if crit.groupby(["patient_id", "trial_id"]).ngroups != len(keep):
            raise SystemExit("paire(s) demandée(s) absente(s) du split")
    template = PROMPT_PATH.read_text()
    pairs = build_pairs(crit, read_results(a.criteria), template)
    meta = {"split": a.split, "criteria_file": a.criteria.name, "criteria_sha256": sha256_file(a.criteria),
            "prompt_sha256": hashlib.sha256(template.encode()).hexdigest()}
    client = OpenRouterClient(model=a.model)
    new = run_pairs(client, pairs, out, meta, a.concurrency)
    if new:
        cost = sum(r["cost"] for r in new)
        errs = sum(1 for r in new if r["error"])
        print(f"appels={len(new)} erreurs={errs} coût={cost:.4f}$ (={cost / len(new):.5f}$/paire) -> {out}")
    else:
        print("rien à faire")


if __name__ == "__main__":
    main(sys.argv[1:])
