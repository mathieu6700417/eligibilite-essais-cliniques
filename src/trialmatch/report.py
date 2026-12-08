"""Rapport dev / heldout : `uv run python -m trialmatch.report` -> results/REPORT.md.

Lit les résultats existants (aucun appel réseau) : V1 (`v1-<modèle>-<split>-rep*.jsonl`),
V3 (`v3-p<empreinte politique>-<modèle>-<split>-rep*.jsonl`) et gpt4_label du jeu de données.
Métriques sur le vote majoritaire des répétitions, mêmes fonctions que trialmatch.evaluate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev
from .data import load_split
from .llm import DEFAULT_MODEL
from .run import RESULTS_DIR, SPLITS, model_slug, policy_tag

SYSTEMS = ("V1", "V3", "GPT-4")
PAIRS = (("V1", "V3"), ("V3", "GPT-4"), ("V1", "GPT-4"))


# --- calcul -------------------------------------------------------------------
def run_files(results_dir: Path, run_name: str, split: str) -> list[Path]:
    return sorted(results_dir.glob(f"{run_name}-{split}-rep*.jsonl"))


def load_llm(files: list[Path], gold: pd.DataFrame) -> dict | None:
    """Vote majoritaire, routes, coût et latence d'un run à répétitions ; None si aucun fichier."""
    if not files:
        return None
    runs = ev.group_runs(files)
    (run,) = runs.values()
    reps = run["reps"]
    keys = sorted(reps)
    ids = sorted(set().union(*[set(reps[k].index) for k in keys]) & set(gold.index))
    labels = pd.DataFrame({k: reps[k]["label"] for k in keys}).reindex(ids)
    routes = pd.DataFrame({k: reps[k]["route"] if "route" in reps[k] else None for k in keys}).reindex(ids)
    vote = labels.apply(lambda r: ev.majority_vote(r.tolist()), axis=1)
    route = pd.Series({a: ev.vote_route(labels.loc[a].tolist(), routes.loc[a].tolist(), vote.loc[a])
                       for a in ids}, dtype=object)
    recs = pd.concat([reps[k] for k in keys])
    complete = labels.dropna()
    g = gold.gold.loc[ids]
    rep_acc = [float((labels[k] == g).where(labels[k].notna()).mean()) for k in keys]
    return {
        "vote": vote, "route": route, "n_reps": len(keys),
        "cost": float(recs["cost"].fillna(0).sum()),
        "latency": float(recs["latency_s"].median()),
        "errors": int(recs["error"].notna().sum()),
        "changed": float((complete.nunique(axis=1) > 1).mean()) if len(complete) else float("nan"),
        "rep_acc": rep_acc,
    }


def metrics(gold: pd.DataFrame, pred: pd.Series, route: pd.Series | None = None) -> dict:
    d = gold.assign(pred=pred.reindex(gold.index)).dropna(subset=["pred"])
    correct = (d.gold == d.pred).to_numpy()
    lo, hi = ev.bootstrap_ci(correct, d.patient_id.to_numpy())
    elim = sum(ev.is_eliminating(t, g, p) for t, g, p in zip(d.criterion_type, d.gold, d.pred))
    by_type = {t: float((s.gold == s.pred).mean()) for t, s in d.groupby("criterion_type")}
    wrong = d[~correct]
    errs = Counter(zip(wrong.criterion_type, wrong.gold, wrong.pred))
    top_errors = sorted(errs.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    out = {"n": len(d), "patients": d.patient_id.nunique(), "acc": float(correct.mean()), "ci": (lo, hi),
           "kappa": ev.cohen_kappa(d.gold, d.pred), "errors": int((~correct).sum()), "elim": int(elim),
           "by_type": by_type, "top_errors": top_errors, "n_unknown": int((d.pred == "unknown").sum())}
    if route is not None:
        r = route.reindex(d.index)[d.pred == "unknown"]
        out["routes"] = {k: int((r == k).sum()) for k in ("ask_site", "human_review")}
        out["routes"]["absente"] = int(r.isna().sum())
    return out


def collect(results_dir: Path, golds: dict[str, pd.DataFrame], model: str, ptag: str) -> dict:
    """{split: {"gold": df, "systems": {nom: {"pred", "m", "llm"}}, "mcnemar": {(a, b): dict}}}."""
    slug = model_slug(model)
    names = {"V1": f"v1-{slug}", "V3": f"v3-p{ptag}-{slug}"}
    out = {}
    for split, gold in golds.items():
        gold = gold.set_index("annotation_id").sort_index() if "annotation_id" in gold else gold
        systems = {}
        for s in ("V1", "V3"):
            llm = load_llm(run_files(results_dir, names[s], split), gold)
            if llm is not None:
                systems[s] = {"pred": llm["vote"], "llm": llm,
                              "m": metrics(gold, llm["vote"], llm["route"] if s == "V3" else None)}
        systems["GPT-4"] = {"pred": gold.gpt4_label, "llm": None, "m": metrics(gold, gold.gpt4_label)}
        mc = {}
        for a, b in PAIRS:
            if a in systems and b in systems:
                x, y = systems[a]["pred"].dropna(), systems[b]["pred"].dropna()
                common = x.index.intersection(y.index)
                g = gold.gold.loc[common]
                mc[(a, b)] = ev.mcnemar(x.loc[common] == g, y.loc[common] == g) | {"n": len(common)}
        out[split] = {"gold": gold, "systems": systems, "mcnemar": mc}
    return out


# --- rendu ----------------------------------------------------------------------
def pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


def cell(data: dict, split: str, system: str, f) -> str:
    s = data.get(split, {}).get("systems", {}).get(system)
    if s is None:
        return "absent"
    try:
        return f(s["m"], s["llm"])
    except (KeyError, TypeError):
        return "n/a"


ROWS = (
    ("Pairs (patients)", lambda m, l: f"{m['n']} ({m['patients']})"),
    ("Accuracy, %", lambda m, l: pct(m["acc"])),
    ("95% CI (patient bootstrap)", lambda m, l: f"{pct(m['ci'][0])}–{pct(m['ci'][1])}"),
    ("Cohen's kappa", lambda m, l: f"{m['kappa']:.3f}"),
    ("Accuracy, inclusion, %", lambda m, l: pct(m["by_type"].get("inclusion", float("nan")))),
    ("Accuracy, exclusion, %", lambda m, l: pct(m["by_type"].get("exclusion", float("nan")))),
    ("Errors", lambda m, l: str(m["errors"])),
    ("Errors that exclude the patient", lambda m, l: str(m["elim"])),
    ("Predicted unknown", lambda m, l: str(m["n_unknown"])),
    ("Repetitions", lambda m, l: str(l["n_reps"]) if l else "—"),
    ("Accuracy per repetition, %", lambda m, l: " / ".join(pct(a) for a in l["rep_acc"]) if l else "—"),
    ("Pairs whose label varies across reps, %", lambda m, l: pct(l["changed"]) if l else "—"),
    ("Failed calls", lambda m, l: str(l["errors"]) if l else "—"),
    ("Cost, $ (all reps)", lambda m, l: f"{l['cost']:.2f}" if l else "—"),
    ("Median latency, s", lambda m, l: f"{l['latency']:.1f}" if l else "—"),
)


def findings(data: dict) -> list[str]:
    """Constats factuels générés à partir des chiffres (pas de rédaction manuelle)."""
    out = []
    for split in data:
        sy, mc = data[split]["systems"], data[split]["mcnemar"]
        if "V1" in sy and "V3" in sy:
            a, b = sy["V1"]["m"], sy["V3"]["m"]
            m = mc[("V1", "V3")]
            out.append(f"{split}: V3 {pct(b['acc'])}% vs V1 {pct(a['acc'])}% "
                       f"({100 * (b['acc'] - a['acc']):+.1f} points); V3 right/V1 wrong on {m['b_only']} pairs, "
                       f"the reverse on {m['a_only']} (McNemar p = {fmt_p(m['p'])}).")
        if "V3" in sy:
            a, b = sy["V3"]["m"], sy["GPT-4"]["m"]
            m = mc[("V3", "GPT-4")]
            out.append(f"{split}: V3 {pct(a['acc'])}% vs GPT-4 labels {pct(b['acc'])}% "
                       f"({100 * (a['acc'] - b['acc']):+.1f} points, McNemar p = {fmt_p(m['p'])}); "
                       f"errors that exclude the patient: V3 {a['elim']}, GPT-4 {b['elim']}"
                       + (f", V1 {sy['V1']['m']['elim']}." if "V1" in sy else "."))
    for split in data:
        sy = data[split]["systems"]
        if "V1" in sy and "V3" in sy:
            a, b = sy["V1"]["m"]["by_type"], sy["V3"]["m"]["by_type"]
            out.append(f"{split}, by criterion type: inclusion V1 {pct(a.get('inclusion'))}% → "
                       f"V3 {pct(b.get('inclusion'))}%, exclusion V1 {pct(a.get('exclusion'))}% → "
                       f"V3 {pct(b.get('exclusion'))}%.")
        if "V3" in sy:
            top = ", ".join(f"{t} {g} → {p}: {n}" for (t, g, p), n in sy["V3"]["m"]["top_errors"])
            out.append(f"{split}: most frequent V3 errors (type gold → predicted): {top}.")
    if all(s in data and "V3" in data[s]["systems"] for s in SPLITS):
        d, h = (data[s]["systems"]["V3"]["m"] for s in SPLITS)
        overlap = not (h["ci"][1] < d["ci"][0] or h["ci"][0] > d["ci"][1])
        out.append(f"V3 dev → heldout: {pct(d['acc'])}% → {pct(h['acc'])}% "
                   f"({100 * (h['acc'] - d['acc']):+.1f} points); the patient-bootstrap CIs "
                   + ("overlap." if overlap else "do not overlap."))
    if all(s in data and "V1" in data[s]["systems"] for s in SPLITS):
        d, h = (data[s]["systems"]["V1"]["m"] for s in SPLITS)
        out.append(f"V1 dev → heldout: {pct(d['acc'])}% → {pct(h['acc'])}% ({100 * (h['acc'] - d['acc']):+.1f} points).")
    for split in data:
        r = data[split]["systems"].get("V3", {}).get("m", {}).get("routes")
        if r:
            tot = sum(r.values())
            out.append(f"{split}: of {tot} V3 unknown labels, {r['ask_site']} routed ask_site, "
                       f"{r['human_review']} human_review (routes have no reference label and are not scored).")
    return out


def render(data: dict, model: str, ptag: str) -> str:
    splits = list(data)
    cols = [(s, sy) for s in splits for sy in SYSTEMS]
    L = ["# Results report", "",
         "Generated by `uv run python -m trialmatch.report` from the files in `results/` (no API call).",
         f"Model: `{model}`. Policy: `policies/policy.md`, sha256 prefix `{ptag}`. "
         "LLM metrics use the majority vote of the repetitions. GPT-4 = the `gpt4_label` column "
         "shipped with the dataset (not re-run).",
         "The dev split was read to write the policy (V3 dev is an in-sample figure); "
         "heldout was run once, after the policy was frozen.", ""]
    for split in splits:
        g = data[split]["gold"]
        dist = g.gold.value_counts()
        L.append(f"- {split}: {len(g)} pairs, {g.patient_id.nunique()} patients; gold = "
                 + ", ".join(f"{k} {int(dist.get(k, 0))}" for k in ("met", "unmet", "unknown", "not_applicable")))
    L += ["", "## Dev and heldout side by side", "",
          "| Metric | " + " | ".join(f"{s} {sy}" for s, sy in cols) + " |",
          "|---|" + "---|" * len(cols)]
    for name, f in ROWS:
        L.append(f"| {name} | " + " | ".join(cell(data, s, sy, f) for s, sy in cols) + " |")
    L += ["", "## McNemar exact tests (paired, same pairs)", "",
          "| Split | A vs B | n | A right, B wrong | A wrong, B right | p |", "|---|---|---|---|---|---|"]
    for split in splits:
        for (a, b), m in data[split]["mcnemar"].items():
            L.append(f"| {split} | {a} vs {b} | {m['n']} | {m['a_only']} | {m['b_only']} | {fmt_p(m['p'])} |")
    L += ["", "## V3 routes (unknown labels only)", "",
          "| Split | unknown | ask_site | human_review | missing |", "|---|---|---|---|---|"]
    for split in splits:
        r = data[split]["systems"].get("V3", {}).get("m", {}).get("routes")
        if r:
            L.append(f"| {split} | {sum(r.values())} | {r['ask_site']} | {r['human_review']} | {r['absente']} |")
    L += ["", "## Findings", ""] + [f"- {x}" for x in findings(data)] + [""]
    return "\n".join(L)


def build_report(results_dir: Path, golds: dict[str, pd.DataFrame], model: str = DEFAULT_MODEL,
                 ptag: str | None = None) -> str:
    ptag = ptag or policy_tag()
    return render(collect(results_dir, golds, model, ptag), model, ptag)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    text = build_report(a.results, {s: load_split(s) for s in SPLITS}, a.model)
    out = a.out or a.results / "REPORT.md"
    out.write_text(text)
    print(f"écrit : {out}")


if __name__ == "__main__":
    main()
