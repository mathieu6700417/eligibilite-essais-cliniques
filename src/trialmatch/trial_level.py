"""Test externe TREC 2021 : agrégation des labels de critères en verdict d'essai et comparaison
aux qrels (eligible / excluded). Règles et métriques fixées avant la passe.

`uv run python -m trialmatch.trial_level --v1 results/v1-...-trec2021-rep1.jsonl \
    --v3 results/v3-p342299aa-...-trec2021-rep1.jsonl [--out results/trec2021-trial-level.md]`

Aucun appel réseau.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_split
from .evaluate import bootstrap_ci, mcnemar, read_results

VERDICTS = ("eligible", "undetermined", "excluded")
GOLD = ("eligible", "excluded")


# --- agrégation ---------------------------------------------------------------
def aggregate(types, labels) -> str:
    """excluded si une exclusion est met OU une inclusion unmet ; sinon undetermined si au moins
    un unknown ; sinon eligible. not_applicable est neutre. Un label manquant (appel en échec)
    compte comme unknown."""
    labels = [l if l in ("met", "unmet", "unknown", "not_applicable") else "unknown" for l in labels]
    types = list(types)
    if len(types) != len(labels):
        raise ValueError("types et labels de longueurs différentes")
    for t, l in zip(types, labels):
        if t not in ("inclusion", "exclusion"):
            raise ValueError(f"type de critère inattendu : {t!r}")
        if (t == "exclusion" and l == "met") or (t == "inclusion" and l == "unmet"):
            return "excluded"
    return "undetermined" if "unknown" in labels else "eligible"


def pair_table(crit: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """crit : lignes de data/trec2021.jsonl (annotation_id, patient_id, trial_id, trial_label,
    criterion_type). labels : label prédit indexé par annotation_id (NaN/None = échec).
    Lève si un critère n'a pas de ligne de résultat (passe incomplète)."""
    missing = set(crit.annotation_id) - set(labels.index)
    if missing:
        raise ValueError(f"{len(missing)} critère(s) sans résultat (passe incomplète)")
    d = crit.assign(label=labels.reindex(crit.annotation_id).to_numpy())
    d["label"] = d["label"].where(d["label"].isin(["met", "unmet", "unknown", "not_applicable"]), None)
    rows = []
    for (pid, tid), g in d.groupby(["patient_id", "trial_id"], sort=True):
        rows.append({
            "patient_id": pid, "trial_id": tid, "trial_label": g.trial_label.iloc[0],
            "verdict": aggregate(g.criterion_type, g.label),
            "n_criteria": len(g),
            "n_unknown": int(((g.label == "unknown") | g.label.isna()).sum()),
            "n_failed": int(g.label.isna().sum()),
        })
    return pd.DataFrame(rows)


# --- métriques -------------------------------------------------------------------
def _rate(x, groups) -> dict:
    x = np.asarray(x, float)
    lo, hi = bootstrap_ci(x, groups)
    return {"value": float(x.mean()) if len(x) else float("nan"), "ci": (lo, hi), "n": int(len(x))}


def strict_correct(p: pd.DataFrame) -> np.ndarray:
    """(c) accord strict 2 classes : undetermined compte comme faux."""
    return (p.verdict == p.trial_label).to_numpy()


def screenin_correct(p: pd.DataFrame) -> np.ndarray:
    """(d) screen-in : undetermined compte comme eligible."""
    v = p.verdict.replace({"undetermined": "eligible"})
    return (v == p.trial_label).to_numpy()


def metrics(p: pd.DataFrame) -> dict:
    out: dict = {"n_pairs": len(p), "n_patients": int(p.patient_id.nunique()),
                 "n_failed_calls": int(p.n_failed.sum())}
    for gold in GOLD:  # (a) gold eligible, (b) gold excluded
        s = p[p.trial_label == gold]
        out[gold] = {v: _rate(s.verdict == v, s.patient_id) for v in VERDICTS}
    out["strict"] = _rate(strict_correct(p), p.patient_id)          # (c)
    out["screen_in"] = _rate(screenin_correct(p), p.patient_id)     # (d)
    out["mean_unknown"] = _rate(p.n_unknown, p.patient_id)          # (e)
    out["undetermined"] = _rate(p.verdict == "undetermined", p.patient_id)
    return out


def _align(pa: pd.DataFrame, pb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    k = ["patient_id", "trial_id"]
    a, b = pa.set_index(k).sort_index(), pb.set_index(k).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("les deux passes ne portent pas sur les mêmes paires")
    return a.reset_index(), b.reset_index()


def compare(pa: pd.DataFrame, pb: pd.DataFrame) -> dict:
    """A = V1, B = V3, appariés par paire. McNemar exact (bilatéral) et IC bootstrap par patient
    de la différence B - A."""
    a, b = _align(pa, pb)
    g = a.patient_id.to_numpy()
    out = {}

    def paired(name, xa, xb, groups):
        xa, xb = np.asarray(xa, bool), np.asarray(xb, bool)
        m = mcnemar(xa, xb)
        lo, hi = bootstrap_ci(xb.astype(float) - xa.astype(float), groups)
        out[name] = {**m, "a": float(xa.mean()), "b": float(xb.mean()),
                     "diff": float(xb.mean() - xa.mean()), "diff_ci": (lo, hi), "n": int(len(xa))}

    paired("strict", strict_correct(a), strict_correct(b), g)                      # H1
    paired("screen_in", screenin_correct(a), screenin_correct(b), g)               # (d)
    paired("undetermined", a.verdict == "undetermined", b.verdict == "undetermined", g)  # H2
    e = (a.trial_label == "eligible").to_numpy()
    paired("false_exclusion", (a.verdict == "excluded")[e], (b.verdict == "excluded")[e], g[e])  # H3
    lo, hi = bootstrap_ci(b.n_unknown.to_numpy(float) - a.n_unknown.to_numpy(float), g)
    out["mean_unknown"] = {"a": float(a.n_unknown.mean()), "b": float(b.n_unknown.mean()),
                           "diff": float(b.n_unknown.mean() - a.n_unknown.mean()), "diff_ci": (lo, hi)}
    return out


# --- rapport ------------------------------------------------------------------------
def _pct(r: dict) -> str:
    lo, hi = r["ci"]
    return f"{100 * r['value']:.1f} ({100 * lo:.1f}–{100 * hi:.1f})"


def report(systems: dict[str, pd.DataFrame]) -> str:
    """systems : {"V1": pair_table, "V3": pair_table}."""
    names = list(systems)
    ms = {n: metrics(p) for n, p in systems.items()}
    L = ["# TREC 2021 external test: trial-level verdicts", "",
         "Aggregation: excluded if an exclusion is met or an inclusion unmet; else undetermined if any "
         "criterion is unknown (failed calls count as unknown); else eligible. not_applicable is neutral. "
         "Percentages with 95% CI (patient bootstrap, 2,000 resamples).", "",
         "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    row = lambda label, f: L.append(f"| {label} | " + " | ".join(f(ms[n]) for n in names) + " |")
    row("Pairs (patients)", lambda m: f"{m['n_pairs']} ({m['n_patients']})")
    row("Failed calls (counted as unknown)", lambda m: str(m["n_failed_calls"]))
    for gold, tag in (("eligible", "a"), ("excluded", "b")):
        for v in VERDICTS:
            row(f"({tag}) gold {gold} → {v}, %", lambda m, g=gold, v=v: _pct(m[g][v]))
    row("(c) strict agreement, %", lambda m: _pct(m["strict"]))
    row("(d) screen-in agreement, %", lambda m: _pct(m["screen_in"]))
    row("Undetermined pairs, %", lambda m: _pct(m["undetermined"]))
    row("(e) mean unknown criteria per pair",
        lambda m: f"{m['mean_unknown']['value']:.2f} ({m['mean_unknown']['ci'][0]:.2f}–{m['mean_unknown']['ci'][1]:.2f})")
    if len(names) == 2:
        c = compare(systems[names[0]], systems[names[1]])
        A, B = names
        L += ["", f"## Paired comparison {A} vs {B}", "",
              f"| Quantity | {A} | {B} | {B} − {A} (95% CI) | {A} only / {B} only | exact McNemar p |",
              "|---|---|---|---|---|---|"]
        labels = {"strict": "(c) strict agreement (H1)", "screen_in": "(d) screen-in agreement",
                  "undetermined": "undetermined, all pairs (H2)",
                  "false_exclusion": "excluded among gold eligible (H3)"}
        for k, lab in labels.items():
            r = c[k]
            L.append(f"| {lab} | {100 * r['a']:.1f} | {100 * r['b']:.1f} | {100 * r['diff']:+.1f} "
                     f"({100 * r['diff_ci'][0]:+.1f} to {100 * r['diff_ci'][1]:+.1f}) | "
                     f"{r['a_only']} / {r['b_only']} | {r['p']:.3g} |")
        r = c["mean_unknown"]
        L.append(f"| (e) mean unknown per pair | {r['a']:.2f} | {r['b']:.2f} | {r['diff']:+.2f} "
                 f"({r['diff_ci'][0]:+.2f} to {r['diff_ci'][1]:+.2f}) | — | — |")
        L += ["", "For (c), (d): 'A only' = pairs right in A and wrong in B. For H2 and H3 the indicator "
              "is the undesirable event (undetermined, wrongful exclusion), so 'A only' = event in A only."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--v3", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    crit = load_split("trec2021")
    systems = {n: pair_table(crit, read_results(p)["label"]) for n, p in (("V1", a.v1), ("V3", a.v3))}
    text = report(systems)
    print(text)
    if a.out:
        a.out.write_text(text)
        for n, p in systems.items():
            p.to_csv(a.out.with_name(f"{a.out.stem}-{n.lower()}-pairs.csv"), index=False)


if __name__ == "__main__":
    main()
