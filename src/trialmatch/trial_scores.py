"""Scores d'essai à partir des labels de critères (agrégations linéaires à la TrialGPT) et de
l'agrégation LLM ; AUROC eligible vs excluded, NDCG@10 / P@10 par patient, comparaisons
appariées par bootstrap par patient. Règles fixées avant la passe. Aucun appel réseau.

`uv run python -m trialmatch.trial_scores --split trec2022 \
    --v1 results/v1-...-trec2022-rep1.jsonl --v3 results/v3-p342299aa-...-trec2022-rep1.jsonl \
    [--agg-v1 results/agg-v1-...-trec2022.jsonl --agg-v3 results/agg-v3-...-trec2022.jsonl] \
    [--out results/trec2022-trial-scores.md] [--title "..."]`
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_split
from .evaluate import N_BOOT, SEED, read_results

LABELS = ("met", "unmet", "unknown", "not_applicable")
GAIN = {"eligible": 2, "excluded": 1, "not_relevant": 0}
# score -> signe : orientation « plus haut = plus éligible » pour l'AUROC
SCORES = {
    "pct_inc_met": +1, "pct_inc_unmet": -1, "pct_exc_met": -1, "pct_exc_unmet": +1,
    "linear": +1, "relevance": +1, "eligibility": +1, "combined": +1,
}
SCORE_LABEL = {
    "pct_inc_met": "% inclusions met", "pct_inc_unmet": "% inclusions unmet (negated)",
    "pct_exc_met": "% exclusions met (negated)", "pct_exc_unmet": "% exclusions unmet",
    "linear": "Linear combination (%inc met − %inc unmet − %exc met)",
    "relevance": "LLM relevance", "eligibility": "LLM eligibility",
    "combined": "Combination (mean normalised rank of linear and eligibility)",
}
AGG_FAIL = {"relevance": 50.0, "eligibility": 0.0}  # valeur neutre si l'agrégation LLM a échoué


# --- scores par paire ---------------------------------------------------------------
def linear_scores(crit: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Une ligne par paire. Pourcentages (0-100) sur le nombre de critères du type ; un label
    absent ou invalide (appel en échec) reste au dénominateur sans être met ni unmet. Type sans
    critère : pourcentages à 0. Lève si un critère n'a pas de résultat."""
    missing = set(crit.annotation_id) - set(labels.index)
    if missing:
        raise ValueError(f"{len(missing)} critère(s) sans résultat (passe incomplète)")
    d = crit.assign(label=labels.reindex(crit.annotation_id).to_numpy())
    d["label"] = d["label"].where(d["label"].isin(LABELS), None)
    rows = []
    for (pid, tid), g in d.groupby(["patient_id", "trial_id"], sort=True):
        r = {"patient_id": pid, "trial_id": tid, "trial_label": g.trial_label.iloc[0],
             "n_criteria": len(g), "n_failed": int(g.label.isna().sum())}
        for t, short in (("inclusion", "inc"), ("exclusion", "exc")):
            s = g[g.criterion_type == t].label
            r[f"n_{short}"] = len(s)
            for lab in ("met", "unmet"):
                r[f"pct_{short}_{lab}"] = 100.0 * float((s == lab).mean()) if len(s) else 0.0
        r["linear"] = r["pct_inc_met"] - r["pct_inc_unmet"] - r["pct_exc_met"]
        rows.append(r)
    return pd.DataFrame(rows)


def normalized_rank(x) -> np.ndarray:
    """Rang moyen (ex aequo) ramené à [0, 1] ; 0,5 partout si une seule valeur."""
    s = pd.Series(np.asarray(x, float))
    if len(s) < 2:
        return np.full(len(s), 0.5)
    return ((s.rank(method="average") - 1) / (len(s) - 1)).to_numpy()


def add_llm(p: pd.DataFrame, agg: pd.DataFrame) -> pd.DataFrame:
    """agg : indexé par (patient_id, trial_id), colonnes relevance, eligibility, error. Paire
    absente ou en échec : valeurs neutres AGG_FAIL, comptées dans agg_failed. Ajoute aussi la
    combinaison fixe (moyenne des rangs normalisés de linear et eligibility sur toutes les paires)."""
    out = p.copy()
    idx = pd.MultiIndex.from_frame(out[["patient_id", "trial_id"]])
    a = agg.reindex(idx)
    ok = a["eligibility"].notna() & a["relevance"].notna()
    if "error" in a:
        ok &= a["error"].isna()
    ok = ok.to_numpy(bool)
    for k, neutral in AGG_FAIL.items():
        out[k] = np.where(ok, pd.to_numeric(a[k], errors="coerce").to_numpy(float), neutral)
    out["agg_failed"] = ~ok
    out["combined"] = (normalized_rank(out["linear"]) + normalized_rank(out["eligibility"])) / 2
    return out


# --- métriques ----------------------------------------------------------------------
def auroc(y, s) -> float:
    """AUROC (Mann-Whitney, ex aequo = 1/2) ; y booléen (positif = eligible)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _draws(groups, n_boot: int = N_BOOT, seed: int = SEED) -> list[np.ndarray]:
    """Indices des lignes de chaque rééchantillon de patients (avec remise)."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.RandomState(seed)
    return [np.concatenate([members[k] for k in rng.randint(0, len(uniq), len(uniq))]) for _ in range(n_boot)]


def _ci(stats, alpha: float = 0.05) -> tuple[float, float]:
    stats = np.asarray(stats, float)
    stats = stats[~np.isnan(stats)]
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def auroc_ci(y, s, groups, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    y, s = np.asarray(y, bool), np.asarray(s, float)
    stats = [auroc(y[i], s[i]) for i in _draws(groups, n_boot, seed)]
    return {"value": auroc(y, s), "ci": _ci(stats), "n": int(len(y))}


def auroc_diff(y, sa, sb, groups, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Différence appariée AUROC(sb) − AUROC(sa), mêmes rééchantillons de patients."""
    y, sa, sb = np.asarray(y, bool), np.asarray(sa, float), np.asarray(sb, float)
    stats = [auroc(y[i], sb[i]) - auroc(y[i], sa[i]) for i in _draws(groups, n_boot, seed)]
    a, b = auroc(y, sa), auroc(y, sb)
    lo, hi = _ci(stats)
    return {"a": a, "b": b, "diff": b - a, "ci": (lo, hi), "excludes_0": bool(lo > 0 or hi < 0)}


def dcg_ties(scores, gains, k: int) -> float:
    """DCG@k (gain linéaire, remise log2(rang+1)) avec ex aequo : chaque élément d'un groupe
    ex aequo reçoit la remise moyenne des rangs du groupe (espérance sur un ordre aléatoire)."""
    scores, gains = np.asarray(scores, float), np.asarray(gains, float)
    order = np.argsort(-scores, kind="stable")
    disc = np.zeros(len(scores))
    full = 1 / np.log2(np.arange(2, len(scores) + 2))
    full[k:] = 0.0
    pos = 0
    for v in pd.unique(scores[order]):
        members = order[scores[order] == v]
        disc[members] = full[pos:pos + len(members)].mean()
        pos += len(members)
    return float((gains * disc).sum())


def ndcg_at_k(scores, gains, k: int = 10) -> float:
    gains = np.asarray(gains, float)
    ideal = dcg_ties(gains, gains, k)  # ordre idéal : gains décroissants (ex aequo sans effet)
    return float("nan") if ideal == 0 else dcg_ties(scores, gains, k) / ideal


def precision_at_k(scores, gains, k: int = 10) -> float:
    """P@k (pertinent = gain ≥ 1, comme trec_eval) ; ex aequo à la coupure comptés au prorata.
    Avec moins de k essais par patient, vaut n_pertinents / k quel que soit l'ordre."""
    scores, gains = np.asarray(scores, float), np.asarray(gains, float)
    w = np.zeros(len(scores))
    order = np.argsort(-scores, kind="stable")
    pos = 0
    for v in pd.unique(scores[order]):
        members = order[scores[order] == v]
        take = max(0, min(k - pos, len(members)))
        w[members] = take / len(members)
        pos += len(members)
    return float((w * (gains >= 1)).sum() / k)


def per_patient(p: pd.DataFrame, score: str, k: int = 10) -> pd.DataFrame:
    sign = SCORES[score]
    rows = []
    for pid, g in p.groupby("patient_id", sort=True):
        s, gains = sign * g[score].to_numpy(float), g.trial_label.map(GAIN).to_numpy(float)
        rows.append({"patient_id": pid, "ndcg": ndcg_at_k(s, gains, k), "p": precision_at_k(s, gains, k)})
    return pd.DataFrame(rows)


def _mean_ci(x, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.RandomState(seed)
    stats = x[rng.randint(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return {"value": float(x.mean()), "ci": _ci(stats), "n": int(len(x))}


def evaluate_system(p: pd.DataFrame, scores: list[str] | None = None) -> dict:
    scores = scores or [s for s in SCORES if s in p.columns]
    y = (p.trial_label == "eligible").to_numpy()
    if not set(p.trial_label) <= {"eligible", "excluded"}:
        raise ValueError("trial_label attendu : eligible / excluded")
    out = {"n_pairs": len(p), "n_patients": int(p.patient_id.nunique()),
           "n_eligible": int(y.sum()), "n_failed_calls": int(p.n_failed.sum()),
           "n_agg_failed": int(p["agg_failed"].sum()) if "agg_failed" in p else None, "scores": {}}
    for s in scores:
        pp = per_patient(p, s)
        out["scores"][s] = {"auroc": auroc_ci(y, SCORES[s] * p[s].to_numpy(float), p.patient_id),
                            "ndcg10": _mean_ci(pp.ndcg), "p10": _mean_ci(pp.p)}
    return out


def _align(pa: pd.DataFrame, pb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    k = ["patient_id", "trial_id"]
    a, b = pa.set_index(k).sort_index(), pb.set_index(k).sort_index()
    if not a.index.equals(b.index):
        raise ValueError("les deux systèmes ne portent pas sur les mêmes paires")
    return a.reset_index(), b.reset_index()


def compare_variants(pa: pd.DataFrame, pb: pd.DataFrame, score: str) -> dict:
    """Même score, deux variantes (A = V1, B = V3) : différence d'AUROC B − A."""
    a, b = _align(pa, pb)
    y = (a.trial_label == "eligible").to_numpy()
    sg = SCORES[score]
    return auroc_diff(y, sg * a[score].to_numpy(float), sg * b[score].to_numpy(float), a.patient_id)


def compare_scores(p: pd.DataFrame, score_a: str, score_b: str) -> dict:
    """Une variante, deux scores : AUROC(score_b) − AUROC(score_a)."""
    y = (p.trial_label == "eligible").to_numpy()
    return auroc_diff(y, SCORES[score_a] * p[score_a].to_numpy(float),
                      SCORES[score_b] * p[score_b].to_numpy(float), p.patient_id)


# --- rapport -------------------------------------------------------------------------
def _f(r: dict, d: int = 3) -> str:
    return f"{r['value']:.{d}f} ({r['ci'][0]:.{d}f}–{r['ci'][1]:.{d}f})"


def _diff(r: dict) -> str:
    return (f"{r['a']:.3f} | {r['b']:.3f} | {r['diff']:+.3f} ({r['ci'][0]:+.3f} to {r['ci'][1]:+.3f}) | "
            f"{'yes' if r['excludes_0'] else 'no'}")


def report(systems: dict[str, pd.DataFrame], title: str, note: str = "") -> str:
    names = list(systems)
    ms = {n: evaluate_system(p) for n, p in systems.items()}
    scores = [s for s in SCORES if all(s in ms[n]["scores"] for n in names)]
    L = [f"# {title}", ""]
    if note:
        L += [note, ""]
    L += ["AUROC: eligible (positive) vs excluded, scores oriented so that higher = more eligible; "
          f"95% CI by patient bootstrap ({N_BOOT} resamples, seed {SEED}). NDCG@10 and P@10 per patient "
          "over that patient's judged trials only (gains 2 eligible / 1 excluded; ties = expected value "
          "over random order), mean over patients with a bootstrap CI. With fewer than 10 trials per "
          "patient P@10 is constant by construction and NDCG@10 is not comparable with TrialGPT's "
          "(ranking of retrieved candidates).", "",
          "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    L.append("| Pairs (patients; eligible) | " + " | ".join(
        f"{ms[n]['n_pairs']} ({ms[n]['n_patients']}; {ms[n]['n_eligible']})" for n in names) + " |")
    L.append("| Failed criterion calls | " + " | ".join(str(ms[n]["n_failed_calls"]) for n in names) + " |")
    if all(ms[n]["n_agg_failed"] is not None for n in names):
        L.append("| Failed LLM aggregations (neutral score) | " +
                 " | ".join(str(ms[n]["n_agg_failed"]) for n in names) + " |")
    L += ["", "## AUROC", "", "| Score | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s in scores:
        L.append(f"| {SCORE_LABEL[s]} | " + " | ".join(_f(ms[n]["scores"][s]["auroc"]) for n in names) + " |")
    L += ["", "## Per-patient ranking of the judged trials", "",
          "| Score | " + " | ".join(f"{n} NDCG@10 | {n} P@10" for n in names) + " |",
          "|---|" + "---|---|" * len(names)]
    for s in ("linear", "eligibility", "combined"):
        if s in scores:
            L.append(f"| {SCORE_LABEL[s]} | " + " | ".join(
                f"{_f(ms[n]['scores'][s]['ndcg10'])} | {ms[n]['scores'][s]['p10']['value']:.3f}" for n in names) + " |")
    L += ["", "## Paired AUROC differences (patient bootstrap)", "",
          "| Comparison | AUROC A | AUROC B | B − A (95% CI) | CI excludes 0 |", "|---|---|---|---|---|"]
    if len(names) == 2:
        A, B = names
        for s in ("linear", "eligibility", "combined"):
            if s in scores:
                L.append(f"| {SCORE_LABEL[s]}: A = {A}, B = {B} | " + _diff(compare_variants(systems[A], systems[B], s)) + " |")
    for n in names:
        for sb in ("eligibility", "combined"):
            if sb in scores:
                L.append(f"| {n}: A = linear, B = {sb} | " + _diff(compare_scores(systems[n], "linear", sb)) + " |")
    return "\n".join(L) + "\n"


def build_system(split: str, criteria: Path, agg: Path | None = None) -> pd.DataFrame:
    from .llm_aggregate import read_agg
    p = linear_scores(load_split(split), read_results(criteria)["label"])
    return add_llm(p, read_agg(agg)) if agg else p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--v3", type=Path, required=True)
    ap.add_argument("--agg-v1", type=Path, default=None)
    ap.add_argument("--agg-v3", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    if (a.agg_v1 is None) != (a.agg_v3 is None):
        raise SystemExit("--agg-v1 et --agg-v3 vont ensemble")
    systems = {"V1": build_system(a.split, a.v1, a.agg_v1), "V3": build_system(a.split, a.v3, a.agg_v3)}
    text = report(systems, a.title or f"{a.split}: trial-level scores", a.note)
    print(text)
    if a.out:
        a.out.write_text(text)
        for n, p in systems.items():
            p.to_csv(a.out.with_name(f"{a.out.stem}-{n.lower()}-pairs.csv"), index=False)


if __name__ == "__main__":
    main()
