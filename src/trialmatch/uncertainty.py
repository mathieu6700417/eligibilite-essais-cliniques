"""Incertitude -> règle de revue humaine : `uv run python -m trialmatch.uncertainty`.

Question : « si j'envoie à un humain les critères les plus incertains, quel accord obtient-on sur
le reste, et combien d'erreurs qui écartent le patient restent en décision automatique ? »

Signal d'incertitude : accord entre répétitions du même prompt (part du vote majoritaire, p. ex.
5/5, 4/5, 3/5). Aucun appel réseau : lit les fichiers `results/<run>-<split>-rep<k>.jsonl` et
`results/uncertainty-reps/` (répétitions supplémentaires post hoc, rangées à part pour que
`trialmatch.report` continue de lire exactement les 3 répétitions pré-enregistrées).

Écrit `results/uncertainty-report.md` et `results/uncertainty-curve.csv`.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev
from .data import load_split
from .llm import DEFAULT_MODEL
from .run import RESULTS_DIR, model_slug, policy_tag

EXTRA_DIR_NAME = "uncertainty-reps"
REP_RE = re.compile(r"-rep(\d+)\.jsonl$")


# --- signal d'incertitude (fonctions pures) ------------------------------------
def vote_and_share(labels: list) -> tuple[str | None, int, int]:
    """(vote majoritaire, nombre de reps d'accord avec le vote, nombre de reps valides)."""
    labs = [x for x in labels if isinstance(x, str)]
    vote = ev.majority_vote(labs)
    return vote, (labs.count(vote) if vote else 0), len(labs)


def eliminating_label(criterion_type: str, pred: str) -> bool:
    """Label qui écarterait le patient : unmet sur une inclusion, met sur une exclusion."""
    return (criterion_type == "inclusion" and pred == "unmet") or (criterion_type == "exclusion" and pred == "met")


def build_frame(gold: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """gold indexé par annotation_id (colonnes gold, criterion_type, patient_id, trial_id) ;
    labels : une colonne par répétition. Renvoie une ligne par paire avec vote, k (reps d'accord),
    n (reps valides), share = k/n, unanimous, correct, elim_label, elim_error."""
    ids = labels.index.intersection(gold.index)
    g = gold.loc[ids]
    vs = [vote_and_share(labels.loc[a].tolist()) for a in ids]
    d = g[["gold", "criterion_type", "patient_id", "trial_id"]].copy()
    d["pred"] = [v for v, _, _ in vs]
    d["k"] = [k for _, k, _ in vs]
    d["n"] = [n for _, _, n in vs]
    d = d[d.pred.notna()]
    d["share"] = d.k / d.n
    d["unanimous"] = d.k == d.n
    d["level"] = [f"{k}/{n}" for k, n in zip(d.k, d.n)]
    d["correct"] = d.gold == d.pred
    d["elim_label"] = [eliminating_label(t, p) for t, p in zip(d.criterion_type, d.pred)]
    d["elim_error"] = [ev.is_eliminating(t, g_, p) for t, g_, p in zip(d.criterion_type, d.gold, d.pred)]
    return d


# --- règles de revue -----------------------------------------------------------
RULES: dict[str, tuple[str, callable]] = {
    "a": ("a. aucune revue (référence)", lambda d: pd.Series(False, index=d.index)),
    "b": ("b. revue des unknown prédits", lambda d: d.pred == "unknown"),
    "c": ("c. revue si reps non unanimes", lambda d: ~d.unanimous),
    "d": ("d. b + c", lambda d: (d.pred == "unknown") | ~d.unanimous),
    "f": ("f. revue des labels qui écartent le patient", lambda d: d.elim_label),
    "f+c": ("f + c", lambda d: d.elim_label | ~d.unanimous),
    "f+d": ("f + d (b + c + f)", lambda d: d.elim_label | (d.pred == "unknown") | ~d.unanimous),
}


@dataclass
class RuleStats:
    rule: str
    n: int
    n_auto: int
    coverage: float
    acc_auto: float
    ci: tuple[float, float]
    auto_errors: int
    auto_elim: int
    n_review: int
    review_per_pt: float
    acc_if_review_perfect: float


def rule_stats(d: pd.DataFrame, review: pd.Series, name: str = "") -> RuleStats:
    """Couverture, accord sur l'automatique (IC bootstrap par patient), erreurs automatiques
    (dont qui écartent le patient), charge humaine (critères en revue par paire patient-essai) et
    accord final si la revue humaine rendait toujours le label de référence."""
    review = review.reindex(d.index).fillna(False).astype(bool)
    auto = d[~review]
    n_pt = d.groupby(["patient_id", "trial_id"]).ngroups
    if len(auto):
        acc = float(auto.correct.mean())
        ci = ev.bootstrap_ci(auto.correct.to_numpy(), auto.patient_id.to_numpy())
    else:
        acc, ci = float("nan"), (float("nan"), float("nan"))
    n_rev = int(review.sum())
    return RuleStats(
        rule=name, n=len(d), n_auto=len(auto), coverage=len(auto) / len(d) if len(d) else float("nan"),
        acc_auto=acc, ci=ci, auto_errors=int((~auto.correct).sum()), auto_elim=int(auto.elim_error.sum()),
        n_review=n_rev, review_per_pt=n_rev / n_pt if n_pt else float("nan"),
        acc_if_review_perfect=float((d.correct | review).mean()) if len(d) else float("nan"),
    )


def coverage_curve(d: pd.DataFrame, always_review_unknown: bool = False) -> list[tuple[str, RuleStats]]:
    """Point de courbe pour chaque seuil s : automatique si share >= s (de « tout automatique » à
    « seulement l'unanime »). Variante : unknown prédits toujours en revue."""
    out = []
    base = (d.pred == "unknown") if always_review_unknown else pd.Series(False, index=d.index)
    levels = sorted(set(zip(d.share, d.level)))
    for s, lev in levels:
        review = base | (d.share < s)
        out.append((f">= {lev}", rule_stats(d, review, f"auto si accord >= {lev}")))
    return out


def calibration(d: pd.DataFrame) -> pd.DataFrame:
    """Accuracy du vote par niveau d'accord entre répétitions."""
    rows = []
    for (k, n), s in sorted(d.groupby(["k", "n"]), key=lambda kv: -kv[0][0] / kv[0][1]):
        lo, hi = ev.bootstrap_ci(s.correct.to_numpy(), s.patient_id.to_numpy())
        rows.append({"level": f"{k}/{n}", "pairs": len(s), "share_pairs": len(s) / len(d),
                     "accuracy": float(s.correct.mean()), "lo": lo, "hi": hi,
                     "pred_unknown": int((s.pred == "unknown").sum()), "elim_errors": int(s.elim_error.sum())})
    return pd.DataFrame(rows)


# --- chargement -----------------------------------------------------------------
def rep_files(results_dir: Path, run_name: str, split: str) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for d in (results_dir, results_dir / EXTRA_DIR_NAME):
        for p in sorted(d.glob(f"{run_name}-{split}-rep*.jsonl")):
            files[int(REP_RE.search(p.name).group(1))] = p
    return dict(sorted(files.items()))


def load_labels(files: dict[int, Path], reps: list[int] | None = None) -> tuple[pd.DataFrame, float]:
    """(labels : une colonne par rep, coût total des reps lues)."""
    keys = [k for k in files if reps is None or k in reps]
    recs = {k: ev.read_results(files[k]) for k in keys}
    labels = pd.DataFrame({f"rep{k}": recs[k]["label"] for k in keys})
    cost = float(sum(r["cost"].fillna(0).sum() for r in recs.values()))
    return labels, cost


# --- rapport ----------------------------------------------------------------------
def pct(x: float) -> str:
    return "—" if x != x else f"{100 * x:.1f}"


def rules_table(d: pd.DataFrame) -> tuple[str, list[RuleStats]]:
    stats = [rule_stats(d, f(d), label) for label, f in RULES.values()]
    head = ("| Règle | Couverture auto, % | Accord auto, % [IC95 patients] | Erreurs auto | "
            "dont écartant le patient | Critères en revue | Charge / paire patient-essai | "
            "Accord final si revue parfaite, % |\n|---|---|---|---|---|---|---|---|")
    lines = [head]
    for s in stats:
        lines.append(f"| {s.rule} | {pct(s.coverage)} | {pct(s.acc_auto)} [{pct(s.ci[0])}–{pct(s.ci[1])}] | "
                     f"{s.auto_errors} | {s.auto_elim} | {s.n_review} | {s.review_per_pt:.2f} | "
                     f"{pct(s.acc_if_review_perfect)} |")
    return "\n".join(lines), stats


def curve_table(points: list[tuple[str, RuleStats]]) -> str:
    lines = ["| Automatique si accord | Couverture auto, % | Accord auto, % [IC95] | Erreurs auto | "
             "dont écartant | Charge / paire patient-essai |\n|---|---|---|---|---|---|"]
    for lev, s in points:
        lines.append(f"| {lev} | {pct(s.coverage)} | {pct(s.acc_auto)} [{pct(s.ci[0])}–{pct(s.ci[1])}] | "
                     f"{s.auto_errors} | {s.auto_elim} | {s.review_per_pt:.2f} |")
    return "\n".join(lines)


def calib_table(c: pd.DataFrame) -> str:
    lines = ["| Accord entre reps | Paires | Part, % | Accuracy du vote, % [IC95] | unknown prédits | "
             "Erreurs écartant |\n|---|---|---|---|---|---|"]
    for r in c.itertuples():
        lines.append(f"| {r.level} | {r.pairs} | {pct(r.share_pairs)} | {pct(r.accuracy)} "
                     f"[{pct(r.lo)}–{pct(r.hi)}] | {r.pred_unknown} | {r.elim_errors} |")
    return "\n".join(lines)


def best_rule(stats: list[RuleStats]) -> RuleStats:
    """Règle la moins chère en revue parmi celles qui ne laissent aucune erreur écartant le patient
    en automatique ; à défaut, celle qui en laisse le moins."""
    m = min(s.auto_elim for s in stats)
    return min((s for s in stats if s.auto_elim == m), key=lambda s: s.n_review)


def configs(results_dir: Path) -> list[dict]:
    v1 = f"v1-{model_slug(DEFAULT_MODEL)}"
    v3 = f"v3-p{policy_tag()}-{model_slug(DEFAULT_MODEL)}"
    out = []
    v3h = rep_files(results_dir, v3, "heldout")
    if len(v3h) > 3:
        out.append({"key": "heldout-V3-5reps", "title": f"heldout, V3, {len(v3h)} répétitions (principal, post hoc)",
                    "split": "heldout", "files": v3h, "reps": None})
    out += [
        {"key": "heldout-V3-3reps", "title": "heldout, V3, répétitions 1-3", "split": "heldout",
         "files": v3h, "reps": [1, 2, 3]},
        {"key": "heldout-V1-3reps", "title": "heldout, V1, 3 répétitions", "split": "heldout",
         "files": rep_files(results_dir, v1, "heldout"), "reps": None},
        {"key": "dev-V3-3reps", "title": "dev, V3, 3 répétitions (dev a servi à écrire la politique)",
         "split": "dev", "files": rep_files(results_dir, v3, "dev"), "reps": None},
        {"key": "dev-V1-3reps", "title": "dev, V1, 3 répétitions", "split": "dev",
         "files": rep_files(results_dir, v1, "dev"), "reps": None},
    ]
    return [c for c in out if c["files"]]


def build_report(results_dir: Path = RESULTS_DIR, data_dir: Path | None = None) -> tuple[str, pd.DataFrame]:
    golds: dict[str, pd.DataFrame] = {}
    sections, curve_rows, summary = [], [], []
    extra_cost = 0.0
    for c in configs(results_dir):
        split = c["split"]
        if split not in golds:
            golds[split] = (load_split(split) if data_dir is None else load_split(split, data_dir)) \
                .set_index("annotation_id").sort_index()
        labels, _ = load_labels(c["files"], c["reps"])
        if c["key"] == "heldout-V3-5reps":
            extra = {k: p for k, p in c["files"].items() if k > 3}
            extra_cost = load_labels(extra)[1]
        d = build_frame(golds[split], labels)
        n_pt = d.groupby(["patient_id", "trial_id"]).ngroups
        table, stats = rules_table(d)
        summary.append((c, stats, d))
        pts = coverage_curve(d)
        pts_u = coverage_curve(d, always_review_unknown=True)
        for curve, points in (("accord", pts), ("accord+unknown_en_revue", pts_u)):
            for lev, s in points:
                curve_rows.append({"config": c["key"], "curve": curve, "threshold": lev, "coverage": s.coverage,
                                   "acc_auto": s.acc_auto, "ci_lo": s.ci[0], "ci_hi": s.ci[1],
                                   "auto_errors": s.auto_errors, "auto_elim_errors": s.auto_elim,
                                   "n_review": s.n_review, "review_per_pt": s.review_per_pt,
                                   "acc_if_review_perfect": s.acc_if_review_perfect})
        sections.append("\n\n".join([
            f"## {c['title']}",
            f"{len(d)} critères, {d.patient_id.nunique()} patients, {n_pt} paires patient-essai ; "
            f"répétitions lues : {', '.join(labels.columns)}.",
            "### Règles de revue", table,
            "### Courbe couverture / accord (tri par part du vote majoritaire)", curve_table(pts),
            "Variante : unknown prédits toujours en revue, puis même seuil d'accord.", curve_table(pts_u),
            "### Calibration : accuracy par niveau d'accord", calib_table(calibration(d)),
        ]))

    head = [
        "# Incertitude et revue humaine",
        "",
        "Généré par `uv run python -m trialmatch.uncertainty` (aucun appel réseau). "
        f"Modèle `{DEFAULT_MODEL}`, politique sha256 `{policy_tag()}`. Gold = labels des médecins "
        "TrialGPT (met / unmet / unknown / not_applicable). Prédiction = vote majoritaire des répétitions "
        "(égalité -> label de la plus petite répétition parmi les ex aequo).",
        "",
        "**Analyse post hoc.** Le heldout avait déjà servi (passe unique pré-enregistrée, reps 1-3). "
        "Les répétitions 4 et 5 de V3 heldout ont été lancées ensuite pour affiner le signal "
        f"d'accord (coût {extra_cost:.2f} $) ; elles sont rangées dans `results/{EXTRA_DIR_NAME}/` pour ne pas "
        "modifier `results/REPORT.md`. Les règles ci-dessous n'ont pas été fixées à l'avance : les chiffres "
        "décrivent cette cohorte, ils ne valent pas test.",
        "",
        "Définitions : couverture = part des critères décidés automatiquement ; accord auto = accuracy "
        "du vote sur cette part (IC95 bootstrap par patient, 2000 tirages) ; erreur écartant le patient = "
        "unmet prédit sur une inclusion (gold ≠ unmet) ou met prédit sur une exclusion (gold ≠ met) ; "
        "charge = critères envoyés en revue / nombre de paires patient-essai ; accord final si revue "
        "parfaite = borne haute, en supposant que l'humain rend toujours le label de référence. "
        "Règle f : revue de tout label prédit qui écarterait le patient (unmet sur inclusion, met sur exclusion).",
        "",
        "Courbe complète en données : `results/uncertainty-curve.csv`.",
    ]
    main_c, main_stats, main_d = summary[0]
    rows = ["## Synthèse : " + main_c["title"], "",
            "| Règle | Couverture auto, % | Accord auto, % | Erreurs écartant le patient (auto) | "
            "Charge / paire patient-essai |", "|---|---|---|---|---|"]
    for s in main_stats:
        rows.append(f"| {s.rule} | {pct(s.coverage)} | {pct(s.acc_auto)} | {s.auto_elim} | {s.review_per_pt:.2f} |")
    b = best_rule(main_stats)
    ref = main_stats[0]
    rows += ["", f"- Sans revue : accord {pct(ref.acc_auto)} %, {ref.auto_errors} erreurs dont "
                 f"{ref.auto_elim} écartant le patient.",
             f"- Règle la moins chère qui laisse le moins d'erreurs écartant le patient en automatique "
             f"({b.auto_elim}) : **{b.rule}** — {b.n_review} critères en revue sur {b.n} "
             f"({pct(1 - b.coverage)} %), soit {b.review_per_pt:.2f} par paire patient-essai ; accord "
             f"automatique {pct(b.acc_auto)} % sur {pct(b.coverage)} % des critères."]
    md = "\n".join(head) + "\n\n" + "\n".join(rows) + "\n\n" + "\n\n".join(sections) + "\n"
    return md, pd.DataFrame(curve_rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    a = ap.parse_args(argv)
    md, curve = build_report(a.results_dir)
    (a.results_dir / "uncertainty-report.md").write_text(md)
    curve.to_csv(a.results_dir / "uncertainty-curve.csv", index=False, float_format="%.4f")
    print(f"écrit : {a.results_dir / 'uncertainty-report.md'} ; {a.results_dir / 'uncertainty-curve.csv'}")


if __name__ == "__main__":
    main()
