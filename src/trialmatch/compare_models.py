"""Comparaison gpt-5.6-luna et qwen3.7-plus sur heldout : `uv run python -m trialmatch.compare_models`.

Imprime des tableaux Markdown à partir des fichiers de `results/` (V1 et V3, 3 répétitions, vote
majoritaire). Aucun appel réseau, aucune écriture dans `results/`. Réutilise `trialmatch.evaluate` et
`trialmatch.trial_scores`. Si les fichiers TREC 2022 de Qwen n'existent pas, ces colonnes affichent
« non exécuté » et les différences d'AUROC sont omises.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trialmatch.data import ROOT, load_split
from trialmatch.evaluate import (bootstrap_ci, cohen_kappa, is_eliminating, majority_vote, mcnemar,
                                 read_results)
from trialmatch.llm_aggregate import read_agg
from trialmatch.trial_scores import auroc_diff, build_system, evaluate_system, SCORES

R = ROOT / "results"
MODELS = {"luna": "openai-gpt-5.6-luna", "qwen": "qwen-qwen3.7-plus"}
RUN = {"V1": "v1", "V3": "v3-p342299aa"}


def heldout_files(m: str, v: str) -> list[Path]:
    return [R / f"{RUN[v]}-{MODELS[m]}-heldout-rep{k}.jsonl" for k in (1, 2, 3)]


def trec_file(m: str, v: str) -> Path:
    return R / f"{RUN[v]}-{MODELS[m]}-trec2022-rep1.jsonl"


def agg_file(m: str, v: str) -> Path:
    return R / f"agg-{RUN[v]}-{MODELS[m]}-trec2022.jsonl"


def raw_rows(paths: list[Path]) -> pd.DataFrame:
    """Toutes les lignes écrites (y compris retentatives), pour coût total / latence / échecs."""
    return pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)


def call_stats(paths: list[Path], key: list[str]) -> dict:
    raw = raw_rows(paths)
    # dernière ligne par appel logique (fichier, clé) : une ligne réussie prime
    raw["_ok"] = raw["error"].isna()
    return {"cost": float(raw["cost"].sum()), "lat_med": float(raw["latency_s"].median()),
            "n_lines": len(raw), "n_err_lines": int((~raw["_ok"]).sum()),
            "retries": int((raw["attempts"] > 1).sum())}


def vote(m: str, v: str, gold: pd.DataFrame) -> pd.Series:
    reps = [read_results(p) for p in heldout_files(m, v)]
    lab = pd.DataFrame({f"r{i}": r["label"] for i, r in enumerate(reps)}).reindex(gold.index)
    return lab.apply(lambda r: majority_vote(r.tolist()), axis=1)


def final_failures(paths: list[Path]) -> tuple[int, int]:
    n = f = 0
    for p in paths:
        d = read_results(p)
        n += len(d)
        f += int(d["error"].notna().sum())
    return f, n


def heldout_metrics(pred: pd.Series, gold: pd.DataFrame) -> dict:
    d = gold.assign(pred=pred).dropna(subset=["pred"])
    c = (d.gold == d.pred).to_numpy()
    lo, hi = bootstrap_ci(c, d.patient_id.to_numpy())
    elim = sum(is_eliminating(t, g, p) for t, g, p in zip(d.criterion_type, d.gold, d.pred))
    out = {"acc": c.mean(), "ci": (lo, hi), "kappa": cohen_kappa(d.gold, d.pred), "elim": elim,
           "n": len(d), "unk_pred": int((d.pred == "unknown").sum())}
    for t in ("inclusion", "exclusion"):
        s = d[d.criterion_type == t]
        out[t] = (s.gold == s.pred).mean()
    return out


def paired_diff(pa: pd.Series, pb: pd.Series, gold: pd.DataFrame) -> dict:
    common = pa.dropna().index.intersection(pb.dropna().index)
    g = gold.gold.loc[common]
    ca, cb = (pa.loc[common] == g).to_numpy(), (pb.loc[common] == g).to_numpy()
    m = mcnemar(ca, cb)
    # IC bootstrap patients de la différence d'accuracy B − A (même schéma que bootstrap_ci)
    lo, hi = bootstrap_ci(cb.astype(float) - ca.astype(float), gold.patient_id.loc[common].to_numpy())
    return {"diff": cb.mean() - ca.mean(), "ci": (lo, hi), **m}


def main() -> None:
    gold = load_split("heldout").set_index("annotation_id").sort_index()
    preds, H, T, C = {}, {}, {}, {}
    systems = {}
    for m in MODELS:
        for v in RUN:
            preds[m, v] = vote(m, v, gold)
            H[m, v] = heldout_metrics(preds[m, v], gold)
            hs = call_stats(heldout_files(m, v), ["annotation_id"])
            fh = final_failures(heldout_files(m, v))
            C[m, v] = {"h": hs, "fh": fh}
            if trec_file(m, v).exists() and agg_file(m, v).exists():
                p = build_system("trec2022", trec_file(m, v), agg_file(m, v))
                systems[m, v] = p
                T[m, v] = evaluate_system(p, ["linear", "eligibility", "combined"])
                a = read_agg(agg_file(m, v))
                C[m, v].update(t=call_stats([trec_file(m, v)], ["annotation_id"]),
                               a=call_stats([agg_file(m, v)], ["patient_id", "trial_id"]),
                               ft=final_failures([trec_file(m, v)]),
                               fa=(int(a["error"].notna().sum()), len(a)))

    cols = [(m, v) for m in MODELS for v in RUN]
    hdr = "| Métrique | " + " | ".join(f"{m} {v}" for m, v in cols) + " |"
    L = ["## Tableau comparatif (heldout : vote majoritaire de 3 répétitions ; TREC 2022 : 1 répétition)", "",
         hdr, "|---|" + "---|" * len(cols)]

    def row(name, f):
        def cell(m, v):
            try:
                return f(m, v)
            except KeyError:
                return "non exécuté"
        L.append(f"| {name} | " + " | ".join(cell(m, v) for m, v in cols) + " |")

    row("Heldout accuracy (IC95 patients)", lambda m, v: f"{H[m, v]['acc']:.3f} ({H[m, v]['ci'][0]:.3f}–{H[m, v]['ci'][1]:.3f})")
    row("Heldout kappa", lambda m, v: f"{H[m, v]['kappa']:.3f}")
    row("Heldout accuracy inclusions", lambda m, v: f"{H[m, v]['inclusion']:.3f}")
    row("Heldout accuracy exclusions", lambda m, v: f"{H[m, v]['exclusion']:.3f}")
    row("Erreurs qui écartent le patient (/609)", lambda m, v: str(H[m, v]["elim"]))
    row("unknown prédits (vote, /609)", lambda m, v: str(H[m, v]["unk_pred"]))
    for s, lab in (("linear", "AUROC TREC 2022 linéaire"), ("eligibility", "AUROC TREC 2022 LLM (eligibility)"),
                   ("combined", "AUROC TREC 2022 combinaison")):
        row(lab + " (IC95)", lambda m, v, s=s: (lambda r: f"{r['value']:.3f} ({r['ci'][0]:.3f}–{r['ci'][1]:.3f})")(T[m, v]["scores"][s]["auroc"]))
    row("Coût heldout (3 reps) $", lambda m, v: f"{C[m, v]['h']['cost']:.3f}")
    row("Coût TREC 2022 critères $", lambda m, v: f"{C[m, v]['t']['cost']:.3f}")
    row("Coût agrégation LLM $", lambda m, v: f"{C[m, v]['a']['cost']:.3f}")
    row("Latence médiane critère heldout (s)", lambda m, v: f"{C[m, v]['h']['lat_med']:.2f}")
    row("Latence médiane critère TREC (s)", lambda m, v: f"{C[m, v]['t']['lat_med']:.2f}")
    row("Latence médiane agrégation (s)", lambda m, v: f"{C[m, v]['a']['lat_med']:.2f}")
    row("Appels en échec final heldout", lambda m, v: f"{C[m, v]['fh'][0]}/{C[m, v]['fh'][1]}")
    row("Appels en échec final TREC", lambda m, v: f"{C[m, v]['ft'][0]}/{C[m, v]['ft'][1]}")
    row("Agrégations en échec final", lambda m, v: f"{C[m, v]['fa'][0]}/{C[m, v]['fa'][1]}")
    row("Lignes en erreur (avant reprise) heldout", lambda m, v: str(C[m, v]['h']['n_err_lines']))
    row("Appels heldout ayant nécessité >1 essai (sortie invalide)", lambda m, v: str(C[m, v]['h']['retries']))

    L += ["", "Coût total par modèle (fichiers présents : heldout, et TREC + agrégations si exécutés) : " + " ; ".join(
        f"{m} = {sum(C[m, v][k]['cost'] for v in RUN for k in 'hta' if k in C[m, v]):.3f} $" for m in MODELS), ""]

    L += ["## Différences appariées heldout (accuracy B − A, IC95 bootstrap patients ; McNemar exact)", "",
          "| A | B | acc A | acc B | B − A (IC95) | A juste/B faux | A faux/B juste | p McNemar |",
          "|---|---|---|---|---|---|---|---|"]
    for a, b in ((("qwen", "V1"), ("qwen", "V3")), (("luna", "V1"), ("luna", "V3")),
                 (("luna", "V3"), ("qwen", "V3")), (("luna", "V1"), ("qwen", "V1"))):
        r = paired_diff(preds[a], preds[b], gold)
        L.append(f"| {a[0]} {a[1]} | {b[0]} {b[1]} | {H[a]['acc']:.3f} | {H[b]['acc']:.3f} | "
                 f"{r['diff']:+.3f} ({r['ci'][0]:+.3f} à {r['ci'][1]:+.3f}) | {r['a_only']} | {r['b_only']} | {r['p']:.3g} |")

    if len(systems) < 4:
        print("\n".join(L))
        return
    L += ["", "## Différences appariées AUROC TREC 2022 (B − A, IC95 bootstrap patients)", "",
          "| Score | A | B | AUROC A | AUROC B | B − A (IC95) |", "|---|---|---|---|---|---|"]
    for s in ("linear", "eligibility", "combined"):
        for a, b in ((("qwen", "V1"), ("qwen", "V3")), (("luna", "V3"), ("qwen", "V3")), (("luna", "V1"), ("qwen", "V1"))):
            pa, pb = (systems[x].set_index(["patient_id", "trial_id"]).sort_index().reset_index() for x in (a, b))
            assert (pa[["patient_id", "trial_id"]].values == pb[["patient_id", "trial_id"]].values).all()
            y = (pa.trial_label == "eligible").to_numpy()
            r = auroc_diff(y, SCORES[s] * pa[s].to_numpy(float), SCORES[s] * pb[s].to_numpy(float), pa.patient_id)
            L.append(f"| {s} | {a[0]} {a[1]} | {b[0]} {b[1]} | {r['a']:.3f} | {r['b']:.3f} | "
                     f"{r['diff']:+.3f} ({r['ci'][0]:+.3f} à {r['ci'][1]:+.3f}) |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
