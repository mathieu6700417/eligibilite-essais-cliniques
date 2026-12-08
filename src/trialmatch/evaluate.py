"""Évaluation : `uv run python -m trialmatch.evaluate results/<fichiers> [--gpt4]`.

Les fichiers `<run>-<split>-rep<k>.jsonl` d'un même run sont regroupés ; les métriques
principales portent sur le vote majoritaire des répétitions (égalité -> label de la plus
petite répétition parmi les ex aequo). `--gpt4` ajoute gpt4_label comme pseudo-système.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_split
from .schema import LABELS

FNAME = re.compile(r"^(?P<run>.+)-(?P<split>dev|heldout)-rep(?P<rep>\d+)\.jsonl$")
SEED = 0
N_BOOT = 2000


# --- métriques pures ---------------------------------------------------------
def cohen_kappa(a, b) -> float:
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError("séquences vides ou de longueurs différentes")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n**2
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def confusion(gold, pred, labels=LABELS) -> pd.DataFrame:
    m = pd.crosstab(pd.Series(list(gold), name="gold"), pd.Series(list(pred), name="pred"))
    return m.reindex(index=list(labels), columns=list(labels), fill_value=0)


def is_eliminating(criterion_type: str, gold: str, pred: str) -> bool:
    """Erreur qui écarte le patient : unmet prédit pour une inclusion dont gold != unmet,
    ou met prédit pour une exclusion dont gold != met."""
    if criterion_type == "inclusion":
        return pred == "unmet" and gold != "unmet"
    if criterion_type == "exclusion":
        return pred == "met" and gold != "met"
    raise ValueError(criterion_type)


def mcnemar_exact(b: int, c: int) -> float:
    """p bilatéral exact : binomiale(b+c, 1/2) sur les paires discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def mcnemar(correct_a, correct_b) -> dict:
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())  # A juste, B faux
    n10 = int((~a & b).sum())  # A faux, B juste
    return {"a_only": n01, "b_only": n10, "both": int((a & b).sum()),
            "neither": int((~a & ~b).sum()), "p": mcnemar_exact(n01, n10)}


def bootstrap_ci(correct, groups=None, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05):
    """IC percentile de l'accuracy ; rééchantillonnage par groupe (patient) si fourni."""
    correct = np.asarray(correct, float)
    rng = np.random.RandomState(seed)
    if groups is None:
        idx = rng.randint(0, len(correct), size=(n_boot, len(correct)))
        stats = correct[idx].mean(axis=1)
    else:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        s = np.bincount(inv, weights=correct)
        c = np.bincount(inv).astype(float)
        draws = rng.randint(0, len(uniq), size=(n_boot, len(uniq)))
        stats = s[draws].sum(axis=1) / c[draws].sum(axis=1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def majority_vote(labels: list) -> str | None:
    labs = [x for x in labels if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not labs:
        return None
    cnt = Counter(labs)
    top = max(cnt.values())
    return next(x for x in labs if cnt[x] == top)


def vote_route(labels: list, routes: list, vote) -> str | None:
    """Route d'une paire dont le vote est unknown : vote majoritaire des routes des
    répétitions qui ont répondu unknown (égalité -> première rep). None sinon."""
    if vote != "unknown":
        return None
    rs = [r for l, r in zip(labels, routes) if l == "unknown" and isinstance(r, str)]
    return majority_vote(rs)


def transitions(gold, ctype, pred_a, pred_b) -> tuple[Counter, Counter]:
    """Paires justes en A rendues fausses par B (cassées, clé = type, gold -> pred B) et
    paires fausses en A rendues justes par B (corrigées, clé = type, gold -> pred A)."""
    broken, fixed = Counter(), Counter()
    for t, g, a, b in zip(ctype, gold, pred_a, pred_b):
        if a == g and b != g:
            broken[(t, g, b)] += 1
        elif a != g and b == g:
            fixed[(t, g, a)] += 1
    return broken, fixed


# --- chargement -------------------------------------------------------------
def read_results(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    # dernière ligne par paire ; une ligne réussie prime sur une erreur
    df["_ok"] = df["error"].isna()
    df = df.reset_index().sort_values(["_ok", "index"]).drop_duplicates("annotation_id", keep="last")
    return df.drop(columns=["_ok", "index"]).set_index("annotation_id").sort_index()


def group_runs(paths: list[Path]) -> dict[str, dict]:
    runs: dict[str, dict] = {}
    for p in paths:
        m = FNAME.match(p.name)
        if not m:
            raise SystemExit(f"nom de fichier inattendu : {p.name}")
        key = f"{m['run']}-{m['split']}"
        r = runs.setdefault(key, {"split": m["split"], "reps": {}})
        r["reps"][int(m["rep"])] = read_results(p)
    return runs


# --- rapport ----------------------------------------------------------------
def eval_block(d: pd.DataFrame, title: str) -> dict:
    """d : colonnes gold, pred, criterion_type, patient_id (pred non nul)."""
    n = len(d)
    correct = (d.gold == d.pred).to_numpy()
    acc = correct.mean()
    lo, hi = bootstrap_ci(correct, d.patient_id.to_numpy())
    kappa = cohen_kappa(d.gold, d.pred)
    elim = np.array([is_eliminating(t, g, p) for t, g, p in zip(d.criterion_type, d.gold, d.pred)])
    n_err = int((~correct).sum())
    unk_unmet_inc = int(((d.gold == "unknown") & (d.pred == "unmet") & (d.criterion_type == "inclusion")).sum())
    unk_met_exc = int(((d.gold == "unknown") & (d.pred == "met") & (d.criterion_type == "exclusion")).sum())
    print(f"\n--- {title} (n={n}, patients={d.patient_id.nunique()}) ---")
    print(f"accuracy = {acc:.3f}  [IC95 bootstrap patients : {lo:.3f} ; {hi:.3f}]   kappa = {kappa:.3f}")
    print("matrice de confusion (lignes = gold, colonnes = prédit) :")
    print(confusion(d.gold, d.pred).to_string())
    for t in ("inclusion", "exclusion"):
        s = d[d.criterion_type == t]
        if len(s):
            print(f"  {t:9s} : n={len(s)} accuracy={(s.gold == s.pred).mean():.3f} "
                  f"kappa={cohen_kappa(s.gold, s.pred):.3f}")
            print("    " + confusion(s.gold, s.pred).to_string().replace("\n", "\n    "))
    print(f"erreurs = {n_err} ; erreurs qui écartent le patient = {int(elim.sum())} "
          f"({elim.mean():.1%} de toutes les paires ; "
          f"{(elim.sum() / n_err if n_err else float('nan')):.1%} des erreurs)")
    print(f"  dont gold=unknown, prédit=unmet, inclusion = {unk_unmet_inc} ; "
          f"gold=unknown, prédit=met, exclusion = {unk_met_exc}")
    return {"acc": acc, "ci": (lo, hi), "kappa": kappa, "n": n, "elim": int(elim.sum()), "errors": n_err}


def evaluate_run(name: str, run: dict, gold: pd.DataFrame, results_dir: Path) -> pd.Series:
    reps = run["reps"]
    keys = sorted(reps)
    ids = sorted(set().union(*[set(reps[k].index) for k in keys]) & set(gold.index))
    gold = gold.loc[ids]
    labels = pd.DataFrame({f"rep{k}": reps[k]["label"] for k in keys}).reindex(ids)
    print(f"\n================ {name} ({len(keys)} répétition(s)) ================")
    all_rec = pd.concat([reps[k] for k in keys])
    n_err = int(all_rec["error"].notna().sum())
    print(f"modèle(s) : {sorted(all_rec['model'].dropna().unique().tolist())}")
    print(f"appels sans label valide : {n_err} ; paires sans résultat (rep manquante) : "
          f"{int(labels.isna().any(axis=1).sum())}")
    print(f"coût total = {all_rec['cost'].sum():.4f} $ ; latence médiane = {all_rec['latency_s'].median():.2f} s ; "
          f"tokens prompt/complétion (dont raisonnement) = {int(all_rec['prompt_tokens'].sum())}/"
          f"{int(all_rec['completion_tokens'].sum())} ({int(all_rec['reasoning_tokens'].sum())})")
    if len(keys) > 1:
        accs = [(labels[c] == gold.gold).where(labels[c].notna()).mean() for c in labels]
        complete = labels.dropna()
        changed = (complete.nunique(axis=1) > 1).mean() if len(complete) else float("nan")
        print("variance entre répétitions : accuracy par rep = "
              + ", ".join(f"{a:.3f}" for a in accs)
              + f" (min {min(accs):.3f}, max {max(accs):.3f}) ; "
              f"part de paires dont le label change = {changed:.1%} (sur {len(complete)} paires complètes)")
    vote = labels.apply(lambda r: majority_vote(r.tolist()), axis=1)
    d = gold.assign(pred=vote).dropna(subset=["pred"])
    title = "vote majoritaire" if len(keys) > 1 else "prédictions"
    eval_block(d, title)
    routes = pd.DataFrame({f"rep{k}": reps[k]["route"] if "route" in reps[k] else None for k in keys}).reindex(ids)
    route = pd.Series({aid: vote_route(labels.loc[aid].tolist(), routes.loc[aid].tolist(), vote.loc[aid])
                       for aid in ids}, dtype=object)
    if routes.notna().any().any():
        unk = d[d.pred == "unknown"].assign(route=route)
        print(f"\nroutes parmi les {len(unk)} unknown prédits (vote) : "
              + ", ".join(f"{k} = {v}" for k, v in unk.route.fillna("absente").value_counts().items()))
        print("  par type et gold (lignes) x route (colonnes) :")
        tab = pd.crosstab([unk.criterion_type, unk.gold], unk.route.fillna("absente"))
        print("    " + tab.to_string().replace("\n", "\n    "))
    # désaccords pour lecture humaine
    first = reps[keys[0]]
    dis = d[d.pred != d.gold]
    out = results_dir / f"disagreements-{name}.jsonl"
    with out.open("w") as f:
        for aid, r in dis.iterrows():
            rats = {f"rep{k}": (reps[k]["rationale"].get(aid) if aid in reps[k].index else None) for k in keys}
            f.write(json.dumps({
                "annotation_id": int(aid), "patient_id": r.patient_id, "criterion_type": r.criterion_type,
                "criterion_text": r.criterion_text, "trial_title": r.trial_title, "gold": r.gold,
                "pred": r.pred, "route": route.get(aid), "rep_labels": labels.loc[aid].tolist(),
                "evidence": first["evidence"].get(aid) if aid in first.index else None,
                "rationales": rats, "gpt4_label": r.gpt4_label, "note": r.note,
            }, ensure_ascii=False) + "\n")
    print(f"désaccords exportés : {out} ({len(dis)} paires)")
    return vote


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--gpt4", action="store_true", help="évaluer aussi gpt4_label comme pseudo-système")
    ap.add_argument("--split", default=None, help="split pour --gpt4 sans fichier (défaut : dev)")
    a = ap.parse_args(argv)
    runs = group_runs(a.files)
    splits = {r["split"] for r in runs.values()} or {a.split or "dev"}
    if len(splits) > 1:
        raise SystemExit("fichiers de splits différents")
    split = splits.pop()
    gold = load_split(split).set_index("annotation_id").sort_index()
    results_dir = a.files[0].parent if a.files else Path("results")
    systems: dict[str, pd.Series] = {}
    for name, run in runs.items():
        systems[name] = evaluate_run(name, run, gold, results_dir)
    if a.gpt4:
        print(f"\n================ gpt4_label ({split}, pseudo-système) ================")
        eval_block(gold.assign(pred=gold.gpt4_label), "gpt4_label")
        systems["gpt4_label"] = gold.gpt4_label
    names = list(systems)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            x, y = systems[names[i]], systems[names[j]]
            common = x.dropna().index.intersection(y.dropna().index)
            g = gold.gold.loc[common]
            m = mcnemar(x.loc[common] == g, y.loc[common] == g)
            print(f"\nMcNemar exact {names[i]} (A) vs {names[j]} (B), n={len(common)} : "
                  f"A juste/B faux = {m['a_only']}, A faux/B juste = {m['b_only']}, "
                  f"tous deux justes = {m['both']}, tous deux faux = {m['neither']}, p = {m['p']:.4g}")
            ct = gold.criterion_type.loc[common]
            broken, fixed = transitions(g, ct, x.loc[common], y.loc[common])
            for head, cnt in (("cassées par B (A juste, B faux) ; mode = gold -> prédit B", broken),
                              ("corrigées par B (A faux, B juste) ; mode = gold -> prédit A", fixed)):
                print(f"  paires {head} : {sum(cnt.values())}")
                for (t, gl, pr), n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
                    print(f"    {t:9s} {gl} -> {pr} : {n}")


if __name__ == "__main__":
    main()
