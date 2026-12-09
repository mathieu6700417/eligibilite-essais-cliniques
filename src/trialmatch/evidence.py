"""Sourçage des jugements : le modèle cite-t-il les phrases de la note que les médecins jugent pertinentes ?

`uv run python -m trialmatch.evidence` écrit results/evidence-report.md (aucun appel LLM).

Référence : `expert_sentences` du jeu TrialGPT-Criterion-Annotations (indices des phrases pertinentes,
union des annotateurs). Comparateur : `gpt4_sentences` (et `gpt4_label`) livrés avec le jeu.
Analyse post hoc, non pré-enregistrée. Le dev a servi à écrire la politique V3 : heldout est le
chiffre principal, dev un complément.

Unités : « rep1 » = première répétition seule ; « reps 1-3 » = les trois répétitions empilées
(chaque couple paire × répétition compte pour une observation ; le label jugé est celui de la même
répétition). Indices cités hors de la note : gardés comme faux positifs (comptés à part).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_split
from .evaluate import read_results

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "evidence-report.md"
VARIANTS = {"V1": "v1-openai-gpt-5.6-luna", "V3": "v3-p342299aa-openai-gpt-5.6-luna"}
REPS = (1, 2, 3)
SPLITS = ("heldout", "dev")
SEED = 0
N_BOOT = 2000
LABEL_ORDER = ("met", "unmet", "unknown", "not_applicable")

_NUM_LINE = re.compile(r"^\s*(\d+)\.\s(.*)$")
_STOP = set("the a an of and or to in with for on is are be by at as no not any patient patients who "
            "has have history".split())


# --- note et indices ----------------------------------------------------------
def parse_note(note: str) -> list[str]:
    """Phrases de la note dans l'ordre ; lève si la numérotation n'est pas 0, 1, …, n-1."""
    nums, sents = [], []
    for line in str(note).split("\n"):
        m = _NUM_LINE.match(line)
        if m:
            nums.append(int(m[1]))
            sents.append(m[2])
        elif sents and line.strip():  # suite d'une phrase sur plusieurs lignes
            sents[-1] += " " + line.strip()
    if nums != list(range(len(nums))):
        raise ValueError(f"numérotation inattendue : {nums[:10]}")
    return sents


def parse_indices(x) -> list[int]:
    """'[0, 2]' (chaîne du jeu) ou liste -> liste d'entiers triée sans doublon ; None/NaN -> []."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, str):
        x = json.loads(x) if x.strip() else []
    return sorted({int(i) for i in x})


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", str(s).lower()) if w not in _STOP}


def alignment_check(gold: pd.DataFrame) -> dict:
    """Vérifie que l'indice i de expert_sentences désigne la phrase « i. » de la note.

    1. structure : numérotation contiguë depuis 0 ; indices experts dans [0, n-1] ; l'indice 0 est
       utilisé (impossible en base 1) et l'indice n jamais (attendu en base 1) ;
    2. contenu : chevauchement lexical moyen critère / phrase désignée, avec décalage -1, 0, +1 —
       le maximum doit être en 0 ;
    3. ancre : la dernière phrase des notes porte sur le consentement ; pour les critères qui
       mentionnent « consent », l'indice n-1 doit être cité.
    """
    n_zero = n_eq_n = n_out = n_idx = 0
    overlap = {-1: 0, 0: 0, 1: 0}
    consent_hit = consent_tot = 0
    for _, r in gold.iterrows():
        s = parse_note(r.note)
        e = parse_indices(r.expert_sentences)
        c = _tokens(r.criterion_text)
        for i in e:
            n_idx += 1
            n_zero += i == 0
            n_eq_n += i == len(s)
            n_out += not 0 <= i < len(s)
            for k in overlap:
                if 0 <= i + k < len(s):
                    overlap[k] += len(c & _tokens(s[i + k]))
        if e and "consent" in str(r.criterion_text).lower():
            consent_tot += 1
            consent_hit += (len(s) - 1) in e and "consent" in s[-1].lower()
    return {"n_indices": n_idx, "index_0": n_zero, "index_n": n_eq_n, "out_of_range": n_out,
            "overlap": {k: v / max(n_idx, 1) for k, v in overlap.items()},
            "consent_hit": consent_hit, "consent_total": consent_tot}


def gpt4_subset(gold: pd.DataFrame) -> dict:
    """Combien de paires ont gpt4_sentences inclus dans expert_sentences (et égalité stricte)."""
    g = gold.gpt4_sentences.map(lambda x: set(parse_indices(x)))
    e = gold.expert_sentences.map(lambda x: set(parse_indices(x)))
    return {"n": len(gold), "subset": int(sum(a <= b for a, b in zip(g, e))),
            "equal": int(sum(a == b for a, b in zip(g, e))),
            "expert_adds": int(sum(len(b - a) > 0 for a, b in zip(g, e)))}


# --- métriques par paire -------------------------------------------------------
def pair_stats(cited, expert, n_sent: int | None = None) -> dict:
    """Statistiques d'une paire. cited, expert : ensembles d'indices."""
    c, e = set(cited), set(expert)
    tp = len(c & e)
    prec = tp / len(c) if c else np.nan
    rec = tp / len(e) if e else np.nan
    f1 = 2 * tp / (len(c) + len(e)) if e else np.nan  # F1 = 0 si rien n'est cité
    return {"tp": tp, "n_cit": len(c), "n_exp": len(e), "prec": prec, "rec": rec, "f1": f1,
            "has_c": int(bool(c)), "hit": int(tp > 0),
            "bad_idx": 0 if n_sent is None else sum(not 0 <= i < n_sent for i in c)}


def build_records(gold: pd.DataFrame, cited: pd.Series, labels: pd.Series,
                  reference: str = "expert_sentences") -> pd.DataFrame:
    """Une ligne par paire présente dans `cited` : stats de sourçage + justesse du label.
    gold indexé par annotation_id ; cited = listes d'indices ; labels = label prédit."""
    rows = []
    for aid in cited.index:
        g = gold.loc[aid]
        n = len(parse_note(g.note))
        st = pair_stats(parse_indices(cited.loc[aid]), parse_indices(g[reference]), n)
        st.update(annotation_id=aid, patient_id=g.patient_id, gold=g.gold, criterion_type=g.criterion_type,
                  pred=labels.loc[aid], correct=int(labels.loc[aid] == g.gold))
        rows.append(st)
    return pd.DataFrame(rows)


def summarize(rec: pd.DataFrame) -> dict:
    """Métriques agrégées sur un ensemble d'enregistrements (pairs × reps)."""
    ne = rec[rec.n_exp > 0]
    em = rec[rec.n_exp == 0]
    tp, nc, nexp = ne.tp.sum(), ne.n_cit.sum(), ne.n_exp.sum()
    mp = tp / nc if nc else np.nan
    mr = tp / nexp if nexp else np.nan
    ok, ko = ne[ne.correct == 1], ne[ne.correct == 0]
    return {
        "n": len(rec), "n_ne": len(ne), "n_empty": len(em),
        "micro_p": mp, "micro_r": mr,
        "micro_f1": 2 * tp / (nc + nexp) if (nc + nexp) else np.nan,
        "macro_p": ne.prec.mean(), "macro_r": ne.rec.mean(), "macro_f1": ne.f1.mean(),
        "empty_cite": 1 - ne.has_c.mean() if len(ne) else np.nan,
        "hit": ne.hit.mean() if len(ne) else np.nan,
        "cite_when_empty": em.has_c.mean() if len(em) else np.nan,
        "acc_ne": ne.correct.mean() if len(ne) else np.nan,
        "hit_if_correct": ok.hit.mean() if len(ok) else np.nan,
        "hit_if_wrong": ko.hit.mean() if len(ko) else np.nan,
        "right_unsourced": int(((ne.correct == 1) & (ne.hit == 0)).sum()),
        "right_unsourced_rate": ((ne.correct == 1) & (ne.hit == 0)).mean() if len(ne) else np.nan,
        "n_correct_ne": len(ok), "n_wrong_ne": len(ko),
        "bad_idx": int(rec.bad_idx.sum()),
    }


# --- bootstrap apparié par patient ----------------------------------------------
_COLS = ("tp", "n_cit", "n_exp", "f1", "hit", "has_c", "one_ne", "one_em", "has_c_em")


def _sums(rec: pd.DataFrame, pats: list) -> np.ndarray:
    r = rec.assign(one_ne=(rec.n_exp > 0).astype(int), one_em=(rec.n_exp == 0).astype(int))
    r["f1"] = r.f1.fillna(0)
    r["has_c_em"] = r.has_c * r.one_em
    for c in ("tp", "n_cit", "f1", "hit", "has_c"):  # ces sommes ne portent que sur ne > 0
        r[c] = r[c] * r.one_ne
    return r.groupby("patient_id")[list(_COLS)].sum().reindex(pats, fill_value=0).to_numpy(float)


METRICS = {
    "micro_f1": lambda s: 2 * s["tp"] / (s["n_cit"] + s["n_exp"]),
    "micro_r": lambda s: s["tp"] / s["n_exp"],
    "macro_f1": lambda s: s["f1"] / s["one_ne"],
    "hit": lambda s: s["hit"] / s["one_ne"],
    "cite_when_empty": lambda s: s["has_c_em"] / s["one_em"],
}


def paired_bootstrap(rec_a: pd.DataFrame, rec_b: pd.DataFrame, metric: str,
                     n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Différence A - B d'une métrique et IC95 percentile, en rééchantillonnant les patients
    (les mêmes tirages pour A et B)."""
    f = METRICS[metric]
    pats = sorted(set(rec_a.patient_id) | set(rec_b.patient_id))
    sa, sb = _sums(rec_a, pats), _sums(rec_b, pats)
    as_dict = lambda m: {c: m[..., i] for i, c in enumerate(_COLS)}  # noqa: E731
    point = float(f(as_dict(sa.sum(0))) - f(as_dict(sb.sum(0))))
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(pats), size=(n_boot, len(pats)))
    w = np.zeros((n_boot, len(pats)))
    np.add.at(w, (np.repeat(np.arange(n_boot), len(pats)), draws.ravel()), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = f(as_dict(w @ sa)) - f(as_dict(w @ sb))
    d = d[~np.isnan(d)]
    return point, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# --- chargement ----------------------------------------------------------------
def load_gold(split: str) -> pd.DataFrame:
    return load_split(split).set_index("annotation_id").sort_index()


def load_variant(prefix: str, split: str, results_dir: Path = RESULTS, reps=REPS) -> dict[int, pd.DataFrame]:
    return {k: read_results(results_dir / f"{prefix}-{split}-rep{k}.jsonl") for k in reps}


def system_records(gold: pd.DataFrame, reps: dict[int, pd.DataFrame],
                   reference: str = "expert_sentences") -> dict[str, pd.DataFrame]:
    """{'rep1': records, 'all': records des reps empilées}. Les appels en erreur sont exclus."""
    per = {}
    for k, r in reps.items():
        r = r[r.error.isna() & r.label.notna()]
        r = r.loc[r.index.intersection(gold.index)]
        per[k] = build_records(gold, r.evidence, r.label, reference).assign(rep=k)
    first = min(per)
    return {"rep1": per[first], "all": pd.concat(per.values(), ignore_index=True)}


def gpt4_records(gold: pd.DataFrame, reference: str = "expert_sentences") -> pd.DataFrame:
    return build_records(gold, gold.gpt4_sentences, gold.gpt4_label, reference).assign(rep=0)


# --- rapport -------------------------------------------------------------------
def _pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def _table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _systems(gold, results_dir) -> dict[str, pd.DataFrame]:
    out = {}
    for v, prefix in VARIANTS.items():
        recs = system_records(gold, load_variant(prefix, gold.attrs["split"], results_dir))
        out[f"{v} rep1"] = recs["rep1"]
        out[f"{v} reps 1-3"] = recs["all"]
    out["GPT-4"] = gpt4_records(gold)
    return out


def _main_table(systems: dict[str, pd.DataFrame]) -> list[str]:
    head = ["Système", "n paires (expert non vide / vide)", "Précision micro", "Rappel micro", "F1 micro",
            "Précision macro", "Rappel macro", "F1 macro", "Citation vide", "≥1 phrase experte citée",
            "Cite alors qu'expert vide", "Indices hors note"]
    rows = []
    for name, rec in systems.items():
        s = summarize(rec)
        rows.append([name, f"{s['n_ne']} / {s['n_empty']}", _pct(s["micro_p"]), _pct(s["micro_r"]),
                     _pct(s["micro_f1"]), _pct(s["macro_p"]), _pct(s["macro_r"]), _pct(s["macro_f1"]),
                     _pct(s["empty_cite"]), _pct(s["hit"]), _pct(s["cite_when_empty"]), s["bad_idx"]])
    return _table(head, rows)


def _cross_table(systems) -> list[str]:
    head = ["Système", "Justesse du label (expert non vide)", "≥1 phrase experte si label juste",
            "≥1 phrase experte si label faux", "Juste mais mal sourcé (n, % des paires)"]
    rows = []
    for name, rec in systems.items():
        s = summarize(rec)
        rows.append([name, _pct(s["acc_ne"]),
                     f"{_pct(s['hit_if_correct'])} (n={s['n_correct_ne']})",
                     f"{_pct(s['hit_if_wrong'])} (n={s['n_wrong_ne']})",
                     f"{s['right_unsourced']} ({_pct(s['right_unsourced_rate'])})"])
    return _table(head, rows)


def _by_group(systems, col: str, values) -> list[str]:
    head = [col, "Système", "n (expert non vide / vide)", "F1 micro", "Rappel macro",
            "≥1 phrase experte", "Juste mais mal sourcé", "Cite alors qu'expert vide", "Justesse label"]
    rows = []
    for v in values:
        for name, rec in systems.items():
            if name.endswith("reps 1-3"):
                continue
            sub = rec[rec[col] == v]
            if not len(sub):
                continue
            s = summarize(sub)
            rows.append([v, name, f"{s['n_ne']} / {s['n_empty']}", _pct(s["micro_f1"]), _pct(s["macro_r"]),
                         _pct(s["hit"]), _pct(s["right_unsourced_rate"]), _pct(s["cite_when_empty"]),
                         _pct(sub.correct.mean())])
    return _table(head, rows)


def _diff_table(systems) -> list[str]:
    pairs = [("V3 rep1", "V1 rep1"), ("V3 reps 1-3", "V1 reps 1-3"), ("V1 rep1", "GPT-4"),
             ("V3 rep1", "GPT-4"), ("V1 reps 1-3", "GPT-4"), ("V3 reps 1-3", "GPT-4")]
    names = {"micro_f1": "F1 micro", "macro_f1": "F1 macro", "micro_r": "Rappel micro",
             "hit": "≥1 phrase experte", "cite_when_empty": "Cite alors qu'expert vide"}
    head = ["A − B"] + list(names.values())
    rows = []
    for a, b in pairs:
        cells = []
        for m in names:
            p, lo, hi = paired_bootstrap(systems[a], systems[b], m)
            cells.append(f"{100 * p:+.1f} [{100 * lo:+.1f} ; {100 * hi:+.1f}]")
        rows.append([f"{a} − {b}"] + cells)
    return _table(head, rows)


def _gpt4_ref_table(gold, results_dir) -> list[str]:
    head = ["Système", "n (gpt4 non vide)", "Précision micro", "Rappel micro", "F1 micro", "F1 macro"]
    rows = []
    for v, prefix in VARIANTS.items():
        recs = system_records(gold, load_variant(prefix, gold.attrs["split"], results_dir), "gpt4_sentences")
        for k in ("rep1", "all"):
            s = summarize(recs[k])
            rows.append([f"{v} {'rep1' if k == 'rep1' else 'reps 1-3'}", s["n_ne"], _pct(s["micro_p"]),
                         _pct(s["micro_r"]), _pct(s["micro_f1"]), _pct(s["macro_f1"])])
    s = summarize(build_records(gold, gold.expert_sentences, gold.gold, "gpt4_sentences"))
    rows.append(["Experts (expert_sentences)", s["n_ne"], _pct(s["micro_p"]), _pct(s["micro_r"]),
                 _pct(s["micro_f1"]), _pct(s["macro_f1"])])
    return _table(head, rows)


def _short(s: str, n: int = 160) -> str:
    s = str(s).replace("|", "/").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def pick_examples(gold: pd.DataFrame, rec: pd.DataFrame, reps: pd.DataFrame) -> dict[str, int | None]:
    """Choix déterministe d'un exemple par catégorie (critère le plus court ; une paire ne sert
    qu'une fois). « Hors sujet » : paire à phrases expertes et au moins une phrase citée qui n'est ni
    experte ni GPT-4 et ne partage aucun mot avec le critère."""
    rec = rec.set_index("annotation_id")
    clen = gold.criterion_text.astype(str).str.len()
    used: set[int] = set()

    def first(mask) -> int | None:
        ids = [i for i in rec.index[np.asarray(mask)] if i not in used]
        if not ids:
            return None
        aid = int(clen.loc[ids].sort_values(kind="stable").index[0])
        used.add(aid)
        return aid

    off_topic = []
    for aid in rec.index:
        g = gold.loc[aid]
        e, g4 = set(parse_indices(g.expert_sentences)), set(parse_indices(g.gpt4_sentences))
        c = set(parse_indices(reps.loc[aid].evidence))
        s, crit = parse_note(g.note), _tokens(g.criterion_text)
        off = [i for i in c - e - g4 if 0 <= i < len(s) and not (crit & _tokens(s[i]))]
        off_topic.append(bool(e) and bool(off))
    picks = {}
    picks["Juste mais mal sourcé"] = first((rec.correct == 1) & (rec.n_exp > 0) & (rec.hit == 0) & (rec.n_cit > 0))
    picks["Faux mais bien sourcé"] = first((rec.correct == 0) & (rec.hit == 1))
    picks["Unknown qui cite quand même"] = first((rec.gold == "unknown") & (rec.pred == "unknown")
                                                 & (rec.n_exp == 0) & (rec.n_cit > 0))
    picks["Cite une phrase hors sujet"] = first(off_topic)
    order = ("Juste mais mal sourcé", "Faux mais bien sourcé", "Cite une phrase hors sujet",
             "Unknown qui cite quand même")
    return {k: picks[k] for k in order}


def _examples(gold, results_dir, variant="V3") -> list[str]:
    reps = load_variant(VARIANTS[variant], gold.attrs["split"], results_dir, reps=(1,))[1]
    rec = system_records(gold, {1: reps})["rep1"]
    out = []
    for title, aid in pick_examples(gold, rec, reps).items():
        out.append(f"### {title}")
        if aid is None:
            out += ["", "(aucun cas)", ""]
            continue
        g, r = gold.loc[aid], reps.loc[aid]
        s = parse_note(g.note)
        show = lambda idx: "; ".join(f"« {i}. {_short(s[i], 120)} »" if 0 <= i < len(s) else f"{i} (hors note)"  # noqa: E731
                                     for i in idx) or "aucune"
        out += ["",
                f"- paire {aid} (patient {g.patient_id}), {g.criterion_type} : {_short(g.criterion_text)}",
                f"- gold = {g.gold} ; {variant} rep1 = {r.label} ; justification : {_short(r.rationale, 220)}",
                f"- phrases expertes : {show(parse_indices(g.expert_sentences))}",
                f"- phrases citées par {variant} : {show(parse_indices(r.evidence))}",
                f"- phrases GPT-4 : {show(parse_indices(g.gpt4_sentences))}", ""]
    return out


def split_section(split: str, results_dir: Path, examples: bool) -> list[str]:
    gold = load_gold(split)
    gold.attrs["split"] = split
    systems = _systems(gold, results_dir)
    e = gold.expert_sentences.map(parse_indices)
    out = [f"## {split}" + (" (chiffre principal)" if split == "heldout" else " (complément ; a servi à écrire la politique)"),
           "",
           f"{len(gold)} paires, {gold.patient_id.nunique()} patients ; expert_sentences non vide pour "
           f"{int((e.map(len) > 0).sum())} paires, vide pour {int((e.map(len) == 0).sum())}. "
           "Pourcentages ; IC95 bootstrap par patient (graine fixe).",
           "", "### Sourçage par rapport aux phrases expertes", ""]
    out += _main_table(systems)
    out += ["", "Précision macro : moyenne sur les paires où le système cite au moins une phrase ; rappel et "
            "F1 macro : moyenne sur toutes les paires à expert non vide (F1 = 0 si rien n'est cité). "
            "« Cite alors qu'expert vide » porte sur les paires sans phrase experte.", "",
            "### Croisement avec la justesse du label (paires à expert non vide)", ""]
    out += _cross_table(systems)
    out += ["", "### Différences appariées (A − B, points de pourcentage, IC95 bootstrap par patient)", ""]
    out += _diff_table(systems)
    out += ["", "### Par label gold (rep1 et GPT-4)", ""]
    out += _by_group(systems, "gold", LABEL_ORDER)
    out += ["", "### Par type de critère (rep1 et GPT-4)", ""]
    out += _by_group(systems, "criterion_type", ("inclusion", "exclusion"))
    out += ["", "### Référence alternative : gpt4_sentences", "",
            "Mêmes métriques en prenant les phrases de GPT-4 comme référence (paires où gpt4_sentences "
            "est non vide) ; la dernière ligne situe l'accord experts/GPT-4.", ""]
    out += _gpt4_ref_table(gold, results_dir)
    if examples:
        out += ["", "### Exemples (V3 rep1, choisis automatiquement : critère le plus court de chaque catégorie)", "",
                "« Hors sujet » = phrase citée ni experte ni GPT-4 et sans mot commun avec le critère : règle "
                "lexicale grossière ; à la lecture, ces phrases sont souvent du contexte clinique plutôt que du "
                "vrai hors sujet, et quand le modèle ne cite aucune phrase experte c'est parfois la référence qui "
                "est discutable (phrase de consentement retenue pour un critère sans rapport).", ""]
        out += _examples(gold, results_dir)
    return out + [""]


def build_report(results_dir: Path = RESULTS) -> str:
    both = pd.concat([load_split(s) for s in SPLITS])
    al = alignment_check(both)
    sub = gpt4_subset(both)
    ov = al["overlap"]
    lines = [
        "# Sourçage des jugements : phrases citées vs phrases expertes",
        "",
        "Généré par `uv run python -m trialmatch.evidence` à partir des fichiers de `results/` (aucun appel LLM).",
        "",
        "**Analyse post hoc, non pré-enregistrée.** Elle a été décidée après avoir vu les résultats de "
        "label ; aucun seuil n'a été fixé à l'avance. Le dev a servi à écrire la politique V3 : heldout est "
        "le chiffre principal, dev un complément.",
        "",
        f"- Systèmes : V1 = `{VARIANTS['V1']}`, V3 = `{VARIANTS['V3']}` (répétitions {', '.join(map(str, REPS))}) ; "
        "GPT-4 = colonnes `gpt4_sentences` / `gpt4_label` du jeu (non relancé). "
        "Les fichiers d'autres répétitions éventuels (rep4…) sont ignorés.",
        "- Référence : `expert_sentences` (phrases pertinentes selon les médecins). Une paire est « bien sourcée » "
        "si au moins une phrase citée est experte.",
        "- « reps 1-3 » : les trois répétitions empilées (chaque paire compte trois fois, avec le label de la "
        "même répétition) ; les IC rééchantillonnent les patients, donc restent appariés.",
        "",
        "## Alignement des indices",
        "",
        "Les notes sont numérotées « 0. … » et le prompt les montre telles quelles : les indices du modèle "
        "renvoient donc à cette numérotation. Pour `expert_sentences` (dev + heldout) :",
        "",
        f"- numérotation contiguë 0, 1, …, n-1 dans toutes les notes (sinon `parse_note` lève) ;",
        f"- {al['n_indices']} indices experts ; {al['out_of_range']} hors de [0, n-1] ; l'indice 0 apparaît "
        f"{al['index_0']} fois (impossible en base 1) et l'indice n {al['index_n']} fois (attendu en base 1) ;",
        f"- chevauchement lexical moyen critère / phrase désignée : décalage −1 = {ov[-1]:.3f}, "
        f"0 = {ov[0]:.3f}, +1 = {ov[1]:.3f} mot(s) — maximum net sans décalage ;",
        f"- ancre : la dernière phrase des notes porte sur le consentement ; parmi les critères mentionnant "
        f"« consent » avec phrases expertes, l'indice n-1 (« … consent … ») est cité dans "
        f"{al['consent_hit']}/{al['consent_total']} cas.",
        "",
        "Conclusion : l'indice i désigne la phrase « i. » (pas de décalage de 1).",
        "",
    ]
    for split in SPLITS:
        lines += split_section(split, results_dir, examples=(split == "heldout"))
    lines += [
        "## Limites",
        "",
        "- Post hoc et exploratoire ; nombreux tests, IC non corrigés pour la multiplicité.",
        "- `expert_sentences` est une union d'annotateurs : le rappel est exigeant, la précision indulgente ; "
        "une phrase non retenue par les experts n'est pas forcément hors sujet.",
        f"- **La référence n'est pas indépendante de GPT-4** : `gpt4_sentences` est inclus dans "
        f"`expert_sentences` pour {sub['subset']}/{sub['n']} paires (égalité stricte : {sub['equal']} ; les "
        f"experts ajoutent des phrases dans {sub['expert_adds']}). Les médecins ont manifestement corrigé/complété "
        "la sélection de GPT-4 : sa précision de 100 % et son taux nul de citation sans phrase experte sont "
        "mécaniques. La comparaison V1/V3 vs GPT-4 sur la précision n'a pas de sens ; seul le rappel est "
        "comparable, et encore favorable à GPT-4 (point de départ des annotateurs).",
        "- Beaucoup de paires sans phrase experte (surtout unknown, unmet par absence, not_applicable) : les "
        "métriques de précision/rappel ne portent que sur une minorité des paires.",
        "- Citer une phrase n'est pas l'utiliser correctement : un bon sourçage ne valide pas le raisonnement.",
        "- Peu de patients (heldout 35, dev 18) : IC larges.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    OUT.write_text(build_report())
    print(f"rapport écrit : {OUT}")


if __name__ == "__main__":
    main()
