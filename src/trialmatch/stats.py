"""Statistiques descriptives : `uv run python -m trialmatch.stats`."""
from __future__ import annotations

import re

import pandas as pd

from .data import GOLD_VALUES, load_split

_NUMBERED = re.compile(r"^\s*\d+\.\s", re.M)


def count_sentences(note: str) -> int:
    """Les notes sont en phrases numérotées ('0. ...'), sinon repli sur un découpage par ponctuation."""
    n = len(_NUMBERED.findall(note))
    return n if n else len([s for s in re.split(r"(?<=[.!?])\s+", note.strip()) if s])


def count_words(note: str) -> int:
    return len(_NUMBERED.sub("", note).split())


def is_eliminating_error(row) -> bool:
    """Erreur GPT-4 qui écarte le patient : unmet prédit pour une inclusion dont gold != unmet,
    ou met prédit pour une exclusion dont gold != met."""
    if row.criterion_type == "inclusion":
        return row.gpt4_label == "unmet" and row.gold != "unmet"
    return row.gpt4_label == "met" and row.gold != "met"


def summarize(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== {name} ===")
    print(f"paires={len(df)}  patients={df.patient_id.nunique()}  essais={df.trial_id.nunique()}")
    print("gold par criterion_type (comptes) :")
    ct = pd.crosstab(df.criterion_type, df.gold).reindex(columns=list(GOLD_VALUES), fill_value=0)
    print(ct.to_string())
    print(f"part unknown = {(df.gold == 'unknown').mean():.1%}")
    notes = df.drop_duplicates("patient_id").note
    for label, f in (("mots", count_words), ("phrases", count_sentences)):
        v = notes.map(f)
        print(f"longueur des notes ({label}) : min={v.min()} médiane={v.median():.0f} max={v.max()}")
    agree = (df.gpt4_label == df.gold)
    print(f"accord brut gpt4_label vs gold = {agree.mean():.1%} ({agree.sum()}/{len(df)})")
    err = df[~agree]
    elim = err[err.apply(is_eliminating_error, axis=1)]
    share = len(elim) / len(err) if len(err) else float("nan")
    print(f"erreurs GPT-4 = {len(err)} ; dont qui écartent le patient = {len(elim)} ({share:.1%})")


def main() -> None:
    parts = {n: load_split(n) for n in ("dev", "heldout")}
    for n, d in parts.items():
        summarize(n, d)
    summarize("total", pd.concat(parts.values()))


if __name__ == "__main__":
    main()
