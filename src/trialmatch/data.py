"""Téléchargement, normalisation et découpage du jeu ncbi/TrialGPT-Criterion-Annotations.

Licence (page HF) : "other", nom "public-domain" ; fichier LICENSE = notice du domaine public
américain (NCBI/NLM, "United States Government Work"), sans restriction d'usage.
Citation demandée : Jin et al., "Matching Patients to Clinical Trials with Large Language Models".
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PARQUET_URL = (
    "https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations/resolve/main/"
    "data/train-00000-of-00001.parquet"
)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "train.parquet"
SEED = 42
DEV_FRACTION = 0.4

# met = le critère est vrai pour le patient, quel que soit son type.
LABEL_MAP = {
    "included": "met",
    "not included": "unmet",
    "excluded": "met",
    "not excluded": "unmet",
    "not enough information": "unknown",
    "not applicable": "not_applicable",
}
GOLD_VALUES = ("met", "unmet", "unknown", "not_applicable")
RAW_LABELS = {
    "inclusion": ("included", "not included", "not enough information", "not applicable"),
    "exclusion": ("excluded", "not excluded", "not enough information", "not applicable"),
}


def normalize_label(raw: str, criterion_type: str) -> str:
    """Convertit un label brut en {met, unmet, unknown, not_applicable} ; lève si inattendu."""
    if raw not in RAW_LABELS[criterion_type]:
        raise ValueError(f"label {raw!r} inattendu pour {criterion_type!r}")
    return LABEL_MAP[raw]


def download(path: Path = RAW_PATH, force: bool = False) -> Path:
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(PARQUET_URL, timeout=60)
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gold"] = [normalize_label(l, t) for l, t in zip(df.expert_eligibility, df.criterion_type)]
    df["gpt4_label"] = [normalize_label(l, t) for l, t in zip(df.gpt4_eligibility, df.criterion_type)]
    return df


def load(path: Path | None = None) -> pd.DataFrame:
    path = download() if path is None else path
    return normalize(pd.read_parquet(path))


def split_patients(
    df: pd.DataFrame, seed: int = SEED, dev_fraction: float = DEV_FRACTION, tries: int = 2000
) -> dict[str, list[str]]:
    """Découpe par patient. Parmi `tries` permutations seedées, garde celle dont la part de paires
    en dev est la plus proche de dev_fraction et dont la part d'`unknown` est la plus proche
    entre les deux ensembles. Déterministe pour une graine donnée."""
    g = df.groupby("patient_id").agg(n=("gold", "size"), u=("gold", lambda s: (s == "unknown").sum()))
    pids = np.array(sorted(g.index))
    n, u = g.loc[pids, "n"].to_numpy(), g.loc[pids, "u"].to_numpy()
    total_n, total_u = n.sum(), u.sum()
    rng = np.random.RandomState(seed)
    best, best_score = None, float("inf")
    for _ in range(tries):
        perm = rng.permutation(len(pids))
        cum = np.cumsum(n[perm])
        k = int(np.argmin(np.abs(cum - dev_fraction * total_n))) + 1
        k = min(max(k, 1), len(pids) - 1)
        dn, du = n[perm[:k]].sum(), u[perm[:k]].sum()
        score = abs(dn / total_n - dev_fraction) + abs(du / dn - (total_u - du) / (total_n - dn))
        if score < best_score:
            best, best_score = perm[:k], score
    dev_mask = np.zeros(len(pids), bool)
    dev_mask[best] = True
    return {"dev": sorted(pids[dev_mask].tolist()), "heldout": sorted(pids[~dev_mask].tolist())}


def build_splits(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    s = split_patients(df, seed)
    return {name: df[df.patient_id.isin(p)].sort_values("annotation_id") for name, p in s.items()}


def write_outputs(df: pd.DataFrame, seed: int = SEED, out: Path = DATA_DIR) -> None:
    out.mkdir(parents=True, exist_ok=True)
    s = split_patients(df, seed)
    meta = {
        "seed": seed,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "ncbi/TrialGPT-Criterion-Annotations",
        "license": "public domain (NCBI/NLM, US Government Work)",
        "patients": s,
    }
    (out / "splits.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    for name, pids in s.items():
        sub = df[df.patient_id.isin(pids)].sort_values("annotation_id")
        sub.to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)


def load_split(name: str, out: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_json(out / f"{name}.jsonl", lines=True, dtype=False)


if __name__ == "__main__":
    d = load()
    write_outputs(d)
    print(f"{len(d)} paires écrites dans {DATA_DIR}")
