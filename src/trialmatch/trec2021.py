"""Préparation du test externe TREC Clinical Trials 2021 :
`uv run python -m trialmatch.trec2021` -> data/trec2021_sample.json, data/trec2021.jsonl.

Sources (téléchargées dans data/raw/trec2021/, non versionné) :
- topics2021.xml et qrels2021.txt : https://trec.nist.gov/data/trials2021.html
  (qrels : 0 not relevant, 1 excluded, 2 eligible ; jugements patient-essai, OHSU, 2021).
- Textes des essais : corpus TREC 2021 préparé par TrialGPT (ncbi-nlp/TrialGPT, README :
  https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2021_corpus.jsonl), métadonnées
  `inclusion_criteria` / `exclusion_criteria` déjà séparées, issues du snapshot TREC 2021.

Échantillon : pour chaque patient, 1 essai qrel=2 et 1 essai qrel=1 tirés au hasard (graine fixe)
parmi ceux présents dans le corpus avec au moins un critère. Pas de label au niveau critère
(gold = null) ; le label d'essai est dans `trial_label`.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import requests

from .data import DATA_DIR

RAW_DIR = DATA_DIR / "raw" / "trec2021"
URLS = {
    "topics2021.xml": "https://trec.nist.gov/data/trials/topics2021.xml",
    "qrels2021.txt": "https://trec.nist.gov/data/trials/qrels2021.txt",
    "corpus.jsonl": "https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2021_corpus.jsonl",
}
SEED = 2021
MAX_CHILD = 150  # longueur max (caractères) d'un sous-critère absorbé par un en-tête « ... : »
ID_OFFSET = 100_000  # annotation_id disjoints de ceux de dev/heldout
QREL_LABEL = {"2": "eligible", "1": "excluded"}
SAMPLE_PATH = DATA_DIR / "trec2021_sample.json"
JSONL_PATH = DATA_DIR / "trec2021.jsonl"


def download(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, url in URLS.items():
        p = raw_dir / name
        if not p.exists():
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with p.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        out[name] = p
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- parsing -----------------------------------------------------------------
def read_topics(path: Path) -> dict[str, str]:
    """{patient_id: texte} ; patient_id = 'trec-2021<n>' comme dans TrialGPT."""
    root = ET.parse(path).getroot()
    return {f"trec-2021{t.get('number')}": " ".join(t.text.split()) for t in root.iter("topic")}


def read_qrels(path: Path) -> dict[str, dict[str, list[str]]]:
    """{patient_id: {'eligible': [nct...], 'excluded': [...]}} (listes triées)."""
    q: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"eligible": [], "excluded": []})
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        topic, _, nct, rel = line.split()
        if rel in QREL_LABEL:
            q[f"trec-2021{topic}"][QREL_LABEL[rel]].append(nct)
    return {p: {k: sorted(v) for k, v in d.items()} for p, d in q.items()}


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def number_note(text: str) -> str:
    """Note numérotée « 0. … », une phrase par ligne (découpe simple sur . ! ? + majuscule)."""
    sents = [s.strip() for s in _SENT.split(" ".join(text.split())) if s.strip()]
    return "\n".join(f"{i}. {s}" for i, s in enumerate(sents))


def split_blocks(section: str) -> list[str]:
    """Découpe de TrialGPT (trialgpt_matching, parse_criteria) : un bloc par paragraphe
    séparé par une ligne vide ; blocs d'en-tête (« inclusion/exclusion criteria ») et blocs
    de moins de 5 caractères ignorés."""
    out = []
    for b in section.split("\n\n"):
        b = " ".join(b.split())
        if "inclusion criteria" in b.lower() or "exclusion criteria" in b.lower():
            continue
        if len(b) < 5:
            continue
        out.append(b)
    return out


def split_criteria(section: str, max_child: int = MAX_CHILD) -> list[str]:
    """Blocs de TrialGPT, puis regroupement des critères imbriqués : un bloc qui se termine
    par « : » (« one of the following: ») absorbe les blocs suivants de la même section tant
    qu'ils font au plus `max_child` caractères ; le premier bloc plus long, le prochain bloc se
    terminant par « : » ou la fin de la section ferment le groupe. Les sous-puces sont aplaties
    dans le corpus (aucune indentation) : la fin d'une liste imbriquée n'est pas détectable et
    la règle peut regrouper trop ou trop peu."""
    out: list[str] = []
    group: list[str] | None = None
    for b in split_blocks(section):
        if b.endswith(":"):
            if group:
                out.append(" ".join(group))
            group = [b]
        elif group is not None and len(b) <= max_child:
            group.append(b)
        else:
            if group:
                out.append(" ".join(group))
                group = None
            out.append(b)
    if group:
        out.append(" ".join(group))
    return out


def trial_criteria(meta: dict) -> list[tuple[str, str]]:
    return ([("inclusion", c) for c in split_criteria(meta.get("inclusion_criteria") or "")]
            + [("exclusion", c) for c in split_criteria(meta.get("exclusion_criteria") or "")])


def read_corpus(path: Path, keep: set[str] | None = None) -> dict[str, dict]:
    out = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if keep is None or r["_id"] in keep:
                out[r["_id"]] = r
    return out


# --- échantillon ----------------------------------------------------------------
def sample_pairs(qrels: dict, corpus: dict, seed: int = SEED,
                 patients: list[str] | None = None) -> tuple[list[dict], list[dict]]:
    """1 essai eligible + 1 excluded par patient, parmi les essais du corpus ayant au moins un
    critère. Renvoie (paires, essais écartés). Patients triés par numéro de topic."""
    rng = random.Random(seed)
    pids = patients or sorted(qrels, key=lambda p: int(p.removeprefix("trec-2021")))
    pairs, skipped = [], []
    for pid in pids:
        for label in ("eligible", "excluded"):
            cands = []
            for nct in qrels[pid][label]:
                if nct not in corpus:
                    skipped.append({"patient_id": pid, "trial_id": nct, "reason": "absent du corpus"})
                elif not trial_criteria(corpus[nct]["metadata"]):
                    skipped.append({"patient_id": pid, "trial_id": nct, "reason": "aucun critère"})
                else:
                    cands.append(nct)
            if cands:
                pairs.append({"patient_id": pid, "trial_id": rng.choice(cands), "trial_label": label})
    return pairs, skipped


def build_rows(pairs: list[dict], topics: dict, corpus: dict) -> list[dict]:
    rows, aid = [], ID_OFFSET
    for p in pairs:
        meta = corpus[p["trial_id"]]["metadata"]
        note = number_note(topics[p["patient_id"]])
        for ctype, text in trial_criteria(meta):
            rows.append({
                "annotation_id": aid, "patient_id": p["patient_id"], "note": note,
                "trial_id": p["trial_id"], "trial_title": meta.get("brief_title") or corpus[p["trial_id"]]["title"],
                "criterion_type": ctype, "criterion_text": text, "gold": None,
                "trial_label": p["trial_label"],
            })
            aid += 1
    return rows


def main() -> None:
    files = download()
    topics = read_topics(files["topics2021.xml"])
    qrels = read_qrels(files["qrels2021.txt"])
    wanted = {n for d in qrels.values() for v in d.values() for n in v}
    corpus = read_corpus(files["corpus.jsonl"], wanted)
    pairs, skipped = sample_pairs(qrels, corpus)
    rows = build_rows(pairs, topics, corpus)
    sample = {
        "seed": SEED,
        "rule": "per patient: 1 trial with qrel=2 (eligible) and 1 with qrel=1 (excluded), "
                "random.Random(seed).choice over the sorted NCT ids present in the corpus with >=1 criterion",
        "criterion_split": "TrialGPT parse_criteria blocks (split on blank lines; blocks containing "
                           "'inclusion/exclusion criteria' or shorter than 5 chars dropped); a block ending "
                           f"with ':' absorbs the following blocks of <= {MAX_CHILD} chars of the same section",
        "sources": {n: {"url": URLS[n], "sha256": sha256(p)} for n, p in files.items()},
        "n_patients": len({p["patient_id"] for p in pairs}),
        "n_pairs": len(pairs),
        "n_criteria": len(rows),
        "pairs": pairs,
        "skipped_trials": skipped,
    }
    SAMPLE_PATH.write_text(json.dumps(sample, indent=2, ensure_ascii=False) + "\n")
    with JSONL_PATH.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{sample['n_patients']} patients, {len(pairs)} paires, {len(rows)} critères ; "
          f"{len(skipped)} essais candidats écartés -> {SAMPLE_PATH.name}, {JSONL_PATH.name}")


if __name__ == "__main__":
    main()
