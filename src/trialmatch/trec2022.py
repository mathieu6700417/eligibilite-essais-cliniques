"""Préparation du test TREC Clinical Trials 2022 (scores d'essai, AUROC) :
`uv run python -m trialmatch.trec2022` -> data/trec2022_sample.json, data/trec2022.jsonl.

Sources (téléchargées dans data/raw/trec2022/, non versionné) :
- topics2022.xml et qrels2022.txt : https://trec.nist.gov/data/trials2022.html
  (qrels : 0 not relevant, 1 excluded, 2 eligible).
- Textes des essais : corpus TREC 2022 préparé par TrialGPT
  (https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2022_corpus.jsonl, même FTP que 2021).

Découpage des critères : celui de TREC 2021 (`trec2021.split_criteria`), inchangé.

Échantillon : pour chaque patient, 2 essais qrel=2 et 2 essais qrel=1 tirés au hasard (graine
fixe, `random.Random(2022).sample` sur les NCT triés) parmi ceux présents dans le corpus avec au
moins un critère ; s'il y en a moins, tous ceux qui existent (noté dans `shortfalls`). Pas de
label au niveau critère (gold = null) ; le label d'essai est dans `trial_label`.
"""
from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import requests

from .data import DATA_DIR
from .trec2021 import MAX_CHILD, number_note, read_corpus, sha256, trial_criteria

RAW_DIR = DATA_DIR / "raw" / "trec2022"
URLS = {
    "topics2022.xml": "https://trec.nist.gov/data/trials/topics2022.xml",
    "qrels2022.txt": "https://trec.nist.gov/data/trials/qrels2022.txt",
    "corpus.jsonl": "https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2022_corpus.jsonl",
}
PREFIX = "trec-2022"  # identifiants patient comme dans TrialGPT
SEED = 2022
PER_CLASS = 2
ID_OFFSET = 200_000  # annotation_id disjoints de dev/heldout (< 100 000) et de trec2021 (100 000+)
QREL_LABEL = {"2": "eligible", "1": "excluded"}
SAMPLE_PATH = DATA_DIR / "trec2022_sample.json"
JSONL_PATH = DATA_DIR / "trec2022.jsonl"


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


def read_topics(path: Path) -> dict[str, str]:
    root = ET.parse(path).getroot()
    return {f"{PREFIX}{t.get('number')}": " ".join(t.text.split()) for t in root.iter("topic")}


def read_qrels(path: Path) -> dict[str, dict[str, list[str]]]:
    """{patient_id: {'eligible': [...], 'excluded': [...]}} (listes triées ; qrel 0 ignoré)."""
    q: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"eligible": [], "excluded": []})
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        topic, _, nct, rel = line.split()
        if rel in QREL_LABEL:
            q[f"{PREFIX}{topic}"][QREL_LABEL[rel]].append(nct)
    return {p: {k: sorted(set(v)) for k, v in d.items()} for p, d in q.items()}


def _pnum(pid: str) -> int:
    return int(pid.removeprefix(PREFIX))


def sample_pairs(qrels: dict, corpus: dict, seed: int = SEED, per_class: int = PER_CLASS,
                 patients: list[str] | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """`per_class` essais eligible + `per_class` excluded par patient, parmi les essais du corpus
    ayant au moins un critère. Renvoie (paires, essais écartés, manques). Patients triés par
    numéro de topic ; un seul générateur pour tout l'échantillon."""
    rng = random.Random(seed)
    pids = patients or sorted(qrels, key=_pnum)
    pairs, skipped, short = [], [], []
    for pid in pids:
        for label in ("eligible", "excluded"):
            cands = []
            for nct in qrels.get(pid, {}).get(label, []):
                if nct not in corpus:
                    skipped.append({"patient_id": pid, "trial_id": nct, "reason": "absent du corpus"})
                elif not trial_criteria(corpus[nct]["metadata"]):
                    skipped.append({"patient_id": pid, "trial_id": nct, "reason": "aucun critère"})
                else:
                    cands.append(nct)
            chosen = rng.sample(cands, per_class) if len(cands) > per_class else list(cands)
            if len(chosen) < per_class:
                short.append({"patient_id": pid, "trial_label": label, "available": len(cands)})
            pairs += [{"patient_id": pid, "trial_id": n, "trial_label": label} for n in sorted(chosen)]
    return pairs, skipped, short


def build_rows(pairs: list[dict], topics: dict, corpus: dict, id_offset: int = ID_OFFSET) -> list[dict]:
    rows, aid = [], id_offset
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
    topics = read_topics(files["topics2022.xml"])
    qrels = read_qrels(files["qrels2022.txt"])
    wanted = {n for d in qrels.values() for v in d.values() for n in v}
    corpus = read_corpus(files["corpus.jsonl"], wanted)
    pairs, skipped, short = sample_pairs(qrels, corpus, patients=sorted(topics, key=_pnum))
    rows = build_rows(pairs, topics, corpus)
    sample = {
        "seed": SEED,
        "rule": f"per patient: {PER_CLASS} trials with qrel=2 (eligible) and {PER_CLASS} with qrel=1 (excluded), "
                "random.Random(seed).sample over the sorted NCT ids present in the corpus with >=1 criterion "
                "(all of them if fewer); one generator, patients in topic order, eligible then excluded",
        "criterion_split": "identical to trec2021 (trialmatch.trec2021.split_criteria): TrialGPT parse_criteria "
                           "blocks; a block ending with ':' absorbs the following blocks of "
                           f"<= {MAX_CHILD} chars of the same section",
        "sources": {n: {"url": URLS[n], "sha256": sha256(p)} for n, p in files.items()},
        "n_topics": len(topics),
        "n_patients": len({p["patient_id"] for p in pairs}),
        "n_pairs": len(pairs),
        "n_pairs_by_label": {l: sum(p["trial_label"] == l for p in pairs) for l in ("eligible", "excluded")},
        "n_criteria": len(rows),
        "n_criteria_by_type": {t: sum(r["criterion_type"] == t for r in rows) for t in ("inclusion", "exclusion")},
        "shortfalls": short,
        "pairs": pairs,
        "skipped_trials": skipped,
    }
    SAMPLE_PATH.write_text(json.dumps(sample, indent=2, ensure_ascii=False) + "\n")
    with JSONL_PATH.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{sample['n_patients']} patients, {len(pairs)} paires {sample['n_pairs_by_label']}, "
          f"{len(rows)} critères {sample['n_criteria_by_type']} ; {len(short)} manques ; "
          f"{len(skipped)} essais candidats écartés -> {SAMPLE_PATH.name}, {JSONL_PATH.name}")


if __name__ == "__main__":
    main()
