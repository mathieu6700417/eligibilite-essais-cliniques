"""Rapport sur fixture synthétique (sans réseau, sans les vrais résultats)."""
import json

import pandas as pd
import pytest

from trialmatch import report

MODEL = "a/m"
TAG = "deadbeef"


def gold_df(prefix: str) -> pd.DataFrame:
    rows = [
        # aid, patient, type, gold, gpt4
        (1, "p1", "exclusion", "unmet", "unmet"),
        (2, "p1", "inclusion", "met", "met"),
        (3, "p2", "exclusion", "unmet", "unknown"),
        (4, "p2", "inclusion", "unknown", "unknown"),
    ]
    return pd.DataFrame([{"annotation_id": a, "patient_id": prefix + p, "criterion_type": t, "gold": g,
                          "gpt4_label": g4, "criterion_text": "c", "trial_title": "t", "note": "0. n"}
                         for a, p, t, g, g4 in rows])


def write_rep(path, labels: dict, routes: dict | None = None):
    with path.open("w") as f:
        for aid, lab in labels.items():
            f.write(json.dumps({"annotation_id": aid, "patient_id": "x", "label": lab,
                                "route": (routes or {}).get(aid), "rationale": "r", "evidence": [],
                                "model": MODEL, "latency_s": 2.0, "prompt_tokens": 1, "completion_tokens": 1,
                                "reasoning_tokens": 0, "cost": 0.01, "error": None}) + "\n")


@pytest.fixture
def results(tmp_path):
    for split in ("dev", "heldout"):
        v1 = {1: "unknown", 2: "met", 3: "unknown", 4: "unknown"}  # 2 justes sur 4
        for k in (1, 2, 3):
            write_rep(tmp_path / f"v1-a-m-{split}-rep{k}.jsonl", v1)
        v3 = {1: "unmet", 2: "met", 3: "unmet", 4: "unknown"}
        write_rep(tmp_path / f"v3-p{TAG}-a-m-{split}-rep1.jsonl", v3, {4: "ask_site"})
        write_rep(tmp_path / f"v3-p{TAG}-a-m-{split}-rep2.jsonl", v3, {4: "ask_site"})
        write_rep(tmp_path / f"v3-p{TAG}-a-m-{split}-rep3.jsonl", {**v3, 2: "unknown"}, {2: "human_review"})
    return tmp_path


def test_collect_metrics(results):
    data = report.collect(results, {"dev": gold_df("d"), "heldout": gold_df("h")}, MODEL, TAG)
    sy = data["heldout"]["systems"]
    assert sy["V1"]["m"]["acc"] == pytest.approx(0.5)
    assert sy["V3"]["m"]["acc"] == pytest.approx(1.0)  # vote majoritaire : rep3 isolée
    assert sy["GPT-4"]["m"]["acc"] == pytest.approx(0.75)
    assert sy["V3"]["llm"]["changed"] == pytest.approx(0.25)
    assert sy["V3"]["llm"]["cost"] == pytest.approx(0.12)
    assert sy["V3"]["m"]["routes"] == {"ask_site": 1, "human_review": 0, "absente": 0}
    m = data["heldout"]["mcnemar"][("V1", "V3")]
    assert (m["a_only"], m["b_only"], m["n"]) == (0, 2, 4)


def test_render_report(results):
    text = report.build_report(results, {"dev": gold_df("d"), "heldout": gold_df("h")}, MODEL, TAG)
    assert "| Metric | dev V1 | dev V3 | dev GPT-4 | heldout V1 | heldout V3 | heldout GPT-4 |" in text
    assert "| Accuracy, % | 50.0 | 100.0 | 75.0 | 50.0 | 100.0 | 75.0 |" in text
    assert "heldout | V3 vs GPT-4" in text and "## Findings" in text
    assert "V3 dev → heldout: 100.0% → 100.0%" in text


def test_missing_run_is_reported_absent(tmp_path):
    text = report.build_report(tmp_path, {"heldout": gold_df("h")}, MODEL, TAG)
    assert "absent" in text and "heldout GPT-4" in text
