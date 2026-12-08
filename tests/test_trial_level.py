"""Tests sans réseau : test externe TREC 2021 (préparation, agrégation, métriques, garde-fou)."""
import pandas as pd
import pytest

from trialmatch import run
from trialmatch import trec2021 as T
from trialmatch import trial_level as TL


# --- agrégation -------------------------------------------------------------------
@pytest.mark.parametrize("types,labels,expected", [
    (["inclusion", "exclusion"], ["met", "unmet"], "eligible"),
    (["inclusion", "exclusion"], ["met", "met"], "excluded"),
    (["inclusion", "exclusion"], ["unmet", "unmet"], "excluded"),
    (["inclusion", "exclusion"], ["unknown", "unmet"], "undetermined"),
    (["inclusion", "exclusion"], ["met", "unknown"], "undetermined"),
    # excluded l'emporte sur unknown
    (["inclusion", "exclusion", "exclusion"], ["unknown", "unknown", "met"], "excluded"),
    # not_applicable neutre, même seul
    (["inclusion", "exclusion"], ["not_applicable", "not_applicable"], "eligible"),
    (["inclusion", "exclusion"], ["met", "not_applicable"], "eligible"),
    # exclusion unmet / inclusion met ne disent rien de plus
    (["exclusion"], ["unmet"], "eligible"),
    # appel en échec = unknown
    (["inclusion", "exclusion"], ["met", None], "undetermined"),
    (["inclusion"], [float("nan")], "undetermined"),
])
def test_aggregate(types, labels, expected):
    assert TL.aggregate(types, labels) == expected


def test_aggregate_rejects_bad_input():
    with pytest.raises(ValueError):
        TL.aggregate(["inclusion"], ["met", "met"])
    with pytest.raises(ValueError):
        TL.aggregate(["other"], ["met"])


# --- tables de paires et métriques -------------------------------------------------
def crit_df():
    """2 patients x (1 essai eligible + 1 essai excluded), 2 critères par essai."""
    rows, aid = [], 0
    for pid in ("p1", "p2"):
        for tid, lab in ((f"{pid}-E", "eligible"), (f"{pid}-X", "excluded")):
            for t in ("inclusion", "exclusion"):
                rows.append({"annotation_id": aid, "patient_id": pid, "trial_id": tid,
                             "trial_label": lab, "criterion_type": t})
                aid += 1
    return pd.DataFrame(rows)


def labels(seq):
    return pd.Series(seq, index=range(len(seq)))


# ordre des critères : p1-E (inc, exc), p1-X, p2-E, p2-X
V1 = ["unknown", "unmet", "met", "unknown", "met", "met", "met", "unknown"]
# p1-E undetermined, p1-X undetermined, p2-E excluded, p2-X undetermined
V3 = ["met", "unmet", "met", "met", "met", "unmet", "unmet", "unmet"]
# p1-E eligible, p1-X excluded, p2-E eligible, p2-X excluded


def test_pair_table_and_metrics():
    p1 = TL.pair_table(crit_df(), labels(V1))
    assert p1.set_index("trial_id").verdict.to_dict() == {
        "p1-E": "undetermined", "p1-X": "undetermined", "p2-E": "excluded", "p2-X": "undetermined"}
    assert p1.n_unknown.tolist() == [1, 1, 0, 1]
    m = TL.metrics(p1)
    assert m["n_pairs"] == 4 and m["n_patients"] == 2
    assert m["eligible"]["undetermined"]["value"] == 0.5
    assert m["eligible"]["excluded"]["value"] == 0.5     # patient écarté à tort
    assert m["excluded"]["excluded"]["value"] == 0.0     # rappel
    assert m["strict"]["value"] == 0.0
    assert m["screen_in"]["value"] == 0.25               # p1-E undetermined -> eligible : juste
    assert m["mean_unknown"]["value"] == 0.75
    assert m["undetermined"]["value"] == 0.75
    lo, hi = m["strict"]["ci"]
    assert 0 <= lo <= hi <= 1


def test_pair_table_failed_calls_and_missing():
    seq = list(V3)
    seq[0] = None  # appel en échec sur l'inclusion de p1-E
    p = TL.pair_table(crit_df(), labels(seq))
    r = p.set_index("trial_id").loc["p1-E"]
    assert r.verdict == "undetermined" and r.n_failed == 1 and r.n_unknown == 1
    with pytest.raises(ValueError, match="incomplète"):
        TL.pair_table(crit_df(), labels(V3[:-1]))


def test_compare_and_report():
    a, b = TL.pair_table(crit_df(), labels(V1)), TL.pair_table(crit_df(), labels(V3))
    c = TL.compare(a, b)
    assert c["strict"]["a"] == 0.0 and c["strict"]["b"] == 1.0
    assert (c["strict"]["a_only"], c["strict"]["b_only"]) == (0, 4)
    assert c["strict"]["p"] == pytest.approx(2 / 16)
    assert c["undetermined"]["a"] == 0.75 and c["undetermined"]["b"] == 0.0
    assert c["false_exclusion"]["n"] == 2
    assert c["false_exclusion"]["a"] == 0.5 and c["false_exclusion"]["b"] == 0.0
    assert c["mean_unknown"]["diff"] == pytest.approx(-0.75)
    text = TL.report({"V1": a, "V3": b})
    assert "| (c) strict agreement (H1) | 0.0 | 100.0 |" in text
    assert "excluded among gold eligible (H3)" in text
    with pytest.raises(ValueError):
        TL.compare(a, b.iloc[:3])


# --- préparation des données -----------------------------------------------------
def test_split_blocks_like_trialgpt():
    s = "inclusion criteria: \n\n Age 18 or older \n\n ok \n\n Signed consent \n\n "
    assert T.split_blocks(s) == ["Age 18 or older", "Signed consent"]


def test_split_criteria_groups_nested():
    s = ("Adult \n\n One of the following: \n\n Fever \n\n Cough \n\n "
         + "A long independent criterion " * 10 + "\n\n Header two: \n\n Child")
    out = T.split_criteria(s)
    assert out[0] == "Adult"
    assert out[1] == "One of the following: Fever Cough"
    assert out[2].startswith("A long independent criterion")  # > MAX_CHILD : ferme le groupe
    assert out[3] == "Header two: Child"
    assert len(out) == 4


def test_number_note():
    assert T.number_note("A 45-year-old man. He has   fever!  Dose 2.5 mg daily.") == \
        "0. A 45-year-old man.\n1. He has fever!\n2. Dose 2.5 mg daily."


def test_sample_pairs_deterministic_and_skips():
    meta = lambda inc: {"metadata": {"inclusion_criteria": inc, "exclusion_criteria": ""}, "title": "t"}
    corpus = {f"NCT{i}": meta("Adult patients") for i in range(6)}
    corpus["NCT9"] = meta("")  # aucun critère
    qrels = {"trec-20212": {"eligible": ["NCT0", "NCT1", "NCT9"], "excluded": ["NCT2", "NCT3", "NCT7"]},
             "trec-20211": {"eligible": ["NCT4"], "excluded": []}}
    pairs, skipped = T.sample_pairs(qrels, corpus, seed=1)
    assert pairs == T.sample_pairs(qrels, corpus, seed=1)[0]
    assert [p["patient_id"] for p in pairs] == ["trec-20211", "trec-20212", "trec-20212"]
    assert [p["trial_label"] for p in pairs] == ["eligible", "eligible", "excluded"]
    assert pairs[1]["trial_id"] in {"NCT0", "NCT1"} and pairs[2]["trial_id"] in {"NCT2", "NCT3"}
    assert {(s["trial_id"], s["reason"]) for s in skipped} == {("NCT9", "aucun critère"), ("NCT7", "absent du corpus")}
    rows = T.build_rows(pairs, {"trec-20211": "One. Two.", "trec-20212": "Three."}, corpus)
    assert [r["annotation_id"] for r in rows] == [T.ID_OFFSET + i for i in range(3)]
    assert rows[0]["note"] == "0. One.\n1. Two." and rows[0]["gold"] is None
    assert rows[0]["criterion_type"] == "inclusion" and rows[0]["trial_label"] == "eligible"


# --- garde-fou ----------------------------------------------------------------------
def test_trec2021_guard(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("le split ne doit pas être lu")
    monkeypatch.setattr(run, "load_split", boom)
    monkeypatch.setattr(run, "OpenRouterClient", boom)
    with pytest.raises(SystemExit) as e:
        run.main(["--split", "trec2021", "--limit", "1"])
    assert "i-froze-the-policy" in str(e.value) and "trec2021" in str(e.value)
    run.check_split("trec2021", froze_policy=True)
