"""Sourçage (evidence.py) : métriques sur fixture synthétique et alignement des indices, sans réseau."""
import json
import math

import pandas as pd
import pytest

from trialmatch import evidence as ev
from trialmatch.data import DATA_DIR, load_split

NOTE = ("0. A 60-year-old man has severe chest pain.\n"
        "1. He has diabetes treated with insulin.\n"
        "2. The patient will provide informed consent.")


def gold_df() -> pd.DataFrame:
    rows = [
        # aid, patient, type, gold, gpt4_label, expert, gpt4
        (1, "p1", "inclusion", "met", "met", "[0]", "[0]"),
        (2, "p1", "exclusion", "met", "met", "[1]", "[1]"),
        (3, "p2", "inclusion", "unknown", "unknown", "[]", "[]"),
        (4, "p2", "inclusion", "met", "met", "[0, 1]", "[0]"),
        (5, "p3", "exclusion", "unmet", "unmet", "[]", "[]"),
    ]
    crit = {1: "chest pain", 2: "diabetes on insulin", 3: "pregnancy test", 4: "chest pain and diabetes",
            5: "renal failure"}
    return pd.DataFrame([{"annotation_id": a, "patient_id": p, "criterion_type": t, "gold": g, "gpt4_label": g4,
                          "expert_sentences": e, "gpt4_sentences": s, "criterion_text": crit[a],
                          "trial_title": "t", "note": NOTE}
                         for a, p, t, g, g4, e, s in rows]).set_index("annotation_id")


# cited, label par paire
SYSTEM = {1: ([0], "met"), 2: ([0, 1], "unmet"), 3: ([2], "unknown"), 4: ([], "met"), 5: ([], "unmet")}


def records(system=SYSTEM):
    g = gold_df()
    cited = pd.Series({a: c for a, (c, _) in system.items()})
    labels = pd.Series({a: l for a, (_, l) in system.items()})
    return ev.build_records(g, cited, labels)


# --- note et indices ----------------------------------------------------------
def test_parse_note_zero_based():
    s = ev.parse_note(NOTE)
    assert len(s) == 3 and s[0].startswith("A 60-year-old") and s[2].startswith("The patient will")


def test_parse_note_rejects_one_based():
    with pytest.raises(ValueError):
        ev.parse_note("1. first\n2. second")


def test_parse_indices():
    assert ev.parse_indices("[2, 0, 2]") == [0, 2]
    assert ev.parse_indices("[]") == [] and ev.parse_indices(None) == [] and ev.parse_indices(float("nan")) == []
    assert ev.parse_indices([3, 1]) == [1, 3]


def test_alignment_check_fixture():
    al = ev.alignment_check(gold_df().reset_index())
    assert al["out_of_range"] == 0 and al["index_n"] == 0 and al["index_0"] == 2
    assert al["overlap"][0] > max(al["overlap"][-1], al["overlap"][1])


def test_alignment_detects_shift():
    # mêmes phrases désignées en base 1 : le chevauchement maximal passe au décalage -1
    g = gold_df().reset_index()
    g["expert_sentences"] = g.expert_sentences.map(lambda x: json.dumps([i + 1 for i in json.loads(x)]))
    al = ev.alignment_check(g)
    assert al["overlap"][-1] > al["overlap"][0]


@pytest.mark.skipif(not (DATA_DIR / "dev.jsonl").exists(), reason="données locales absentes")
def test_alignment_real_data():
    """Sur les vraies données : indices dans [0, n-1], indice 0 utilisé, maximum lexical sans décalage."""
    d = pd.concat([load_split("dev"), load_split("heldout")])
    al = ev.alignment_check(d)
    assert al["out_of_range"] == 0 and al["index_n"] == 0 and al["index_0"] > 0
    assert al["overlap"][0] > 2 * max(al["overlap"][-1], al["overlap"][1])
    assert al["consent_hit"] >= 0.9 * al["consent_total"]


# --- métriques ----------------------------------------------------------------
def test_pair_stats():
    s = ev.pair_stats([0, 1, 5], [1, 2], n_sent=3)
    assert s["tp"] == 1 and s["prec"] == pytest.approx(1 / 3) and s["rec"] == 0.5
    assert s["f1"] == pytest.approx(2 / 5) and s["hit"] == 1 and s["bad_idx"] == 1
    e = ev.pair_stats([], [1], n_sent=3)
    assert math.isnan(e["prec"]) and e["f1"] == 0 and e["hit"] == 0 and e["has_c"] == 0
    assert math.isnan(ev.pair_stats([1], [])["f1"])


def test_summarize_fixture():
    s = ev.summarize(records())
    # paires à expert non vide : 1 (c={0},e={0}), 2 (c={0,1},e={1}), 4 (c={},e={0,1})
    assert s["n_ne"] == 3 and s["n_empty"] == 2
    assert s["micro_p"] == pytest.approx(2 / 3)  # tp=2, cités=3
    assert s["micro_r"] == pytest.approx(2 / 4)  # experts=4
    assert s["micro_f1"] == pytest.approx(4 / 7)
    assert s["macro_p"] == pytest.approx((1 + 0.5) / 2)  # paire 4 exclue (rien cité)
    assert s["macro_r"] == pytest.approx((1 + 1 + 0) / 3)
    assert s["macro_f1"] == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert s["empty_cite"] == pytest.approx(1 / 3) and s["hit"] == pytest.approx(2 / 3)
    assert s["cite_when_empty"] == pytest.approx(1 / 2)  # paire 3 cite, paire 5 non
    # justes à expert non vide : 1 et 4 ; faux : 2
    assert s["hit_if_correct"] == pytest.approx(1 / 2) and s["hit_if_wrong"] == 1.0
    assert s["right_unsourced"] == 1 and s["right_unsourced_rate"] == pytest.approx(1 / 3)


def test_paired_bootstrap():
    r = records()
    p, lo, hi = ev.paired_bootstrap(r, r, "micro_f1", n_boot=200)
    assert p == 0 and lo == 0 and hi == 0
    better = records({**SYSTEM, 4: ([0, 1], "met")})  # paire 4 parfaitement sourcée
    p, lo, hi = ev.paired_bootstrap(better, r, "hit", n_boot=500)
    assert p == pytest.approx(1 / 3) and lo >= 0 and hi > 0
    assert ev.paired_bootstrap(better, r, "hit", n_boot=500) == (p, lo, hi)  # graine fixe


def test_system_records_from_files(tmp_path):
    g = gold_df()
    for k in (1, 2):
        with (tmp_path / f"vx-split-rep{k}.jsonl").open("w") as f:
            for aid, (c, lab) in SYSTEM.items():
                f.write(json.dumps({"annotation_id": aid, "label": lab if k == 1 else "met",
                                    "evidence": c, "error": None}) + "\n")
            # ligne en erreur pour une paire : la ligne réussie prime
            f.write(json.dumps({"annotation_id": 1, "label": None, "evidence": None, "error": "x"}) + "\n")
    reps = ev.load_variant("vx", "split", tmp_path, reps=(1, 2))
    recs = ev.system_records(g, reps)
    assert len(recs["rep1"]) == 5 and len(recs["all"]) == 10
    assert ev.summarize(recs["rep1"])["micro_f1"] == pytest.approx(4 / 7)
    assert recs["all"].groupby("rep").correct.sum().to_dict() == {1: 4, 2: 3}


def test_pick_examples_distinct():
    g = gold_df()
    reps = pd.DataFrame({"evidence": {a: c for a, (c, _) in SYSTEM.items()}})
    picks = ev.pick_examples(g, records(), reps)
    got = [v for v in picks.values() if v is not None]
    assert len(got) == len(set(got))
    assert picks["Juste mais mal sourcé"] is None  # paire 4 juste mais ne cite rien
    assert picks["Faux mais bien sourcé"] == 2
    assert picks["Unknown qui cite quand même"] == 3
