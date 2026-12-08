import pandas as pd
import pytest

from trialmatch.data import LABEL_MAP, normalize, normalize_label, split_patients
from trialmatch.stats import count_sentences, is_eliminating_error


def make_df():
    rows = []
    i = 0
    for p in range(12):
        for k in range(5 + p % 3):
            t = "inclusion" if k % 2 == 0 else "exclusion"
            inc = ["included", "not included", "not enough information", "not applicable"]
            exc = ["excluded", "not excluded", "not enough information", "not applicable"]
            labs = inc if t == "inclusion" else exc
            rows.append(dict(annotation_id=i, patient_id=f"p{p}", note="0. a b\n1. c", trial_id=f"t{k}",
                             criterion_type=t, expert_eligibility=labs[(p + k) % 4],
                             gpt4_eligibility=labs[(p * 3 + k) % 4]))
            i += 1
    return pd.DataFrame(rows)


def test_label_mapping():
    assert normalize_label("included", "inclusion") == "met"
    assert normalize_label("not included", "inclusion") == "unmet"
    assert normalize_label("excluded", "exclusion") == "met"
    assert normalize_label("not excluded", "exclusion") == "unmet"
    assert normalize_label("not enough information", "exclusion") == "unknown"
    assert normalize_label("not applicable", "inclusion") == "not_applicable"
    with pytest.raises(ValueError):
        normalize_label("excluded", "inclusion")
    assert set(LABEL_MAP.values()) == {"met", "unmet", "unknown", "not_applicable"}


def test_normalize_columns():
    d = normalize(make_df())
    assert set(d.gold) <= {"met", "unmet", "unknown", "not_applicable"}
    assert "gpt4_label" in d


def test_no_patient_shared_and_covering():
    d = normalize(make_df())
    s = split_patients(d, seed=1)
    assert not set(s["dev"]) & set(s["heldout"])
    assert set(s["dev"]) | set(s["heldout"]) == set(d.patient_id)
    assert s["dev"] and s["heldout"]


def test_split_deterministic():
    d = normalize(make_df())
    assert split_patients(d, seed=7) == split_patients(d, seed=7)


def test_stats_helpers():
    assert count_sentences("0. a.\n1. b.\n2. c.") == 3
    r = pd.Series(dict(criterion_type="inclusion", gpt4_label="unmet", gold="unknown"))
    assert is_eliminating_error(r)
    r = pd.Series(dict(criterion_type="exclusion", gpt4_label="met", gold="unknown"))
    assert is_eliminating_error(r)
    r = pd.Series(dict(criterion_type="exclusion", gpt4_label="unmet", gold="met"))
    assert not is_eliminating_error(r)
