"""Incertitude -> règles de revue, sur fixture synthétique (sans réseau, sans les vrais résultats)."""
import json

import pandas as pd
import pytest

from trialmatch import uncertainty as u
from trialmatch.llm import DEFAULT_MODEL
from trialmatch.run import model_slug, policy_tag

# aid, patient, trial, type, gold
GOLD = [
    (1, "p1", "t1", "inclusion", "met"),
    (2, "p1", "t1", "inclusion", "unknown"),
    (3, "p1", "t1", "exclusion", "unmet"),
    (4, "p2", "t2", "exclusion", "unmet"),
    (5, "p2", "t2", "inclusion", "met"),
    (6, "p2", "t3", "exclusion", "unknown"),
]
# labels des 5 répétitions par paire
REPS = {
    1: ["met"] * 5,                                          # 5/5 juste
    2: ["unmet", "unmet", "unmet", "unknown", "unknown"],    # 3/5, écarte le patient (erreur)
    3: ["unmet", "unmet", "unmet", "unmet", "met"],          # 4/5 juste
    4: ["unknown"] * 5,                                      # 5/5 unknown, faux
    5: ["met", "unknown", "met", "unknown", "met"],          # 3/5 juste
    6: ["met"] * 5,                                          # 5/5, écarte le patient (erreur)
}


def gold_df() -> pd.DataFrame:
    return pd.DataFrame([{"annotation_id": a, "patient_id": p, "trial_id": t, "criterion_type": ct, "gold": g}
                         for a, p, t, ct, g in GOLD]).set_index("annotation_id")


def labels_df(n_reps: int = 5) -> pd.DataFrame:
    return pd.DataFrame({f"rep{k}": {a: labs[k - 1] for a, labs in REPS.items()} for k in range(1, n_reps + 1)})


@pytest.fixture
def frame():
    return u.build_frame(gold_df(), labels_df())


def test_vote_and_share():
    assert u.vote_and_share(["a", "b", "a"]) == ("a", 2, 3)
    assert u.vote_and_share(["a", "b", "c"]) == ("a", 1, 3)
    assert u.vote_and_share(["a", None, "a"]) == ("a", 2, 2)
    assert u.vote_and_share([None, None]) == (None, 0, 0)


def test_eliminating_label():
    assert u.eliminating_label("inclusion", "unmet")
    assert u.eliminating_label("exclusion", "met")
    assert not u.eliminating_label("inclusion", "met")
    assert not u.eliminating_label("exclusion", "unmet")
    assert not u.eliminating_label("exclusion", "unknown")


def test_build_frame(frame):
    assert frame.level.to_dict() == {1: "5/5", 2: "3/5", 3: "4/5", 4: "5/5", 5: "3/5", 6: "5/5"}
    assert frame.correct.tolist() == [True, False, True, False, True, False]
    assert frame.elim_label.tolist() == [False, True, False, False, False, True]
    assert frame.elim_error.tolist() == [False, True, False, False, False, True]
    assert frame.unanimous.tolist() == [True, False, False, True, False, True]


def test_rules(frame):
    s = {k: u.rule_stats(frame, f(frame), k) for k, (_, f) in u.RULES.items()}
    a = s["a"]
    assert (a.n_auto, a.auto_errors, a.auto_elim, a.n_review) == (6, 3, 2, 0)
    assert a.acc_auto == pytest.approx(0.5) and a.coverage == 1.0
    b = s["b"]  # pair 4 en revue
    assert (b.n_auto, b.auto_errors, b.auto_elim, b.n_review) == (5, 2, 2, 1)
    c = s["c"]  # 2, 3, 5 en revue
    assert (c.n_auto, c.auto_errors, c.auto_elim) == (3, 2, 1)
    assert c.review_per_pt == pytest.approx(3 / 3)  # 3 paires patient-essai
    d = s["d"]  # 2, 3, 4, 5
    assert (d.n_auto, d.auto_errors, d.auto_elim) == (2, 1, 1)
    f = s["f"]  # 2, 6
    assert (f.n_auto, f.auto_errors, f.auto_elim) == (4, 1, 0)
    assert f.acc_if_review_perfect == pytest.approx(5 / 6)
    assert s["f+d"].n_review == 5 and s["f+d"].auto_errors == 0
    assert u.best_rule(list(s.values())).rule == "f"


def test_all_reviewed_gives_nan_accuracy(frame):
    st = u.rule_stats(frame, pd.Series(True, index=frame.index))
    assert st.n_auto == 0 and st.acc_auto != st.acc_auto and st.acc_if_review_perfect == 1.0


def test_coverage_curve_monotonic(frame):
    pts = u.coverage_curve(frame)
    assert [lev for lev, _ in pts] == [">= 3/5", ">= 4/5", ">= 5/5"]
    cov = [s.coverage for _, s in pts]
    assert cov == sorted(cov, reverse=True) and cov[0] == 1.0
    assert pts[-1][1].n_auto == 3
    pts_u = u.coverage_curve(frame, always_review_unknown=True)
    assert all(su.n_auto <= s.n_auto for (_, s), (_, su) in zip(pts, pts_u))


def test_calibration(frame):
    c = u.calibration(frame).set_index("level")
    assert c.loc["5/5", "pairs"] == 3 and c.loc["5/5", "accuracy"] == pytest.approx(1 / 3)
    assert c.loc["3/5", "accuracy"] == pytest.approx(0.5)
    assert c.share_pairs.sum() == pytest.approx(1.0)


def write_rep(path, labels: dict):
    with path.open("w") as f:
        for aid, lab in labels.items():
            f.write(json.dumps({"annotation_id": aid, "patient_id": "x", "label": lab, "route": None,
                                "cost": 0.01, "error": None, "latency_s": 1.0}) + "\n")


def test_build_report(tmp_path):
    data = tmp_path / "data"
    res = tmp_path / "results"
    (res / u.EXTRA_DIR_NAME).mkdir(parents=True)
    data.mkdir()
    g = gold_df().reset_index()
    for split in ("dev", "heldout"):
        g.to_json(data / f"{split}.jsonl", orient="records", lines=True)
    v1 = f"v1-{model_slug(DEFAULT_MODEL)}"
    v3 = f"v3-p{policy_tag()}-{model_slug(DEFAULT_MODEL)}"
    for k in range(1, 6):
        labs = {a: l[k - 1] for a, l in REPS.items()}
        target = res if k <= 3 else res / u.EXTRA_DIR_NAME
        write_rep(target / f"{v3}-heldout-rep{k}.jsonl", labs)
        if k <= 3:
            for run in (v1, v3):
                write_rep(res / f"{run}-dev-rep{k}.jsonl", labs)
            write_rep(res / f"{v1}-heldout-rep{k}.jsonl", labs)
    files = u.rep_files(res, v3, "heldout")
    assert list(files) == [1, 2, 3, 4, 5]
    md, curve = u.build_report(res, data)
    assert "post hoc" in md and "heldout, V3, 5 répétitions" in md
    assert "coût 0.12 $" in md  # 2 reps x 6 paires x 0,01 $
    assert "**f. revue des labels qui écartent le patient**" in md
    assert set(curve.config) == {"heldout-V3-5reps", "heldout-V3-3reps", "heldout-V1-3reps",
                                 "dev-V3-3reps", "dev-V1-3reps"}
    assert {"coverage", "acc_auto", "auto_elim_errors", "review_per_pt"} <= set(curve.columns)
