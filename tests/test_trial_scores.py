"""Tests sans réseau : TREC 2022 (échantillon), scores d'essai, AUROC, NDCG, agrégation LLM."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from trialmatch import llm_aggregate as LA
from trialmatch import run
from trialmatch import trec2022 as T22
from trialmatch import trial_scores as TS
from trialmatch.llm import OpenRouterClient


# --- échantillon TREC 2022 ------------------------------------------------------------
def _meta(inc):
    return {"metadata": {"inclusion_criteria": inc, "exclusion_criteria": ""}, "title": "t"}


def test_read_qrels_prefix(tmp_path):
    q = tmp_path / "q.txt"
    q.write_text("1 0 NCT1 2\n1 0 NCT2 1\n1 0 NCT3 0\n12 0 NCT4 2\n\n")
    assert T22.read_qrels(q) == {"trec-20221": {"eligible": ["NCT1"], "excluded": ["NCT2"]},
                                 "trec-202212": {"eligible": ["NCT4"], "excluded": []}}


def test_sample_pairs_two_per_class_and_shortfalls():
    corpus = {f"NCT{i}": _meta("Adult patients") for i in range(8)}
    corpus["NCT9"] = _meta("")  # aucun critère
    qrels = {"trec-20222": {"eligible": ["NCT0", "NCT1", "NCT2", "NCT9"], "excluded": ["NCT3", "NCT4", "NCT5"]},
             "trec-20221": {"eligible": ["NCT6"], "excluded": ["NCT7", "NCT8"]}}
    pairs, skipped, short = T22.sample_pairs(qrels, corpus, seed=3)
    assert (pairs, skipped, short) == T22.sample_pairs(qrels, corpus, seed=3)
    by = lambda pid, lab: [p["trial_id"] for p in pairs if p["patient_id"] == pid and p["trial_label"] == lab]
    assert by("trec-20221", "eligible") == ["NCT6"] and by("trec-20221", "excluded") == ["NCT7"]
    assert len(by("trec-20222", "eligible")) == 2 and set(by("trec-20222", "eligible")) <= {"NCT0", "NCT1", "NCT2"}
    assert len(by("trec-20222", "excluded")) == 2
    assert [p["patient_id"] for p in pairs][:2] == ["trec-20221"] * 2  # ordre des topics
    assert short == [{"patient_id": "trec-20221", "trial_label": "eligible", "available": 1},
                     {"patient_id": "trec-20221", "trial_label": "excluded", "available": 1}]
    assert {(s["trial_id"], s["reason"]) for s in skipped} == {("NCT9", "aucun critère"), ("NCT8", "absent du corpus")}
    rows = T22.build_rows(pairs, {"trec-20221": "One. Two.", "trec-20222": "Three."}, corpus)
    assert rows[0]["annotation_id"] == T22.ID_OFFSET and rows[0]["gold"] is None
    assert rows[0]["note"] == "0. One.\n1. Two."


# --- scores linéaires --------------------------------------------------------------------
def crit_df(spec):
    """spec : {(patient, trial, label): [types...]} -> lignes du split, annotation_id consécutifs."""
    rows, aid = [], 0
    for (pid, tid, lab), types in spec.items():
        for t in types:
            rows.append({"annotation_id": aid, "patient_id": pid, "trial_id": tid, "trial_label": lab,
                         "criterion_type": t, "criterion_text": f"c{aid}", "note": f"note {pid}",
                         "trial_title": f"title {tid}"})
            aid += 1
    return pd.DataFrame(rows)


def test_linear_scores():
    crit = crit_df({("p1", "A", "eligible"): ["inclusion"] * 4 + ["exclusion"] * 2,
                    ("p1", "B", "excluded"): ["exclusion"] * 2})
    labels = pd.Series(["met", "met", "unmet", None, "met", "unmet", "unknown", "not_applicable"])
    p = TS.linear_scores(crit, labels).set_index("trial_id")
    a = p.loc["A"]
    assert (a.pct_inc_met, a.pct_inc_unmet, a.pct_exc_met, a.pct_exc_unmet) == (50.0, 25.0, 50.0, 50.0)
    assert a.linear == pytest.approx(50 - 25 - 50) and a.n_failed == 1
    b = p.loc["B"]  # pas d'inclusion -> 0
    assert (b.n_inc, b.pct_inc_met, b.pct_exc_met, b.linear) == (0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="incomplète"):
        TS.linear_scores(crit, labels.iloc[:-1])


# --- AUROC ------------------------------------------------------------------------------
def test_auroc_known_values():
    assert TS.auroc([1, 1, 0, 0], [3, 4, 1, 2]) == 1.0
    assert TS.auroc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0
    assert TS.auroc([1, 0], [5, 5]) == 0.5  # ex aequo
    # 2 positifs x 2 négatifs : (1 + 0.5 + 1 + 1) / 4
    assert TS.auroc([1, 1, 0, 0], [3, 2, 2, 1]) == pytest.approx(0.875)
    assert math.isnan(TS.auroc([1, 1], [1, 2]))


def test_auroc_ci_and_diff():
    y = np.array([1, 0] * 10, bool)
    g = np.repeat(np.arange(10), 2)
    s_good = np.where(y, 1.0, 0.0) + np.linspace(0, 0.1, 20)
    s_bad = -s_good
    r = TS.auroc_ci(y, s_good, g)
    assert r["value"] == 1.0 and r["ci"] == (1.0, 1.0)
    d = TS.auroc_diff(y, s_bad, s_good, g)
    assert d["a"] == 0.0 and d["b"] == 1.0 and d["diff"] == 1.0 and d["excludes_0"]
    d0 = TS.auroc_diff(y, s_good, s_good, g)
    assert d0["diff"] == 0.0 and d0["ci"] == (0.0, 0.0) and not d0["excludes_0"]
    assert TS.auroc_ci(y, s_good, g) == TS.auroc_ci(y, s_good, g)  # déterministe


# --- NDCG / P@10 --------------------------------------------------------------------------
def test_ndcg_and_precision():
    gains = [2, 2, 1, 1]
    assert TS.ndcg_at_k([4, 3, 2, 1], gains) == pytest.approx(1.0)
    worst = (1 + 1 / np.log2(3) + 2 / np.log2(4) + 2 / np.log2(5))
    ideal = (2 + 2 / np.log2(3) + 1 / np.log2(4) + 1 / np.log2(5))
    assert TS.ndcg_at_k([1, 2, 3, 4], gains) == pytest.approx(worst / ideal)
    # tous ex aequo : remise moyenne pour chacun
    flat = np.mean(1 / np.log2(np.arange(2, 6)))
    assert TS.ndcg_at_k([0, 0, 0, 0], gains) == pytest.approx(6 * flat / ideal)
    assert TS.ndcg_at_k([0, 0], [0, 0]) != TS.ndcg_at_k([0, 0], [0, 0])  # NaN si aucun gain
    # coupure k=1 avec ex aequo au sommet
    assert TS.ndcg_at_k([1, 1, 0], [2, 0, 0], k=1) == pytest.approx(0.5)
    assert TS.precision_at_k([4, 3, 2, 1], gains) == pytest.approx(0.4)  # constant si < 10 essais
    assert TS.precision_at_k([1, 1, 0], [1, 0, 0], k=1) == pytest.approx(0.5)


# --- agrégation LLM dans les scores ---------------------------------------------------------
def pairs_fixture():
    return pd.DataFrame({
        "patient_id": ["p1", "p1", "p2", "p2"], "trial_id": ["A", "B", "C", "D"],
        "trial_label": ["eligible", "excluded", "eligible", "excluded"],
        "linear": [10.0, -20.0, 0.0, 5.0], "n_failed": [0, 0, 0, 0],
        **{k: [0.0] * 4 for k in ("pct_inc_met", "pct_inc_unmet", "pct_exc_met", "pct_exc_unmet")},
    })


def test_add_llm_neutral_on_failure_and_combined():
    agg = pd.DataFrame({"patient_id": ["p1", "p1", "p2"], "trial_id": ["A", "B", "C"],
                        "relevance": [90, 40, None], "eligibility": [80, -60, None],
                        "error": [None, None, "boom"]}).set_index(["patient_id", "trial_id"])
    p = TS.add_llm(pairs_fixture(), agg).set_index("trial_id")
    assert p.loc["A", "eligibility"] == 80 and p.loc["B", "relevance"] == 40
    assert p.loc["C", "eligibility"] == 0.0 and p.loc["C", "relevance"] == 50.0 and p.loc["C", "agg_failed"]
    assert p.loc["D", "eligibility"] == 0.0 and p.loc["D", "agg_failed"]  # absente
    # rangs normalisés : linear (A 1, B 0, C 1/3, D 2/3), eligibility (A 1, B 0, C=D 0.5)
    assert p.combined.to_dict() == pytest.approx({"A": 1.0, "B": 0.0, "C": (1 / 3 + 0.5) / 2, "D": (2 / 3 + 0.5) / 2})


def test_evaluate_and_report():
    agg = pd.DataFrame({"patient_id": ["p1", "p1", "p2", "p2"], "trial_id": list("ABCD"),
                        "relevance": [90, 40, 70, 60], "eligibility": [80, -60, 50, -10],
                        "error": [None] * 4}).set_index(["patient_id", "trial_id"])
    v3 = TS.add_llm(pairs_fixture(), agg)
    v1 = v3.assign(linear=-v3.linear)
    m = TS.evaluate_system(v3)
    assert m["scores"]["eligibility"]["auroc"]["value"] == 1.0
    assert m["scores"]["linear"]["auroc"]["value"] == pytest.approx(0.75)  # A>B, A>D, C>B, C<D
    assert m["scores"]["eligibility"]["ndcg10"]["value"] == pytest.approx(1.0)
    assert m["scores"]["eligibility"]["p10"]["value"] == pytest.approx(0.2)
    c = TS.compare_variants(v1, v3, "linear")
    assert c["diff"] == pytest.approx(m["scores"]["linear"]["auroc"]["value"] - TS.evaluate_system(v1)["scores"]["linear"]["auroc"]["value"])
    assert TS.compare_scores(v3, "linear", "eligibility")["diff"] == pytest.approx(0.25)
    text = TS.report({"V1": v1, "V3": v3}, "t")
    assert "| LLM eligibility |" in text and "V3: A = linear, B = eligibility" in text
    assert "Failed LLM aggregations" in text
    with pytest.raises(ValueError):
        TS.compare_variants(v1, v3.iloc[:3], "linear")


# --- agrégation LLM : prompt, appel, fichiers ----------------------------------------------
def test_format_criteria_and_build_pairs():
    crit = crit_df({("p1", "A", "eligible"): ["inclusion", "exclusion", "exclusion"]})
    res = pd.DataFrame({"label": ["met", None, "unmet"],
                        "rationale": ["Age  stated.", None, "x" * 400]}, index=[0, 1, 2])
    pairs = LA.build_pairs(crit, res, "T={{trial_title}}\nN={{note}}\n{{criteria}}")
    assert len(pairs) == 1 and pairs[0]["patient_id"] == "p1"
    pr = pairs[0]["prompt"]
    assert pr.startswith("T=title A\nN=note p1\nInclusion criteria:\n1. c0\n   Assessment: met. Reason: Age stated.")
    assert "Exclusion criteria:\n1. c1\n   Assessment: unknown (no valid assessment available)\n2. c2" in pr
    assert "eligible" not in pr  # le label d'essai n'entre pas dans le prompt
    assert len(pr.split("Reason: ")[-1]) == LA.RATIONALE_MAX
    with pytest.raises(ValueError, match="incomplète"):
        LA.build_pairs(crit, res.iloc[:2], "x")


def test_real_prompt_has_all_slots():
    t = LA.PROMPT_PATH.read_text()
    for slot in ("{{trial_title}}", "{{note}}", "{{criteria}}"):
        assert t.count(slot) == 1
    assert "{{" not in LA.render(t, "n", "t", "c")


class FakeResp:
    def __init__(self, body):
        self.status_code, self._body, self.text = 200, body, json.dumps(body)

    def json(self):
        return self._body


def ok(content):
    return FakeResp({"model": "m", "choices": [{"message": {"content": content}}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001}})


class FakeSession:
    def __init__(self, responses):
        self.responses, self.payloads = list(responses), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(json)
        return self.responses.pop(0)


def fake_client(responses, supported=("structured_outputs", "max_tokens", "temperature")):
    s = FakeSession(responses)
    return OpenRouterClient(model="m", api_key="k", session=s, supported=set(supported), sleep=lambda _: None), s


GOOD = json.dumps({"relevance": 80, "eligibility": -40, "rationale": "r"})


def test_aggregate_call_payload_and_retry():
    c, s = fake_client([ok(json.dumps({"relevance": 150, "eligibility": 0, "rationale": "r"})), ok(GOOD)])
    r = LA.aggregate_call(c, "p")
    assert (r["relevance"], r["eligibility"], r["error"], r["attempts"]) == (80, -40, None, 2)
    assert r["cost"] == pytest.approx(0.002) and r["raw"] is None
    p = s.payloads[0]
    assert p["response_format"]["json_schema"]["name"] == "trial_scores"
    assert p["response_format"]["json_schema"]["schema"] == LA.agg_schema()
    assert p["temperature"] == 0 and p["max_tokens"] == c.max_tokens  # mêmes paramètres client
    c2, _ = fake_client([ok("nope"), ok("{}")])
    r2 = LA.aggregate_call(c2, "p")
    assert r2["relevance"] is None and r2["error"].startswith("sortie invalide")


def test_variant_name_and_output_path(tmp_path):
    f = tmp_path / "v3-p342299aa-openai-gpt-5.6-luna-trec2022-rep1.jsonl"
    assert LA.variant_name(f, "trec2022") == "v3-p342299aa-openai-gpt-5.6-luna"
    assert LA.output_path(f, "trec2022", tmp_path).name == "agg-v3-p342299aa-openai-gpt-5.6-luna-trec2022.jsonl"
    with pytest.raises(SystemExit):
        LA.variant_name(f, "trec2021")


def test_run_pairs_resume(tmp_path):
    out = tmp_path / "agg.jsonl"
    pairs = [{"patient_id": "p1", "trial_id": t, "prompt": "x"} for t in ("A", "B")]
    c, _ = fake_client([ok(GOOD), ok("bad"), ok("bad")])
    LA.run_pairs(c, pairs, out, {"split": "s"}, concurrency=1)
    assert LA.done_keys(out) == {("p1", "A")}
    c2, s2 = fake_client([ok(GOOD)])
    new = LA.run_pairs(c2, pairs, out, {"split": "s"}, concurrency=1)
    assert len(new) == 1 and new[0]["trial_id"] == "B" and len(s2.payloads) == 1
    df = LA.read_agg(out)
    assert len(df) == 2 and df["error"].isna().all() and df.loc[("p1", "B"), "eligibility"] == -40


# --- garde-fous -----------------------------------------------------------------------------
def test_trec2022_guards(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("le split ne doit pas être lu")
    for mod in (run, LA):
        monkeypatch.setattr(mod, "load_split", boom)
        monkeypatch.setattr(mod, "OpenRouterClient", boom)
    with pytest.raises(SystemExit) as e:
        run.main(["--split", "trec2022", "--limit", "1"])
    assert "i-froze-the-policy" in str(e.value) and "trec2022" in str(e.value)
    with pytest.raises(SystemExit) as e:
        LA.main(["--split", "trec2022", "--criteria", "results/v3-x-trec2022-rep1.jsonl"])
    assert "i-froze-the-policy" in str(e.value)
    run.check_split("trec2022", froze_policy=True)
