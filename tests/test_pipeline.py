"""Tests sans réseau : métriques, client mocké, garde-fou heldout."""
import json

import pytest

from trialmatch import evaluate as ev
from trialmatch import run
from trialmatch.llm import OpenRouterClient, parse_judgment
from trialmatch.schema import Judgment, json_schema


# --- kappa -------------------------------------------------------------------
def test_kappa_known_case():
    # Exemple classique : 50 items, accord observé 0.70, attendu 0.50 -> kappa 0.40
    a = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert ev.cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_perfect_and_chance():
    assert ev.cohen_kappa(list("abcab"), list("abcab")) == pytest.approx(1.0)
    assert ev.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)


# --- McNemar -----------------------------------------------------------------
def test_mcnemar_exact_values():
    assert ev.mcnemar_exact(0, 0) == 1.0
    assert ev.mcnemar_exact(5, 5) == 1.0
    assert ev.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert ev.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert ev.mcnemar_exact(9, 1) == ev.mcnemar_exact(1, 9)


def test_mcnemar_counts():
    m = ev.mcnemar([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (m["a_only"], m["b_only"], m["both"], m["neither"]) == (2, 1, 1, 1)
    assert m["p"] == pytest.approx(1.0)


# --- erreurs qui écartent le patient ------------------------------------------
@pytest.mark.parametrize("ctype,gold,pred,expected", [
    ("inclusion", "unknown", "unmet", True),
    ("inclusion", "met", "unmet", True),
    ("inclusion", "not_applicable", "unmet", True),
    ("inclusion", "unmet", "unmet", False),
    ("inclusion", "unknown", "met", False),
    ("exclusion", "unknown", "met", True),
    ("exclusion", "unmet", "met", True),
    ("exclusion", "met", "met", False),
    ("exclusion", "unknown", "unmet", False),
])
def test_is_eliminating(ctype, gold, pred, expected):
    assert ev.is_eliminating(ctype, gold, pred) is expected


def test_majority_vote_and_bootstrap():
    assert ev.majority_vote(["unmet", "unknown", "unknown"]) == "unknown"
    assert ev.majority_vote(["met", "unmet", "unknown"]) == "met"  # égalité -> première rep
    assert ev.majority_vote([None, float("nan")]) is None
    lo, hi = ev.bootstrap_ci([1, 0, 1, 1, 0, 1], ["p1", "p1", "p2", "p2", "p3", "p3"])
    assert 0 <= lo <= hi <= 1
    assert ev.bootstrap_ci([1, 0] * 10, list(range(20))) == ev.bootstrap_ci([1, 0] * 10, list(range(20)))


# --- client mocké --------------------------------------------------------------
class FakeResp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.text = json.dumps(body)

    def json(self):
        return self._body


def ok(content, cost=0.001):
    return FakeResp(200, {"model": "m", "choices": [{"message": {"content": content}}],
                          "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost,
                                    "completion_tokens_details": {"reasoning_tokens": 5}}})


class FakeSession:
    def __init__(self, responses):
        self.responses, self.payloads = list(responses), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(json)
        return self.responses.pop(0)


def client(responses, supported=("structured_outputs", "max_tokens")):
    s = FakeSession(responses)
    c = OpenRouterClient(model="m", api_key="k", session=s, supported=set(supported), sleep=lambda _: None)
    return c, s


VALID = json.dumps({"label": "unknown", "rationale": "not stated", "evidence_sentences": [0, 2]})


def test_valid_output_and_payload():
    c, s = client([ok(VALID)])
    r = c.judge("p")
    assert r.error is None and r.judgment.label == "unknown" and r.judgment.route is None
    assert r.judgment.evidence_sentences == [0, 2]
    assert (r.prompt_tokens, r.completion_tokens, r.reasoning_tokens, r.cost) == (100, 20, 5, 0.001)
    p = s.payloads[0]
    assert p["response_format"]["type"] == "json_schema" and p["usage"] == {"include": True}
    assert "temperature" not in p  # non supporté -> non envoyé


def test_json_object_fallback_and_temperature():
    c, s = client([ok(VALID)], supported=("temperature",))
    c.judge("p")
    assert s.payloads[0]["response_format"] == {"type": "json_object"}
    assert s.payloads[0]["temperature"] == 0


def test_invalid_then_valid_retries_once():
    c, s = client([ok('{"label": "maybe", "rationale": "x", "evidence_sentences": []}'), ok(VALID)])
    r = c.judge("p")
    assert r.error is None and r.attempts == 2 and r.cost == pytest.approx(0.002)


def test_invalid_twice_gives_error():
    c, s = client([ok("not json"), ok("{}")])
    r = c.judge("p")
    assert r.judgment is None and r.error.startswith("sortie invalide") and len(s.payloads) == 2


def test_retry_on_429_and_5xx():
    c, s = client([FakeResp(429, {}), FakeResp(503, {}), ok(VALID)])
    r = c.judge("p")
    assert r.error is None and len(s.payloads) == 3


def test_no_retry_on_400():
    c, s = client([FakeResp(400, {"error": "bad"}), ok(VALID)])
    r = c.judge("p")
    assert r.judgment is None and "400" in r.error and len(s.payloads) == 1


def test_parse_judgment_strictness():
    assert parse_judgment("```json\n" + VALID + "\n```").label == "unknown"
    with pytest.raises(Exception):
        parse_judgment('{"label": "met", "rationale": "x", "evidence_sentences": [], "extra": 1}')
    assert Judgment(label="met", rationale="x", route="ask_site").route == "ask_site"
    sch = json_schema()
    assert sch["additionalProperties"] is False and set(sch["required"]) == set(sch["properties"])
    assert "route" not in sch and "route" in json_schema(with_route=True)["properties"]


# --- garde-fou heldout ------------------------------------------------------------
def test_heldout_guard(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("le split ne doit pas être lu")
    monkeypatch.setattr(run, "load_split", boom)
    monkeypatch.setattr(run, "OpenRouterClient", boom)
    with pytest.raises(SystemExit) as e:
        run.main(["--split", "heldout", "--limit", "1"])
    assert "i-froze-the-policy" in str(e.value)
    run.check_split("heldout", froze_policy=True)  # autorisé avec le flag
    run.check_split("dev", froze_policy=False)
    with pytest.raises(SystemExit):
        run.check_split("train", froze_policy=False)


def test_resume_skips_done(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"annotation_id": 1, "error": None}) + "\n"
                 + json.dumps({"annotation_id": 2, "error": "x"}) + "\n")
    assert run.done_ids(p) == {1}
    assert run.output_path("v1", "openai/gpt-5.6-luna", "dev", 2, tmp_path).name == \
        "v1-openai-gpt-5.6-luna-dev-rep2.jsonl"


# --- V3 : route obligatoire si unknown, politique injectée ---------------------------
from pydantic import ValidationError  # noqa: E402

from trialmatch.schema import RoutedJudgment  # noqa: E402


def test_routed_judgment_route_iff_unknown():
    assert RoutedJudgment(label="unknown", rationale="x", route="ask_site").route == "ask_site"
    assert RoutedJudgment(label="met", rationale="x", route=None).route is None
    with pytest.raises(ValidationError, match="route obligatoire"):
        RoutedJudgment(label="unknown", rationale="x", route=None)
    for lab in ("met", "unmet", "not_applicable"):
        with pytest.raises(ValidationError, match="null"):
            RoutedJudgment(label=lab, rationale="x", route="human_review")
    with pytest.raises(ValidationError):
        RoutedJudgment(label="unknown", rationale="x", route="ask_doctor")
    # V1 (sans politique) reste permissif
    assert Judgment(label="unknown", rationale="x").route is None


def test_parse_and_client_with_route():
    with pytest.raises(ValidationError):
        parse_judgment(VALID, with_route=True)  # unknown sans route
    routed = json.dumps({"label": "unknown", "rationale": "x", "evidence_sentences": [], "route": "ask_site"})
    assert parse_judgment(routed, with_route=True).route == "ask_site"
    # sortie sans route puis sortie valide : un nouvel essai, puis succès
    c, s = client([ok(VALID), ok(routed)])
    r = c.judge("p", with_route=True)
    assert r.error is None and r.attempts == 2 and r.judgment.route == "ask_site"
    sch = s.payloads[0]["response_format"]["json_schema"]["schema"]
    assert "route" in sch["required"] and None in sch["properties"]["route"]["enum"]
    # deux sorties sans route -> erreur consignée
    c, _ = client([ok(VALID), ok(VALID)])
    r = c.judge("p", with_route=True)
    assert r.judgment is None and "route obligatoire" in r.error


def test_v3_template_contains_full_policy():
    raw = (run.PROMPTS_DIR / "v3.md").read_text()
    policy = run.POLICY_PATH.read_text().strip()
    assert raw.count(run.POLICY_SLOT) == 1
    assert "# Labelling policy" not in raw  # pas de copie divergente : la politique n'est que dans policies/
    tpl, with_route = run.load_template("v3")
    assert with_route is True and policy in tpl and run.POLICY_SLOT not in tpl
    v1, v1_route = run.load_template("v1")
    assert v1_route is False and policy not in v1
    # les champs patient sont toujours rendus
    row = {"trial_title": "T", "criterion_type": "exclusion", "criterion_text": "C", "note": "0. N"}
    out = run.render(tpl, row)
    assert "Criterion: C" in out and "{{" not in out and policy in out


def test_v3_template_follows_policy_file(tmp_path):
    (tmp_path / "v3.md").write_text("A\n{{policy}}\nB {{note}}")
    pol = tmp_path / "policy.md"
    pol.write_text("RULE ONE\n")
    tpl, wr = run.load_template("v3", tmp_path, pol)
    assert tpl == "A\nRULE ONE\nB {{note}}" and wr
    t1 = run.policy_tag(pol)
    pol.write_text("RULE TWO\n")
    assert run.load_template("v3", tmp_path, pol)[0] == "A\nRULE TWO\nB {{note}}"
    assert run.policy_tag(pol) != t1
    assert run.output_path("v3", "a/b", "dev", 1, tmp_path, policy_tag="abc").name == "v3-pabc-a-b-dev-rep1.jsonl"


def test_vote_route_and_transitions():
    assert ev.vote_route(["unknown", "unknown", "unmet"], ["human_review", "ask_site", None], "unknown") == "human_review"
    assert ev.vote_route(["unknown", "unknown", "unknown"], ["ask_site", "human_review", "human_review"],
                         "unknown") == "human_review"
    assert ev.vote_route(["unmet", "unmet", "unknown"], [None, None, "ask_site"], "unmet") is None
    gold = ["unmet", "unmet", "met", "unknown"]
    ct = ["exclusion", "exclusion", "inclusion", "inclusion"]
    a = ["unknown", "unmet", "met", "unknown"]
    b = ["unmet", "unmet", "unknown", "unknown"]
    broken, fixed = ev.transitions(gold, ct, a, b)
    assert broken == {("inclusion", "met", "unknown"): 1}
    assert fixed == {("exclusion", "unmet", "unknown"): 1}
