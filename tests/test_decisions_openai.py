"""``Bridge.decide`` on ``openai-api``: OpenAI's Decisions API (2026-12-15).

The second decision runtime, and the reason this file exists beside
``tests/test_decisions.py``: the same ``decide()`` call, the same questions and
the same ``Decision``, over a different vendor's wire shape. What is held here:

1. The mapping (``modelpass.adapters.openai_decisions``): what is sent to
   ``POST /decisions`` and how the answers are read. The vendor half of that
   evidence is OpenAI's "Create a decision" reference and Decisions guide, read
   2026-12-15; the response bodies below are in the shapes the reference types.
2. The door, through the bridge, against a fake client.
3. The **real** ``openai`` client over an ``httpx.MockTransport``, because the
   pinned SDK has no typed ``decisions`` resource and the request goes through
   its generic ``post``: this is what shows that path reaches ``/v1/decisions``
   with the connection's key and nothing ambient.
4. A per-question refusal, which this API can return and TypeSafe's cannot.

Nothing here reaches a vendor. The live half is
``tests/live/test_openai_decisions_live.py``, first run green on 2026-12-15.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from modelpass import (
    Bridge,
    Capability,
    Choice,
    ChoiceAnswer,
    QuotaExhausted,
    RefusedAnswer,
    Score,
    ScoreAnswer,
    TerminalStatus,
    VendorRunFailed,
    YesNo,
    YesNoAnswer,
)
from modelpass.adapters.openai_api import OpenAIAPIAdapter
from modelpass.adapters.openai_decisions import (
    DECISIONS_MODEL,
    answer_from_wire,
    decision_notes,
    input_param,
    question_param,
    read_answers,
    request_body,
    token_usage,
)
from modelpass.capabilities import CapabilityRegistry, Support
from modelpass.connections import Connection, CredentialRef
from modelpass.decisions import DecisionRequest
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import AuthMode, Retryable

#: The preflight refuses ``openai-api`` where the ``openai`` package is absent, even
#: with a fake client, so these skip in the bare CI environment.
NEEDS_SDK = pytest.mark.skipif(
    not OpenAIAPIAdapter.is_available(),
    reason="needs the modelpass[openai-api] extra: openai is not installed",
)

KEY_VAR = "MODELPASS_TEST_OPENAI_KEY"
KEY = "sk-not-a-real-key-0123456789"
ENV = {KEY_VAR: KEY}

STATE = "I was charged twice for my subscription this month. Please refund it."
QUESTIONS = {
    "billing": YesNo("Is this message about billing?"),
    "tone": Choice(
        "What is the tone of this message?",
        {"angry": "An upset or hostile message", "calm": None, "excited": None},
    ),
    "urgency": Score(
        "How urgent is this message?",
        ["Can wait", "Needs attention this week", "Needs attention today"],
    ),
}

#: A response in the shapes the reference types: answers in question order,
#: each echoing its question's name, with the choice probabilities deliberately
#: out of the question's option order.
RESPONSE = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "billing", "probability": 0.95},
        {
            "type": "choice",
            "name": "tone",
            "choice": "calm",
            "confidence": 0.7,
            "probabilities": [
                {"value": "excited", "probability": 0.05},
                {"value": "calm", "probability": 0.8},
                {"value": "angry", "probability": 0.15},
            ],
        },
        {
            "type": "score",
            "name": "urgency",
            "score": 1.7,
            "confidence": 0.55,
            "probabilities": [
                {"value": 0, "label": "Can wait", "probability": 0.1},
                {"value": 1, "label": "Needs attention this week", "probability": 0.1},
                {"value": 2, "label": "Needs attention today", "probability": 0.8},
            ],
        },
    ],
    "usage": {
        "input_tokens": 142,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 142,
    },
}


class FakeError(Exception):
    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"vendor said {status_code}")
        self.status_code = status_code
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = type("Response", (), {"headers": headers})()


class FakeClient:
    """Stands in for ``openai.OpenAI``: records each generic ``post``."""

    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.posts: list[dict[str, Any]] = []
        self.closed = False

    def post(self, path: str, *, body: Any, cast_to: Any) -> Any:
        self.posts.append({"path": path, "body": json.loads(json.dumps(body))})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def close(self) -> None:
        self.closed = True


class Factory:
    def __init__(self, outcome: Any = None) -> None:
        self.outcome = RESPONSE if outcome is None else outcome
        self.clients: list[FakeClient] = []
        self.kwargs: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> FakeClient:
        self.kwargs.append(kwargs)
        client = FakeClient(self.outcome)
        self.clients.append(client)
        return client

    @property
    def posts(self) -> list[dict[str, Any]]:
        return [post for client in self.clients for post in client.posts]


def connection(**kwargs: Any) -> Connection:
    fields: dict[str, Any] = {
        "name": "openai-key",
        "runtime": Runtime.OPENAI_API,
        "auth_mode": AuthMode.API_KEY,
        "credential_ref": CredentialRef.parse(f"env:{KEY_VAR}"),
        # A chat model, as a real connection would carry. A decision must not
        # be sent to it.
        "model": "gpt-6.3-sol",
    }
    fields.update(kwargs)
    return Connection(**fields)


def bridge_for(tmp_path, factory: Any, conn: Connection | None = None) -> Bridge:
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(conn or connection())
    return Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={Runtime.OPENAI_API: OpenAIAPIAdapter(client_factory=factory, env=ENV)},
        env=dict(ENV),
    )


# --- 1. the mapping -------------------------------------------------------------------


def test_openai_sends_each_question_in_the_vendors_shape():
    assert question_param("spam", YesNo("Is it spam?")) == {
        "type": "predicate",
        "name": "spam",
        "instructions": "Is it spam?",
    }
    assert question_param("tone", QUESTIONS["tone"]) == {
        "type": "choice",
        "name": "tone",
        "instructions": "What is the tone of this message?",
        "choices": [
            {"value": "angry", "description": "An upset or hostile message"},
            {"value": "calm"},
            {"value": "excited"},
        ],
    }
    assert question_param("urgency", QUESTIONS["urgency"]) == {
        "type": "score",
        "name": "urgency",
        "instructions": "How urgent is this message?",
        "levels": [
            {"label": "Can wait"},
            {"label": "Needs attention this week"},
            {"label": "Needs attention today"},
        ],
    }


def test_a_yes_no_description_is_appended_to_the_instructions_and_disclosed():
    question = YesNo("Is it spam?", yes="Unsolicited advertising", no="A real message")
    assert question_param("spam", question)["instructions"] == (
        "Is it spam?\nYes means: Unsolicited advertising\nNo means: A real message"
    )
    decision = DecisionRequest.build(STATE, {"spam": question, "plain": YesNo("Ok?")})
    notes = decision_notes(decision)
    assert len(notes) == 1
    assert "appended to the instructions" in notes[0] and "spam" in notes[0]
    assert "plain" not in notes[0]
    assert decision_notes(DecisionRequest.build(STATE, QUESTIONS)) == ()


def test_state_goes_as_text_or_as_one_input_json_part():
    assert input_param("plain text") == "plain text"
    record = {"ticket": {"body": "Refund please"}, "charges": [49, 49]}
    assert input_param(record) == [
        {"role": "user", "content": [{"type": "input_json", "data": record}]}
    ]
    rows = [{"id": 1}, {"id": 2}]
    assert input_param(rows)[0]["content"][0] == {"type": "input_json", "data": rows}
    # An array that is not all objects has no input_json shape, and an array at
    # the top of ``input`` would be read as messages: it goes as JSON text.
    assert input_param(["a", "b", 3]) == '["a","b",3]'
    notes = decision_notes(DecisionRequest.build(["a", "b"], {"q": YesNo("Ok?")}))
    assert "compact JSON text" in notes[0]
    notes = decision_notes(DecisionRequest.build(record, {"q": YesNo("Ok?")}))
    assert "input_json" in notes[0]


def test_the_request_body_is_model_input_and_questions_in_order():
    body = request_body(DECISIONS_MODEL, DecisionRequest.build(STATE, QUESTIONS))
    assert set(body) == {"model", "input", "questions"}
    assert body["model"] == "gpt-6-luna"
    assert body["input"] == STATE
    assert [q["name"] for q in body["questions"]] == ["billing", "tone", "urgency"]


def test_usage_puts_the_cache_counts_beside_the_input_count():
    usage = token_usage(RESPONSE["usage"])
    assert usage.input_tokens == 42
    assert usage.cached_input_tokens == 100
    assert usage.cache_write_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 142
    written = token_usage(
        {
            "input_tokens": 500,
            "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 300},
            "output_tokens": 0,
        }
    )
    assert (written.input_tokens, written.cached_input_tokens, written.cache_write_tokens) == (
        100,
        100,
        300,
    )
    assert token_usage(None).total_tokens == 0


def test_answers_are_read_in_question_order_against_their_questions():
    decision = DecisionRequest.build(STATE, QUESTIONS)
    answers = read_answers(decision, RESPONSE["answers"])
    assert list(answers) == ["billing", "tone", "urgency"]
    assert answers["billing"] == YesNoAnswer(probability=0.95)
    assert answers["tone"] == ChoiceAnswer(
        choice="calm",
        confidence=0.7,
        probabilities={"angry": 0.15, "calm": 0.8, "excited": 0.05},
    )
    assert list(answers["tone"].probabilities) == ["angry", "calm", "excited"]
    assert answers["urgency"] == ScoreAnswer(
        score=1.7, confidence=0.55, probabilities=(0.1, 0.1, 0.8)
    )


def _with(index: int, **changes: Any) -> list[dict[str, Any]]:
    answers = json.loads(json.dumps(RESPONSE["answers"]))
    answers[index].update(changes)
    return answers


@pytest.mark.parametrize(
    "wire",
    [
        None,
        "answers",
        RESPONSE["answers"][:2],
        # Out of question order.
        [RESPONSE["answers"][1], RESPONSE["answers"][0], RESPONSE["answers"][2]],
        _with(0, name="other"),
        _with(0, name=None),
        _with(0, type="choice"),
        _with(0, probability=None),
        _with(1, choice="furious"),
        # A boolean is a different value from the string, and only strings were sent.
        _with(1, choice=True),
        _with(1, probabilities=[{"value": "calm", "probability": 1.0}]),
        _with(1, probabilities="none"),
        _with(2, type="predicate"),
        _with(2, probabilities=[{"value": 0, "label": "Can wait", "probability": 1.0}]),
        _with(
            2,
            probabilities=[
                {"value": "0", "probability": 0.1},
                {"value": "1", "probability": 0.1},
                {"value": "2", "probability": 0.8},
            ],
        ),
    ],
)
def test_answers_that_do_not_answer_the_questions_are_refused(wire):
    with pytest.raises(ValueError):
        read_answers(DecisionRequest.build(STATE, QUESTIONS), wire)


def test_a_refusal_is_an_answer_to_any_question_type():
    for name, question in QUESTIONS.items():
        answer = answer_from_wire(name, question, {"type": "refusal", "name": name})
        assert answer == RefusedAnswer()
        assert answer.to_dict() == {"type": "refusal"}


# --- 2. the door ----------------------------------------------------------------------


@NEEDS_SDK
def test_openai_answers_come_back_under_the_callers_names(tmp_path):
    factory = Factory()
    bridge = bridge_for(tmp_path, factory)

    decision = bridge.decide("openai-key", STATE, QUESTIONS)

    assert list(decision) == ["billing", "tone", "urgency"]
    assert decision["billing"].probability == 0.95
    assert decision["tone"].choice == "calm"
    assert decision["urgency"].score == 1.7
    assert decision.model == "gpt-6-luna"
    assert decision.status is TerminalStatus.OK
    assert decision.usage.input_tokens == 42
    assert decision.usage.cached_input_tokens == 100
    assert [event.type for event in decision.events] == [
        "receipt",
        "usage",
        "decision",
        "terminal",
    ]
    assert len(factory.posts) == 1
    assert factory.posts[0]["path"] == "/decisions"
    # The client was built with the connection's own key, and closed afterwards.
    assert factory.kwargs == [{"api_key": KEY, "base_url": None}]


@NEEDS_SDK
def test_a_decision_runs_on_the_decision_model_not_the_connections_chat_model(tmp_path):
    factory = Factory({**RESPONSE, "answers": RESPONSE["answers"][:1]})
    bridge = bridge_for(tmp_path, factory)

    decision = bridge.decide("openai-key", STATE, {"billing": QUESTIONS["billing"]})

    assert factory.posts[0]["body"]["model"] == "gpt-6-luna"
    assert decision.receipt.model == "gpt-6-luna"
    assert any("not on this connection's chat model" in n for n in decision.receipt.notes)
    row = bridge.run_log.read()[0]
    assert row["model"] == "gpt-6-luna"
    assert row["connection"] == "openai-key"
    assert row["status"] == "ok"
    assert (row["input_tokens"], row["cached_input_tokens"]) == (42, 100)

    # And a model named on the call wins.
    bridge.decide("openai-key", STATE, {"billing": QUESTIONS["billing"]}, model="gpt-7-luna")
    assert factory.posts[1]["body"]["model"] == "gpt-7-luna"


@NEEDS_SDK
def test_what_the_mapping_wrote_is_on_the_receipt(tmp_path):
    bridge = bridge_for(tmp_path, Factory({**RESPONSE, "answers": RESPONSE["answers"][:1]}))

    decision = bridge.decide(
        "openai-key",
        {"ticket": STATE},
        {"billing": YesNo("Is this about billing?", yes="Mentions a charge")},
    )

    notes = " | ".join(decision.receipt.notes)
    assert "POST /decisions" in notes
    assert "appended to the instructions" in notes
    assert "input_json" in notes


@NEEDS_SDK
def test_a_refused_question_does_not_fail_the_others(tmp_path):
    answers = json.loads(json.dumps(RESPONSE["answers"]))
    answers[1] = {"type": "refusal", "name": "tone"}
    bridge = bridge_for(tmp_path, Factory({**RESPONSE, "answers": answers}))

    decision = bridge.decide("openai-key", STATE, QUESTIONS)

    assert decision.status is TerminalStatus.OK
    assert isinstance(decision["tone"], RefusedAnswer)
    assert decision["billing"].probability == 0.95
    assert decision["urgency"].score == 1.7
    assert json.loads(json.dumps(decision.to_dict()))["answers"]["tone"] == {"type": "refusal"}


@NEEDS_SDK
def test_adecide_is_the_same_call_awaited(tmp_path):
    factory = Factory()
    bridge = bridge_for(tmp_path, factory)

    decision = asyncio.run(bridge.adecide("openai-key", STATE, QUESTIONS))

    assert decision["tone"].choice == "calm"
    assert len(factory.posts) == 1
    assert len(bridge.run_log.read()) == 1


@NEEDS_SDK
def test_a_rate_limit_that_names_a_wait_is_retryable_after_it(tmp_path):
    factory = Factory(FakeError(429, retry_after="5"))
    bridge = bridge_for(tmp_path, factory)

    with pytest.raises(QuotaExhausted) as excinfo:
        bridge.decide("openai-key", STATE, QUESTIONS)

    assert excinfo.value.status_code == 429
    assert excinfo.value.retry_after == 5.0
    assert excinfo.value.retryable is Retryable.YES
    assert len(factory.posts) == 1


@NEEDS_SDK
def test_a_vendor_refusal_of_the_request_raises_with_its_status(tmp_path):
    bridge = bridge_for(tmp_path, Factory(FakeError(400)))

    with pytest.raises(VendorRunFailed) as excinfo:
        bridge.decide("openai-key", STATE, QUESTIONS)

    assert excinfo.value.status_code == 400
    assert excinfo.value.retryable is Retryable.NO
    assert bridge.run_log.read()[0]["status"] == "error"


@NEEDS_SDK
def test_answers_that_cannot_all_be_read_are_an_error_and_still_billed(tmp_path):
    bridge = bridge_for(tmp_path, Factory({**RESPONSE, "answers": RESPONSE["answers"][:2]}))

    with pytest.raises(VendorRunFailed) as excinfo:
        bridge.decide("openai-key", STATE, QUESTIONS)

    assert "could not be read" in str(excinfo.value)
    row = bridge.run_log.read()[0]
    assert row["status"] == "error"
    assert row["cached_input_tokens"] == 100


def test_more_questions_than_the_api_takes_is_refused_before_anything_is_sent(tmp_path):
    factory = Factory()
    bridge = bridge_for(tmp_path, factory)
    many = {f"q{i}": YesNo("Ok?") for i in range(401)}

    with pytest.raises(ValueError) as excinfo:
        bridge.decide("openai-key", STATE, many)

    assert "at most 400" in str(excinfo.value)
    assert factory.posts == []


def test_a_chat_call_on_the_same_connection_is_unchanged(tmp_path):
    """The decision path is taken only by a request that carries a decision."""
    from modelpass.adapters.base import RunRequest
    from modelpass.preflight import plan_launch

    conn = connection()
    adapter = OpenAIAPIAdapter(client_factory=Factory(), env=ENV)
    chat_request = RunRequest(connection=conn, messages=(), plan=plan_launch(conn, ENV))
    assert chat_request.decision is None
    # ``openai-compatible`` inherits this adapter and has no decision model.
    from modelpass.adapters.openai_compatible import OpenAICompatibleAdapter

    assert OpenAIAPIAdapter.decision_model == "gpt-6-luna"
    assert OpenAICompatibleAdapter.decision_model is None
    assert adapter.decision_model == "gpt-6-luna"


# --- 3. the real client, over a mock transport ----------------------------------------


def test_the_real_client_posts_to_v1_decisions_with_the_connections_key(
    tmp_path, monkeypatch
):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from modelpass.adapters.openai_api import _client_kwargs

    # Ambient values the SDK would otherwise discover. None is named by the
    # connection, so none may shape the request.
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key-that-must-not-be-sent")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-ambient")
    seen: list[dict[str, Any]] = []

    def answer(request):
        seen.append(
            {
                "method": request.method,
                "url": str(request.url),
                "authorization": request.headers.get("authorization"),
                "organization": request.headers.get("openai-organization"),
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(200, json=RESPONSE)

    def factory(*, api_key: str, base_url: str | None):
        return openai.OpenAI(
            **_client_kwargs(openai, api_key=api_key, base_url=base_url),
            http_client=httpx.Client(transport=httpx.MockTransport(answer)),
        )

    bridge = bridge_for(tmp_path, factory)

    decision = bridge.decide("openai-key", STATE, QUESTIONS)

    assert decision["tone"].choice == "calm"
    assert len(seen) == 1, "one request: nothing here retries"
    call = seen[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://api.openai.com/v1/decisions"
    assert call["authorization"] == f"Bearer {KEY}"
    assert call["organization"] is None
    assert call["body"]["model"] == "gpt-6-luna"
    assert call["body"]["input"] == STATE
    assert [q["type"] for q in call["body"]["questions"]] == ["predicate", "choice", "score"]


def test_the_real_client_does_not_retry_a_rate_limit(tmp_path):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from modelpass.adapters.openai_api import _client_kwargs

    calls: list[str] = []

    def answer(request):
        calls.append(str(request.url))
        return httpx.Response(
            429, headers={"retry-after": "4"}, json={"error": {"message": "slow down"}}
        )

    def factory(*, api_key: str, base_url: str | None):
        return openai.OpenAI(
            **_client_kwargs(openai, api_key=api_key, base_url=base_url),
            http_client=httpx.Client(transport=httpx.MockTransport(answer)),
        )

    bridge = bridge_for(tmp_path, factory)

    with pytest.raises(QuotaExhausted) as excinfo:
        bridge.decide("openai-key", STATE, QUESTIONS)

    assert len(calls) == 1
    assert excinfo.value.retry_after == 4.0
    assert excinfo.value.retryable is Retryable.YES


def test_the_installed_sdk_still_has_no_typed_decisions_resource():
    """The reason the request goes through ``post``. When this fails, the SDK
    has gained the resource and the adapter should use it."""
    openai = pytest.importorskip("openai")
    if not openai.__version__.startswith("2."):
        pytest.skip("written against the 2.x line the openai-api extra pins")
    client = openai.OpenAI(api_key="x", base_url="https://api.openai.com/v1", max_retries=0)
    assert not hasattr(client, "decisions")
    assert callable(client.post)


# --- 4. the cell ----------------------------------------------------------------------


def test_the_openai_api_decisions_cell_names_its_evidence():
    registry = CapabilityRegistry()
    assert registry.support(Runtime.OPENAI_API, Capability.DECISIONS) is Support.SUPPORTED
    note = registry.note(Runtime.OPENAI_API, Capability.DECISIONS) or ""
    assert "2026-12-15" in note
    assert "live-verified" in note and "456 input tokens" in note
    assert "gpt-6-luna" in note and "openai 2.32.0" in note
    assert "test_openai_sends_each_question_in_the_vendors_shape" in note
    assert "test_the_real_client_posts_to_v1_decisions_with_the_connections_key" in note
    # The shape-only sibling does not inherit it.
    assert (
        registry.support(Runtime.OPENAI_COMPATIBLE, Capability.DECISIONS)
        is Support.UNSUPPORTED
    )
