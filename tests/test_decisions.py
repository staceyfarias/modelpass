"""``Bridge.decide`` and the ``typesafe-api`` runtime (2026-12-15).

What this file holds:

1. The question and answer vocabulary (``modelpass.decisions``): what a
   ``YesNo``, ``Choice`` and ``Score`` accept and refuse.
2. The ``typesafe-api`` wire mapping, against a fake transport: what modelpass
   sends to ``POST /v1/systemone`` and how it reads what comes back. The vendor
   half of that evidence is TypeSafe's OpenAPI document
   (https://api.typesafe.ai/openapi.json, version 0.2.0, read 2026-12-15); the
   response bodies below are in the shapes that document types.
3. The door itself: one run through the bridge's own pipeline, so a decision
   gets the receipt, the stamp, the run-log line, the guard, the timeout and
   the retry verdict a chat call gets.
4. The refusals: every runtime without the ``decisions`` cell, a chat call on a
   decision runtime, and an answer that cannot be read.
5. The default transport, against a loopback server: one request, the bearer
   header, and no redirect followed.

Nothing here reaches a vendor. The live half is
``tests/live/test_typesafe_api_live.py``, first run green on 2026-12-15.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from modelpass import (
    Bridge,
    Capability,
    CapabilityNotSupported,
    Choice,
    ChoiceAnswer,
    Decision,
    DecisionEvent,
    GuardStop,
    QuotaExhausted,
    RunTimedOut,
    Score,
    ScoreAnswer,
    TerminalStatus,
    VendorRunFailed,
    YesNo,
    YesNoAnswer,
)
from modelpass.adapters.base import RunCancel
from modelpass.adapters.typesafe_api import (
    DEFAULT_BASE_URL,
    HttpResponse,
    TypeSafeAPIAdapter,
    _http_transport,
    answer_from_wire,
    question_param,
    request_body,
    token_usage,
)
from modelpass.capabilities import CapabilityRegistry, Support
from modelpass.connections import Connection, CredentialRef
from modelpass.decisions import DecisionRequest, coerce_questions, validate_state
from modelpass.errors import ConnectionDisabled, PreflightFailed
from modelpass.runtimes import API_RUNTIMES, VENDOR_OF, Runtime
from modelpass.store import ConnectionStore
from modelpass.testing import FakeAdapter
from modelpass.types import EVENT_TYPES, AuthMode, Retryable

KEY_VAR = "MODELPASS_TEST_TYPESAFE_KEY"
KEY = "ts-not-a-real-key-0123456789"
ENV = {KEY_VAR: KEY}
MODEL = "jev-latest"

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

#: A response in the shapes TypeSafe's OpenAPI document types (NoulAnswer,
#: ChoiceAnswer, ScoreAnswer, Usage), with the choice probabilities deliberately
#: out of the question's option order.
ANSWERS = {
    "model": "jev-1.14.0",
    "answers": {
        "urgency": {
            "type": "score",
            "score": 1.7,
            "confidence": 0.55,
            "legend": {
                "0": "Can wait",
                "1": "Needs attention this week",
                "2": "Needs attention today",
            },
            "probabilities": {"2": 0.8, "0": 0.1, "1": 0.1},
        },
        "billing": {"type": "noul", "noul": 0.98},
        "tone": {
            "type": "choice",
            "choice": "calm",
            "confidence": 0.7,
            "probabilities": {"excited": 0.05, "calm": 0.8, "angry": 0.15},
        },
    },
    "usage": {"input_tokens": 120, "output_tokens": 12},
}


def ok(payload: Any = None) -> HttpResponse:
    body = json.dumps(ANSWERS if payload is None else payload).encode()
    return HttpResponse(status=200, body=body)


class Recorder:
    """A transport that records each call and answers from a script."""

    def __init__(self, *responses: HttpResponse) -> None:
        self.responses = list(responses) or [ok()]
        self.calls: list[dict[str, Any]] = []

    def __call__(self, method, url, headers, body, cancel) -> HttpResponse:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers),
                "body": None if body is None else json.loads(body),
            }
        )
        return self.responses[min(len(self.calls), len(self.responses)) - 1]


def connection(**kwargs: Any) -> Connection:
    fields: dict[str, Any] = {
        "name": "jev",
        "runtime": Runtime.TYPESAFE_API,
        "auth_mode": AuthMode.API_KEY,
        "credential_ref": CredentialRef.parse(f"env:{KEY_VAR}"),
        "model": MODEL,
    }
    fields.update(kwargs)
    return Connection(**fields)


def bridge_for(
    tmp_path, transport, conn: Connection | None = None, env=None
) -> Bridge:
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(conn or connection())
    resolved_env = dict(ENV if env is None else env)
    return Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={
            Runtime.TYPESAFE_API: TypeSafeAPIAdapter(transport=transport, env=resolved_env)
        },
        env=resolved_env,
    )


def support_of(row, capability) -> Support:
    return row[capability]


# --- 1. the vocabulary ---------------------------------------------------------------


def test_a_choice_keeps_option_order_and_takes_names_alone():
    by_name = Choice("Which team?", ["billing", "tech", "sales"])
    assert list(by_name.options) == ["billing", "tech", "sales"]
    assert set(by_name.options.values()) == {None}
    described = Choice("Which team?", {"tech": "Product problems", "billing": None})
    assert list(described.options.items()) == [("tech", "Product problems"), ("billing", None)]


@pytest.mark.parametrize(
    "build",
    [
        lambda: YesNo(""),
        lambda: YesNo("ok?", yes=""),
        lambda: Choice("Which?", ["only-one"]),
        lambda: Choice("Which?", ["a", "a"]),
        lambda: Choice("Which?", [f"o{i}" for i in range(256)]),
        lambda: Choice("Which?", "abc"),
        lambda: Choice("Which?", {"a": 1, "b": None}),
        lambda: Score("How?", ["only-one"]),
        lambda: Score("How?", [f"l{i}" for i in range(11)]),
        lambda: Score("How?", "low"),
    ],
)
def test_a_malformed_question_is_refused_where_it_is_built(build):
    with pytest.raises(ValueError):
        build()


def test_the_limits_are_the_ones_both_vendors_read_accept():
    assert len(Choice("Which?", [f"o{i}" for i in range(255)]).options) == 255
    assert len(Score("How?", [f"l{i}" for i in range(10)]).levels) == 10


def test_questions_may_be_plain_mappings_and_keep_their_order():
    questions = coerce_questions(
        {
            "b": {"type": "score", "instructions": "How?", "levels": ["low", "high"]},
            "a": {"type": "yes_no", "instructions": "Ok?", "yes": "fine"},
            "c": {"type": "choice", "instructions": "Which?", "options": ["x", "y"]},
        }
    )
    assert [name for name, _ in questions] == ["b", "a", "c"]
    assert isinstance(questions[0][1], Score) and isinstance(questions[1][1], YesNo)
    assert questions[1][1].yes == "fine"
    assert isinstance(questions[2][1], Choice)


@pytest.mark.parametrize(
    "questions",
    [
        {},
        [],
        {"": YesNo("ok?")},
        {"q": "is it?"},
        {"q": {"type": "box", "instructions": "Locate it"}},
        {"q": {"type": "yes_no"}},
        {"q": {"type": "yes_no", "instructions": "ok?", "threshold": 0.5}},
    ],
)
def test_malformed_questions_are_a_value_error(questions):
    with pytest.raises(ValueError):
        coerce_questions(questions)


def test_state_is_a_string_or_json_and_is_never_rewritten():
    record = {"subject": "Refund", "lines": [1, 2.5, None]}
    assert validate_state(record) is record
    assert validate_state("text") == "text"
    for bad in ("", "   ", 3, None, b"bytes", {"x": float("nan")}, {"x": object()}):
        with pytest.raises(ValueError):
            validate_state(bad)


def test_an_answer_refuses_what_is_not_a_finite_number():
    with pytest.raises(ValueError):
        YesNoAnswer(probability=None)
    with pytest.raises(ValueError):
        YesNoAnswer(probability=True)
    with pytest.raises(ValueError):
        ScoreAnswer(score=float("inf"), confidence=0.5)
    assert YesNoAnswer(probability=1).probability == 1.0


# --- 2. the typesafe-api wire mapping -------------------------------------------------


def test_typesafe_sends_each_question_in_the_vendors_shape():
    assert question_param(YesNo("Is it spam?")) == {
        "type": "noul",
        "instructions": "Is it spam?",
    }
    assert question_param(YesNo("Is it spam?", yes="Advertising", no="A real message")) == {
        "type": "noul",
        "instructions": "Is it spam?",
        "criteria": {"true": "Advertising", "false": "A real message"},
    }
    assert question_param(YesNo("Is it spam?", no="A real message"))["criteria"] == {
        "false": "A real message"
    }
    assert question_param(QUESTIONS["tone"]) == {
        "type": "choice",
        "instructions": "What is the tone of this message?",
        "criteria": {"angry": "An upset or hostile message", "calm": None, "excited": None},
    }
    assert question_param(QUESTIONS["urgency"]) == {
        "type": "score",
        "instructions": "How urgent is this message?",
        "criteria": ["Can wait", "Needs attention this week", "Needs attention today"],
    }


def test_the_request_body_is_model_state_and_questions_and_nothing_else():
    state = {"subject": "Refund", "body": STATE}
    body = request_body(MODEL, DecisionRequest.build(state, QUESTIONS))
    assert set(body) == {"model", "state", "questions"}
    assert body["model"] == MODEL
    assert body["state"] == state
    assert list(body["questions"]) == ["billing", "tone", "urgency"]


def test_typesafe_usage_is_the_vendors_two_counts():
    usage = token_usage({"input_tokens": 120, "output_tokens": 12})
    assert (usage.input_tokens, usage.output_tokens) == (120, 12)
    assert usage.cached_input_tokens == 0 and usage.cache_write_tokens == 0
    assert token_usage(None).total_tokens == 0
    assert token_usage({"input_tokens": "120", "output_tokens": True}).total_tokens == 0


def test_an_answer_is_read_against_the_question_it_answers():
    tone = answer_from_wire("tone", QUESTIONS["tone"], ANSWERS["answers"]["tone"])
    assert tone == ChoiceAnswer(
        choice="calm",
        confidence=0.7,
        probabilities={"angry": 0.15, "calm": 0.8, "excited": 0.05},
    )
    # In the question's option order, whatever order the vendor used.
    assert list(tone.probabilities) == ["angry", "calm", "excited"]
    urgency = answer_from_wire("urgency", QUESTIONS["urgency"], ANSWERS["answers"]["urgency"])
    assert urgency == ScoreAnswer(score=1.7, confidence=0.55, probabilities=(0.1, 0.1, 0.8))


@pytest.mark.parametrize(
    ("name", "wire"),
    [
        ("billing", {"type": "choice", "choice": "calm"}),
        ("billing", {"type": "noul"}),
        ("billing", "0.98"),
        ("tone", {"type": "noul", "noul": 0.5}),
        (
            "tone",
            {
                "type": "choice",
                "choice": "furious",
                "confidence": 0.9,
                "probabilities": {"angry": 0.1, "calm": 0.1, "excited": 0.8},
            },
        ),
        (
            "tone",
            {
                "type": "choice",
                "choice": "calm",
                "confidence": 0.9,
                "probabilities": {"angry": 0.1, "calm": 0.9},
            },
        ),
        (
            "urgency",
            {"type": "score", "score": 1.0, "confidence": 0.5, "probabilities": {"0": 1.0}},
        ),
        (
            "urgency",
            {
                "type": "score",
                "score": None,
                "confidence": 0.5,
                "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5},
            },
        ),
    ],
)
def test_an_answer_to_a_different_question_is_refused(name, wire):
    with pytest.raises(ValueError):
        answer_from_wire(name, QUESTIONS[name], wire)


# --- 3. the door ----------------------------------------------------------------------


def test_typesafe_answers_come_back_under_the_callers_names(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    decision = bridge.decide("jev", STATE, QUESTIONS)

    assert isinstance(decision, Decision)
    # The caller's names, in the caller's order, not the vendor's.
    assert list(decision) == ["billing", "tone", "urgency"]
    assert decision["billing"] == YesNoAnswer(probability=0.98)
    assert decision["tone"].choice == "calm"
    assert decision["urgency"].score == 1.7
    assert decision.model == "jev-1.14.0"
    assert decision.status is TerminalStatus.OK
    assert decision.connection == "jev"
    assert (decision.usage.input_tokens, decision.usage.output_tokens) == (120, 12)
    assert len(transport.calls) == 1


def test_typesafe_sends_the_connections_key_and_nothing_ambient(tmp_path, monkeypatch):
    # The variable the vendor's own tooling would discover, and one that would
    # move the endpoint. Neither is named by the connection.
    monkeypatch.setenv("TYPESAFE_API_KEY", "ambient-key-that-must-not-be-sent")
    monkeypatch.setenv("TYPESAFE_API_BASE", "https://elsewhere.example")
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    bridge.decide("jev", STATE, {"billing": QUESTIONS["billing"]})

    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == f"{DEFAULT_BASE_URL}/v1/systemone"
    assert call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert call["headers"]["Content-Type"] == "application/json"
    assert "ambient" not in json.dumps(call["headers"])
    assert "TypeSafe-Danger-Zone-Long-Context" not in call["headers"]
    assert "TypeSafe-Danger-Zone-Images" not in call["headers"]
    assert call["body"] == {
        "model": MODEL,
        "state": STATE,
        "questions": {
            "billing": {"type": "noul", "instructions": "Is this message about billing?"}
        },
    }


def test_the_connections_base_url_and_the_calls_model_win(tmp_path):
    transport = Recorder()
    conn = connection(base_url="https://gateway.example/typesafe/")
    bridge = bridge_for(tmp_path, transport, conn)

    bridge.decide("jev", STATE, {"billing": QUESTIONS["billing"]}, model="jev-1.13.0")

    assert transport.calls[0]["url"] == "https://gateway.example/typesafe/v1/systemone"
    assert transport.calls[0]["body"]["model"] == "jev-1.13.0"


def test_long_context_is_a_header_sent_only_when_asked_for(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    decision = bridge.decide(
        "jev", STATE, {"billing": QUESTIONS["billing"]}, options={"long_context": True}
    )

    assert transport.calls[0]["headers"]["TypeSafe-Danger-Zone-Long-Context"] == "true"
    assert any("Long-Context" in note for note in decision.receipt.notes)


def test_a_decision_is_one_stamped_run_with_a_receipt_and_a_ledger_line(tmp_path):
    bridge = bridge_for(tmp_path, Recorder())

    decision = bridge.decide("jev", STATE, QUESTIONS)

    kinds = [event.type for event in decision.events]
    assert kinds == ["receipt", "usage", "decision", "terminal"]
    receipt = decision.receipt
    assert receipt.effective_auth_mode is AuthMode.API_KEY
    assert receipt.account and receipt.account.startswith("sha256:")
    assert KEY not in json.dumps(decision.to_dict())
    terminal = decision.events[-1]
    assert terminal.connection == "jev"
    assert terminal.runtime is Runtime.TYPESAFE_API
    assert terminal.auth_mode is AuthMode.API_KEY
    rows = bridge.run_log.read()
    assert len(rows) == 1
    assert rows[0]["connection"] == "jev"
    assert rows[0]["status"] == "ok"
    assert rows[0]["input_tokens"] == 120
    assert rows[0]["model"] == MODEL


def test_the_decision_event_and_the_decision_serialize(tmp_path):
    assert EVENT_TYPES["decision"] is DecisionEvent
    decision = bridge_for(tmp_path, Recorder()).decide("jev", STATE, QUESTIONS)
    event = next(e for e in decision.events if isinstance(e, DecisionEvent))
    data = json.loads(json.dumps(event.to_dict()))
    assert data["type"] == "decision"
    assert data["model"] == "jev-1.14.0"
    assert data["answers"]["billing"] == {"type": "yes_no", "probability": 0.98}
    assert data["answers"]["urgency"]["probabilities"] == [0.1, 0.1, 0.8]
    whole = json.loads(json.dumps(decision.to_dict()))
    assert whole["answers"]["tone"]["choice"] == "calm"
    assert whole["status"] == "ok"


def test_adecide_is_the_same_call_awaited(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    decision = asyncio.run(bridge.adecide("jev", STATE, QUESTIONS))

    assert decision["tone"].choice == "calm"
    assert len(transport.calls) == 1
    assert len(bridge.run_log.read()) == 1


def test_a_token_guard_reports_on_the_call_that_crossed_it(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    with pytest.raises(GuardStop):
        bridge.decide("jev", STATE, QUESTIONS, stop_at_tokens=100)

    # The request was already made: one call, its usage arrives with its answers.
    assert len(transport.calls) == 1
    assert bridge.run_log.read()[0]["status"] == "guard_stop"


def test_a_timeout_ends_a_call_the_endpoint_never_answers(tmp_path):
    released = threading.Event()

    def silent(method, url, headers, body, cancel):
        cancel.on_cancel(released.set)
        released.wait(30)
        return ok()

    bridge = bridge_for(tmp_path, silent)

    with pytest.raises(RunTimedOut):
        bridge.decide("jev", STATE, QUESTIONS, timeout=0.2)

    assert released.is_set()
    assert bridge.run_log.read()[0]["status"] == "timed_out"


def test_no_failover_is_followed_from_a_decision(tmp_path):
    from modelpass.connections import Guards, QuotaPolicy

    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(
        Connection(
            name="metered",
            runtime=Runtime.ANTHROPIC_API,
            auth_mode=AuthMode.API_KEY,
            credential_ref=CredentialRef.parse(f"env:{KEY_VAR}"),
            model="claude-haiku-5-5",
        )
    )
    store.add(
        connection(
            guards=Guards(
                on_quota_exhausted=QuotaPolicy(action="failover", failover="metered")
            )
        )
    )
    transport = Recorder(HttpResponse(status=429, body=b'{"detail": "slow down"}'))
    chat = FakeAdapter(runtime=Runtime.ANTHROPIC_API)
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={
            Runtime.TYPESAFE_API: TypeSafeAPIAdapter(transport=transport, env=ENV),
            Runtime.ANTHROPIC_API: chat,
        },
        env=dict(ENV),
    )

    with pytest.raises(QuotaExhausted):
        bridge.decide("jev", STATE, QUESTIONS)

    assert chat.requests == []
    assert len(bridge.run_log.read()) == 1


# --- 4. endings that are not answers --------------------------------------------------


def test_a_rate_limit_that_names_a_wait_is_retryable_after_it(tmp_path):
    transport = Recorder(
        HttpResponse(
            status=429, headers={"retry-after": "7"}, body=b'{"detail": "rate limited"}'
        )
    )
    bridge = bridge_for(tmp_path, transport)

    with pytest.raises(QuotaExhausted) as excinfo:
        bridge.decide("jev", STATE, QUESTIONS)

    assert excinfo.value.status_code == 429
    assert excinfo.value.retry_after == 7.0
    assert excinfo.value.retryable is Retryable.YES
    # One attempt: nothing here retries.
    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    ("status", "body", "retryable"),
    [
        (400, b'{"detail": "state is too long"}', Retryable.NO),
        (401, b'{"detail": "invalid key"}', Retryable.NO),
        (422, b'{"detail": [{"loc": ["body", "state"], "msg": "Field required"}]}', Retryable.NO),
        (529, b"overloaded", Retryable.YES),
        (302, b"", None),
    ],
)
def test_a_refusal_from_the_endpoint_raises_with_its_status(tmp_path, status, body, retryable):
    transport = Recorder(HttpResponse(status=status, body=body))
    bridge = bridge_for(tmp_path, transport)

    with pytest.raises(VendorRunFailed) as excinfo:
        bridge.decide("jev", STATE, QUESTIONS)

    assert excinfo.value.status_code == status
    assert f"HTTP {status}" in str(excinfo.value)
    if retryable is not None:
        assert excinfo.value.retryable is retryable
    assert len(transport.calls) == 1
    assert bridge.run_log.read()[0]["status"] == "error"


@pytest.mark.parametrize(
    "payload",
    [
        # One answer missing.
        {**ANSWERS, "answers": {k: v for k, v in ANSWERS["answers"].items() if k != "tone"}},
        # An answer of the wrong type for its question.
        {**ANSWERS, "answers": {**ANSWERS["answers"], "billing": ANSWERS["answers"]["tone"]}},
        # No answers at all.
        {"model": "jev-1.14.0", "usage": ANSWERS["usage"]},
    ],
)
def test_answers_that_cannot_all_be_read_are_an_error_not_a_partial_decision(
    tmp_path, payload
):
    bridge = bridge_for(tmp_path, Recorder(ok(payload)))

    with pytest.raises(VendorRunFailed) as excinfo:
        bridge.decide("jev", STATE, QUESTIONS)

    assert "could not be read" in str(excinfo.value)
    # The call was billed, and the ledger says what it cost.
    row = bridge.run_log.read()[0]
    assert row["status"] == "error"
    assert row["input_tokens"] == 120


def test_a_body_that_is_not_json_is_an_error(tmp_path):
    bridge = bridge_for(tmp_path, Recorder(HttpResponse(status=200, body=b"<html>")))
    with pytest.raises(VendorRunFailed) as excinfo:
        bridge.decide("jev", STATE, QUESTIONS)
    assert "not JSON" in str(excinfo.value)


def test_a_transport_failure_is_a_terminal_and_not_a_traceback(tmp_path):
    def broken(method, url, headers, body, cancel):
        raise ConnectionResetError("reset by peer")

    bridge = bridge_for(tmp_path, broken)
    with pytest.raises(VendorRunFailed) as excinfo:
        bridge.decide("jev", STATE, QUESTIONS)
    assert "ConnectionResetError" in str(excinfo.value)
    assert bridge.run_log.read()[0]["status"] == "error"


# --- 5. the refusals before anything is sent -----------------------------------------


def _connection_for(runtime: Runtime) -> Connection:
    if runtime in (Runtime.ANTHROPIC_SDK, Runtime.OPENAI_SDK, Runtime.GOOGLE_CLI):
        return Connection(
            name="other",
            runtime=runtime,
            auth_mode=AuthMode.SUBSCRIPTION,
            credential_ref=CredentialRef.native_login(),
            experimental=runtime is Runtime.GOOGLE_CLI,
        )
    return Connection(
        name="other",
        runtime=runtime,
        auth_mode=AuthMode.API_KEY,
        credential_ref=CredentialRef.parse(f"env:{KEY_VAR}"),
        base_url="https://host.example/v1" if runtime is Runtime.OPENAI_COMPATIBLE else None,
        experimental=runtime is Runtime.GOOGLE_SDK,
    )


@pytest.mark.parametrize(
    "runtime", [r for r in Runtime if r is not Runtime.TYPESAFE_API], ids=lambda r: r.value
)
def test_decide_is_refused_on_every_runtime_without_the_cell(tmp_path, runtime):
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(_connection_for(runtime))
    fake = FakeAdapter(runtime=runtime)
    bridge = Bridge(
        store=store, registry=CapabilityRegistry(), adapters={runtime: fake}, env=dict(ENV)
    )

    with pytest.raises(CapabilityNotSupported) as excinfo:
        bridge.decide("other", STATE, QUESTIONS)

    assert excinfo.value.capability == "decisions"
    assert excinfo.value.runtime == runtime.value
    assert "does not emulate a decision model" in str(excinfo.value)
    assert fake.preflights == [] and fake.requests == []
    assert bridge.run_log.read() == ()


def test_a_chat_call_on_a_decision_runtime_is_refused_on_the_chat_cell(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    with pytest.raises(CapabilityNotSupported) as excinfo:
        bridge.ask("jev", "Is this about billing?")

    assert excinfo.value.capability == "chat"
    assert "bridge.decide()" in str(excinfo.value)
    with pytest.raises(CapabilityNotSupported):
        bridge.new_chat(connection="jev")
    assert transport.calls == []


def test_the_callers_own_mistakes_are_raised_before_anything_is_sent(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    with pytest.raises(ValueError):
        bridge.decide("jev", "", QUESTIONS)
    with pytest.raises(ValueError):
        bridge.decide("jev", STATE, {})
    with pytest.raises(ValueError):
        bridge.decide("jev", STATE, {"q": Choice("Which?", ["a", "b"])}, stop_at_tokens=-1)

    assert transport.calls == []


def test_a_disabled_connection_refuses_a_decision(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport, connection(enabled=False))
    with pytest.raises(ConnectionDisabled):
        bridge.decide("jev", STATE, QUESTIONS)
    assert transport.calls == []


def test_a_call_with_no_model_anywhere_is_refused_before_anything_is_sent(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport, connection(model=None))

    with pytest.raises(PreflightFailed) as excinfo:
        bridge.decide("jev", STATE, QUESTIONS)

    assert "names no model" in str(excinfo.value)
    assert transport.calls == []
    # And the model on the call is enough.
    assert bridge.decide("jev", STATE, QUESTIONS, model=MODEL)["billing"].probability == 0.98


def test_a_credential_that_does_not_resolve_is_refused_before_anything_is_sent(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport, env={})
    with pytest.raises(PreflightFailed):
        bridge.decide("jev", STATE, QUESTIONS)
    assert transport.calls == []


# --- 6. the runtime and its row -------------------------------------------------------


def test_typesafe_api_is_an_api_runtime_with_its_own_vendor_and_no_package():
    from modelpass.adapters import ADAPTER_REGISTRY, load_adapter

    assert Runtime.TYPESAFE_API.value == "typesafe-api"
    assert Runtime.TYPESAFE_API in API_RUNTIMES
    assert VENDOR_OF[Runtime.TYPESAFE_API] == "typesafe"
    assert Runtime.TYPESAFE_API in ADAPTER_REGISTRY
    adapter = load_adapter(Runtime.TYPESAFE_API)
    assert isinstance(adapter, TypeSafeAPIAdapter)
    assert TypeSafeAPIAdapter.is_available()


def test_the_typesafe_row_is_three_supported_cells_and_checked_absences():
    registry = CapabilityRegistry()
    assert Capability.DECISIONS.value == "decisions"
    row = registry.row(Runtime.TYPESAFE_API)
    supported = {cap for cap, support in row.items() if support is Support.SUPPORTED}
    assert supported == {
        Capability.DECISIONS,
        Capability.USAGE_TOKENS,
        Capability.API_KEY_AUTH,
    }
    open_cells = {cap for cap, support in row.items() if support is Support.UNVERIFIED}
    assert open_cells == {Capability.CACHE_AUTOMATIC}
    for capability in Capability:
        note = registry.note(Runtime.TYPESAFE_API, capability) or ""
        # The six web cells carry the web contract's own dated note.
        assert re.search(r"20\d\d-\d\d-\d\d", note), capability
        if support_of(row, capability) is Support.SUPPORTED:
            assert "2026-12-15" in note, capability
    decisions = registry.note(Runtime.TYPESAFE_API, Capability.DECISIONS) or ""
    assert "openapi.json" in decisions and "0.2.0" in decisions
    assert "live-verified" in decisions and "jev-1.14.0" in decisions
    assert "test_typesafe_sends_each_question_in_the_vendors_shape" in decisions


def test_decisions_is_supported_on_typesafe_api_only_with_dated_notes():
    registry = CapabilityRegistry()
    assert registry.runtimes_supporting(Capability.DECISIONS) == (Runtime.TYPESAFE_API,)
    for runtime in Runtime:
        if runtime is Runtime.TYPESAFE_API:
            continue
        assert registry.support(runtime, Capability.DECISIONS) is Support.UNSUPPORTED
        note = registry.note(runtime, Capability.DECISIONS) or ""
        assert "2026-12-15" in note, runtime
    # The vendor that does ship one says so, and says what is not yet known.
    openai = registry.note(Runtime.OPENAI_API, Capability.DECISIONS) or ""
    assert "/v1/decisions" in openai and "has not been read" in openai


def test_the_preflight_says_how_the_request_is_made_and_sends_nothing(tmp_path):
    transport = Recorder()
    bridge = bridge_for(tmp_path, transport)

    receipt = bridge.preflight("jev")

    assert receipt.ok
    assert receipt.binary is None and receipt.plan_name is None
    assert any("no redirect followed" in note for note in receipt.notes)
    assert transport.calls == []


def test_the_model_list_probe_is_opt_in_and_reads_the_vendors_shape(tmp_path):
    listing = {
        "models": [
            {"name": "jev-latest", "description": "x", "release_date": "2026-09-15"},
            {"name": "jev-1.14.0", "description": "x", "release_date": "2026-10-14"},
        ]
    }
    transport = Recorder(HttpResponse(status=200, body=json.dumps(listing).encode()))
    bridge = bridge_for(tmp_path, transport)

    plain = bridge.preflight("jev")
    assert transport.calls == []
    assert not any("jev-1.14.0" in note for note in plain.notes)

    adapter = bridge.adapter_for(Runtime.TYPESAFE_API)
    from modelpass.adapters.base import RunRequest
    from modelpass.preflight import plan_launch

    conn = bridge.connection("jev")
    probe = adapter.probe(
        RunRequest(connection=conn, messages=(), plan=plan_launch(conn, ENV))
    )
    assert probe is not None and probe.ok
    assert probe.models == ("jev-latest", "jev-1.14.0")
    assert transport.calls[0]["method"] == "GET"
    assert transport.calls[0]["url"] == f"{DEFAULT_BASE_URL}/v1/models"
    assert transport.calls[0]["headers"]["Authorization"] == f"Bearer {KEY}"


# --- 7. the default transport, against a loopback server ------------------------------


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]]

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.seen.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": self.rfile.read(length),
            }
        )
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/v1/systemone")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.dumps(ANSWERS).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Retry-After", "3")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        return


@pytest.fixture
def loopback():
    seen: list[dict[str, Any]] = []
    handler = type("Handler", (_Handler,), {"seen": seen})
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_the_default_transport_makes_one_request_with_the_headers_it_was_given(loopback):
    base, seen = loopback
    response = _http_transport(
        "POST",
        f"{base}/v1/systemone",
        {"Authorization": "Bearer abc", "Content-Type": "application/json"},
        b'{"x": 1}',
        RunCancel(),
    )
    assert response.status == 200
    assert json.loads(response.body) == ANSWERS
    assert response.headers["retry-after"] == "3"
    assert seen == [
        {"path": "/v1/systemone", "authorization": "Bearer abc", "body": b'{"x": 1}'}
    ]


def test_the_default_transport_follows_no_redirect(loopback):
    base, seen = loopback
    response = _http_transport(
        "POST", f"{base}/redirect", {"Authorization": "Bearer abc"}, b"{}", RunCancel()
    )
    assert response.status == 302
    # The bearer token went to the host that was named, once, and nowhere else.
    assert [call["path"] for call in seen] == ["/redirect"]


def test_a_decision_through_the_default_transport_end_to_end(tmp_path, loopback):
    base, seen = loopback
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(connection(base_url=base))
    bridge = Bridge(store=store, registry=CapabilityRegistry(), env=dict(ENV))

    decision = bridge.decide("jev", STATE, QUESTIONS)

    assert decision["tone"].choice == "calm"
    assert len(seen) == 1
    assert seen[0]["authorization"] == f"Bearer {KEY}"
    assert json.loads(seen[0]["body"])["model"] == MODEL
