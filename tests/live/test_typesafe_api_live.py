"""Live drive of the ``typesafe-api`` adapter. **Spends real money**, though little.

Three calls against TypeSafe's real endpoint, and they are the things a fake
transport cannot answer:

1. one yes/no question -- the endpoint really accepts the request modelpass
   builds, the key really authenticates, and usage really comes back;
2. one call mixing all three question types -- every answer really arrives in
   the shape ``modelpass.adapters.typesafe_api.answer_from_wire`` reads, under
   the caller's own names, with probabilities that behave like probabilities;
3. one token-free model listing.

Everything else about this adapter is pinned by ``tests/test_decisions.py``,
which drives a fake and runs by default.

Quarantined the same way the other live files are:

* marked ``live``, which ``addopts`` deselects by default;
* additionally gated on ``SUBPASS_LIVE_TESTS=1``;
* refused outright when a CI environment is detected;
* gated on ``MODELPASS_LIVE_TYPESAFE_API_KEY`` -- a variable of its own, so that
  having a TypeSafe key on the machine is never enough to start spending.
  Naming it explicitly is the consent.

It uses a temp connection store, never the user's ``~/.modelpass``. At the
price read on 2026-12-15 ($0.042 per million input tokens, output free) the
whole file costs a small fraction of a cent.

Run with::

    SUBPASS_LIVE_TESTS=1 MODELPASS_LIVE_TYPESAFE_API_KEY=... \\
        python -m pytest -m live tests/live/test_typesafe_api_live.py

**What a green run moves.** No cell: ``decisions``, ``usage_tokens`` and
``api_key_auth`` already read ``supported`` on offline evidence, and their notes
say no live call has been made. A green run is what lets those notes say
otherwise, with the date and the model that answered. It says nothing about
whether the answers are *right* for a given workload; that is a question about
the caller's own data.
"""

from __future__ import annotations

import os

import pytest

from modelpass.bridge import Bridge
from modelpass.connections import Connection, CredentialRef, Guards
from modelpass.decisions import Choice, ChoiceAnswer, Score, ScoreAnswer, YesNo, YesNoAnswer
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import AuthMode, TerminalStatus

pytestmark = pytest.mark.live

#: Environment variables that mean "this is CI". Live tests must never run there.
_CI_MARKERS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")

#: The key this file spends, under a name nothing else discovers by itself.
KEY_VAR = "MODELPASS_LIVE_TYPESAFE_API_KEY"

#: The vendor's own alias for its current model. Overridable for a drive
#: against a pinned version.
MODEL = os.environ.get("MODELPASS_LIVE_TYPESAFE_MODEL", "jev-latest")

STATE = (
    "I was charged twice for my subscription this month and I need the extra "
    "charge refunded today. This is the third time I have written about it."
)


def _gate() -> None:
    present = [name for name in _CI_MARKERS if os.environ.get(name)]
    if present:
        pytest.skip(f"live tests never run in CI (found {', '.join(present)})")
    if os.environ.get("SUBPASS_LIVE_TESTS") != "1":
        pytest.skip("live tests are opt-in: set SUBPASS_LIVE_TESTS=1 to run them")
    if not os.environ.get(KEY_VAR):
        pytest.skip(f"this file spends a metered key: set {KEY_VAR} to run it")


@pytest.fixture
def bridge(tmp_path) -> Bridge:
    _gate()
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(
        Connection(
            name="live-typesafe",
            runtime=Runtime.TYPESAFE_API,
            auth_mode=AuthMode.API_KEY,
            credential_ref=CredentialRef.parse(f"env:{KEY_VAR}"),
            model=MODEL,
            # A real ceiling, because this file spends. On this runtime a guard
            # reports on the call that crossed it, so it bounds the file rather
            # than any one request.
            guards=Guards(stop_at_tokens=20000),
        )
    )
    return Bridge(store=store)


def test_one_yes_no_question(bridge):
    """decisions, usage_tokens, api_key_auth -- against the real thing."""
    decision = bridge.decide(
        "live-typesafe",
        STATE,
        {"billing": YesNo("Is this message about billing?")},
        timeout=60,
    )

    assert decision.status is TerminalStatus.OK
    answer = decision["billing"]
    assert isinstance(answer, YesNoAnswer)
    assert 0.0 <= answer.probability <= 1.0
    # Not a judgement of the model: the state is unambiguous on purpose, so a
    # probability under one half means the request did not say what it meant.
    assert answer.probability > 0.5
    assert decision.usage.input_tokens > 0
    assert decision.model, "the endpoint names the model that answered"
    assert decision.receipt.effective_auth_mode is AuthMode.API_KEY


def test_all_three_question_types_in_one_call(bridge):
    """Every answer shape the adapter reads, under the caller's own names."""
    questions = {
        "urgency": Score(
            "How urgent is this message?",
            ["Can wait", "Needs attention this week", "Needs attention today"],
        ),
        "team": Choice(
            "Which team should handle this message?",
            {
                "billing": "Payments, invoices and refunds",
                "technical": "Problems using the product",
                "sales": "Questions about buying or upgrading",
            },
        ),
        "repeat": YesNo(
            "Has the customer contacted us about this before?",
            yes="The message says or implies an earlier contact",
            no="Nothing in the message suggests an earlier contact",
        ),
    }

    decision = bridge.decide("live-typesafe", STATE, questions, timeout=60)

    assert list(decision) == ["urgency", "team", "repeat"]

    team = decision["team"]
    assert isinstance(team, ChoiceAnswer)
    assert team.choice in ("billing", "technical", "sales")
    assert list(team.probabilities) == ["billing", "technical", "sales"]
    assert abs(sum(team.probabilities.values()) - 1.0) < 0.05
    assert 0.0 <= team.confidence <= 1.0
    assert team.choice == "billing"

    urgency = decision["urgency"]
    assert isinstance(urgency, ScoreAnswer)
    assert len(urgency.probabilities) == 3
    assert abs(sum(urgency.probabilities) - 1.0) < 0.05
    assert 0.0 <= urgency.score <= 2.0
    assert 0.0 <= urgency.confidence <= 1.0

    repeat = decision["repeat"]
    assert isinstance(repeat, YesNoAnswer)
    assert 0.0 <= repeat.probability <= 1.0


def test_the_model_list_is_token_free_and_names_the_model(bridge):
    """``GET /v1/models`` under the connection's own key."""
    from modelpass.adapters.base import RunRequest
    from modelpass.preflight import plan_launch

    connection = bridge.connection("live-typesafe")
    adapter = bridge.adapter_for(Runtime.TYPESAFE_API)
    probe = adapter.probe(
        RunRequest(connection=connection, messages=(), plan=plan_launch(connection))
    )
    assert probe is not None and probe.ok, probe and probe.detail
    assert MODEL in probe.models
