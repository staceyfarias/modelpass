"""Live drive of ``Bridge.decide`` on ``openai-api``. **Spends real money**, though little.

Two calls against OpenAI's real Decisions API, and they are the things a fake
client cannot answer:

1. one yes/no question -- the endpoint really accepts the request modelpass
   sends through the SDK's generic ``post``, the key really authenticates, and
   usage really comes back;
2. one call mixing all three question types over a JSON-object state -- every
   answer really arrives in the shape
   ``modelpass.adapters.openai_decisions.read_answers`` reads, in question
   order, echoing the caller's names, and ``input_json`` is really accepted.

Everything else about this path is pinned by ``tests/test_decisions_openai.py``,
which runs by default.

Quarantined the same way the other live files are:

* marked ``live``, which ``addopts`` deselects by default;
* additionally gated on ``SUBPASS_LIVE_TESTS=1``;
* refused outright when a CI environment is detected;
* gated on ``MODELPASS_LIVE_OPENAI_API_KEY`` -- the same variable
  ``tests/live/test_openai_api_live.py`` wants, a name of its own so that an
  ambient ``OPENAI_API_KEY`` is never enough to start spending.

It uses a temp connection store, never the user's ``~/.modelpass``. At the price
read on 2026-12-15 ($0.10 per million uncached input tokens, output not
charged) the whole file costs a small fraction of a cent.

Run with::

    SUBPASS_LIVE_TESTS=1 MODELPASS_LIVE_OPENAI_API_KEY=sk-... \\
        python -m pytest -m live tests/live/test_openai_decisions_live.py

**What a green run moves.** No cell: ``decisions`` on ``openai-api`` reads
``supported`` already. A green run is the live half of its evidence, and its
note records the first one (2026-12-15, answered by gpt-6-luna). It says nothing
about whether the answers are *right* for a given workload.
"""

from __future__ import annotations

import os

import pytest

from modelpass.bridge import Bridge
from modelpass.connections import Connection, CredentialRef, Guards
from modelpass.decisions import (
    Choice,
    ChoiceAnswer,
    RefusedAnswer,
    Score,
    ScoreAnswer,
    YesNo,
    YesNoAnswer,
)
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import AuthMode, TerminalStatus

pytestmark = pytest.mark.live

#: Environment variables that mean "this is CI". Live tests must never run there.
_CI_MARKERS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")

#: The key this file spends, under a name the SDK does not discover by itself.
KEY_VAR = "MODELPASS_LIVE_OPENAI_API_KEY"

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
    pytest.importorskip("openai")


@pytest.fixture
def bridge(tmp_path) -> Bridge:
    _gate()
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(
        Connection(
            name="live-openai",
            runtime=Runtime.OPENAI_API,
            auth_mode=AuthMode.API_KEY,
            credential_ref=CredentialRef.parse(f"env:{KEY_VAR}"),
            # No model: a decision runs on the runtime's decision model.
            guards=Guards(stop_at_tokens=20000),
        )
    )
    return Bridge(store=store)


def test_one_yes_no_question(bridge):
    """The request shape, the key and the usage -- against the real thing."""
    decision = bridge.decide(
        "live-openai",
        STATE,
        {"billing": YesNo("Is this message about billing?")},
        timeout=60,
    )

    assert decision.status is TerminalStatus.OK
    answer = decision["billing"]
    assert isinstance(answer, YesNoAnswer), answer
    assert 0.0 <= answer.probability <= 1.0
    # Not a judgement of the model: the state is unambiguous on purpose.
    assert answer.probability > 0.5
    assert decision.usage.total_tokens > 0
    assert decision.model, "the endpoint names the model that answered"
    assert decision.receipt.effective_auth_mode is AuthMode.API_KEY


def test_all_three_question_types_over_a_json_state(bridge):
    """Every answer shape the adapter reads, and ``input_json`` for the state."""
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

    decision = bridge.decide(
        "live-openai", {"channel": "email", "message": STATE}, questions, timeout=60
    )

    assert list(decision) == ["urgency", "team", "repeat"]
    assert not any(isinstance(answer, RefusedAnswer) for answer in decision.answers.values())

    team = decision["team"]
    assert isinstance(team, ChoiceAnswer)
    assert list(team.probabilities) == ["billing", "technical", "sales"]
    assert abs(sum(team.probabilities.values()) - 1.0) < 0.05
    assert 0.0 <= team.confidence <= 1.0
    assert team.choice == "billing"

    urgency = decision["urgency"]
    assert isinstance(urgency, ScoreAnswer)
    assert len(urgency.probabilities) == 3
    assert abs(sum(urgency.probabilities) - 1.0) < 0.05
    assert 0.0 <= urgency.score <= 2.0

    repeat = decision["repeat"]
    assert isinstance(repeat, YesNoAnswer)
    assert 0.0 <= repeat.probability <= 1.0
