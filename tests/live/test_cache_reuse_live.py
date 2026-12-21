"""Every route's cache, against the real vendor (2026-12-21). **Spends allowance, or money.**

A long shared document and a different question each call, judged by what the route
can promise: ``tests/cache_reuse.py`` has the measurement and the two rules, and
``tests/test_cache_reuse.py`` holds the judgement offline. A failure here means a
caller is paying for the same document on every call.

Quarantined like the other live files: marker ``live``, ``SUBPASS_LIVE_TESTS=1``,
never in CI, a temp store and run log. The two subscriptions use the machine's own
logins, with the key variables removed. Each API route also needs its own
``MODELPASS_LIVE_*_API_KEY`` and is skipped without it, so nothing metered runs by
accident.

Run before a release::

    SUBPASS_LIVE_TESTS=1 python -m pytest -m live -s tests/live/test_cache_reuse_live.py
"""

from __future__ import annotations

import os

import pytest

import cache_reuse
from modelpass import programs
from modelpass.bridge import Bridge
from modelpass.connections import Connection, CredentialRef
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import AuthMode

pytestmark = pytest.mark.live

#: Taken before the suite's autouse fixture hides it, as in test_codex_images_live.py.
_REAL_REGISTRY_PACKAGES = programs._registry_packages

_CI_MARKERS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")
_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY")

#: runtime -> the variable that consents to spending, the package, the model.
METERED = {
    Runtime.ANTHROPIC_API: ("MODELPASS_LIVE_ANTHROPIC_API_KEY", "anthropic", "claude-haiku-5-5"),
    Runtime.OPENAI_API: ("MODELPASS_LIVE_OPENAI_API_KEY", "openai", "gpt-4o-mini"),
    Runtime.GOOGLE_API: ("MODELPASS_LIVE_GOOGLE_API_KEY", "google.genai", "gemini-2.5-flash"),
}


def _gate() -> None:
    present = [name for name in _CI_MARKERS if os.environ.get(name)]
    if present:
        pytest.skip(f"live tests never run in CI (found {', '.join(present)})")
    if os.environ.get("SUBPASS_LIVE_TESTS") != "1":
        pytest.skip("live tests are opt-in: set SUBPASS_LIVE_TESTS=1 to run them")


def _bridge(tmp_path, connection: Connection) -> Bridge:
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(connection)
    bridge = Bridge(store=store)
    receipt = bridge.preflight(connection.name)
    if not receipt.ok:
        pytest.skip(f"no usable login or key on this machine: {receipt.problem}")
    return bridge


def _subscription(tmp_path, monkeypatch, runtime: Runtime) -> tuple[Bridge, Connection]:
    _gate()
    for name in _KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(programs, "_registry_packages", _REAL_REGISTRY_PACKAGES)
    connection = Connection(
        name="cache-live",
        runtime=runtime,
        auth_mode=AuthMode.SUBSCRIPTION,
        credential_ref=CredentialRef.native_login(),
    )
    return _bridge(tmp_path, connection), connection


def _judge(result: cache_reuse.Reuse) -> None:
    print("\n" + result.line())
    assert result.ok, f"the shared document was not read back: {result.line()}"


@pytest.mark.parametrize("runtime", cache_reuse.SESSIONS, ids=str)
def test_one_shot_calls_on_a_subscription(tmp_path, monkeypatch, runtime):
    _judge(cache_reuse.one_shot(*_subscription(tmp_path, monkeypatch, runtime)))


@pytest.mark.parametrize("runtime", cache_reuse.SESSIONS, ids=str)
def test_a_conversation_on_a_subscription(tmp_path, monkeypatch, runtime):
    _judge(cache_reuse.session(*_subscription(tmp_path, monkeypatch, runtime)))


@pytest.mark.parametrize("runtime", METERED, ids=str)
def test_one_shot_calls_on_an_api_key(tmp_path, runtime):
    _gate()
    variable, package, model = METERED[runtime]
    if not os.environ.get(variable):
        pytest.skip(f"this route spends a metered key: set {variable} to run it")
    pytest.importorskip(package)
    connection = Connection(
        name="cache-live",
        runtime=runtime,
        auth_mode=AuthMode.API_KEY,
        credential_ref=CredentialRef.parse(f"env:{variable}"),
    )
    _judge(cache_reuse.one_shot(_bridge(tmp_path, connection), connection, model))
