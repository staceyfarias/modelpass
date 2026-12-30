"""How long a Claude subscription keeps a prompt cached: asked for, passed on, disclosed.

Claude Code reads its cache lifetime from the environment when it starts, so the
whole of this feature is one launch: which variables go in, which inherited ones
would undo them, and whether the receipt claims only what the program was told.
Nothing here spawns anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from modelpass.adapters.anthropic import AnthropicAdapter, cache_env_conflicts
from modelpass.adapters.base import RunRequest, SessionRequest
from modelpass.bridge import Bridge
from modelpass.connections import (
    Connection,
    CredentialRef,
    Guards,
    QuotaAction,
    QuotaPolicy,
)
from modelpass.errors import InvalidConnection
from modelpass.preflight import plan_launch
from modelpass.prompt_cache import PromptCacheDisposition, plan_prompt_cache
from modelpass.runtimes import Runtime
from modelpass.testing import FakeAdapter
from modelpass.types import AuthMode, Message, Role, SessionKind, TerminalEvent, TerminalStatus

TTL = "CLAUDE_CODE_PROMPT_CACHE_TTL"
OFF = "DISABLE_PROMPT_CACHING"
FORCE = "FORCE_PROMPT_CACHING_5M"
NEW, OLD = "2.1.321 (Claude Code)", "2.1.236 (Claude Code)"


@dataclass
class ResultMessage:
    subtype: str = "success"
    is_error: bool = False
    session_id: str = "s1"
    usage: dict[str, Any] = field(default_factory=dict)


class Client:
    def __init__(self, options):
        self.options = options

    async def connect(self, prompt=None):
        pass

    async def query(self, prompt, session_id="default"):
        pass

    async def receive_response(self):
        yield ResultMessage()

    async def disconnect(self):
        pass

    async def interrupt(self):
        pass


class Sdk:
    def __init__(self):
        self.launches: list[dict[str, Any]] = []

    def ClaudeAgentOptions(self, **kwargs):
        self.launches.append(kwargs)
        return kwargs

    def ClaudeSDKClient(self, options):
        return Client(options)


@pytest.fixture(autouse=True)
def no_ambient_cache_variables(monkeypatch):
    import os

    for name in list(os.environ):
        if "PROMPT_CACH" in name:
            monkeypatch.delenv(name)


@pytest.fixture
def adapter(monkeypatch):
    def make(version: str | None = NEW):
        sdk = Sdk()
        built = AnthropicAdapter(
            claude_version=lambda binary, env: version,
            auth_status=lambda binary, env: {"loggedIn": True, "subscriptionType": "max"},
        )
        monkeypatch.setattr(AnthropicAdapter, "is_available", classmethod(lambda cls: True))
        monkeypatch.setattr(AnthropicAdapter, "_sdk", staticmethod(lambda: sdk))
        monkeypatch.setattr(
            AnthropicAdapter, "_cli_status", staticmethod(lambda _s: ("/usr/bin/claude", None))
        )
        return built, sdk

    return make


def claude_sub(**kwargs) -> Connection:
    return Connection(
        name="claude-sub",
        runtime=Runtime.ANTHROPIC_SDK,
        auth_mode=AuthMode.SUBSCRIPTION,
        credential_ref=CredentialRef.native_login(),
        **kwargs,
    )


def codex(**kwargs) -> Connection:
    return Connection(
        name="codex-sub",
        runtime=Runtime.OPENAI_SDK,
        auth_mode=AuthMode.SUBSCRIPTION,
        credential_ref=CredentialRef.native_login(),
        **kwargs,
    )


def run_of(connection, **kwargs) -> RunRequest:
    return RunRequest(
        connection=connection,
        messages=(Message(Role.SYSTEM, "x" * 9000), Message(Role.USER, "hi")),
        plan=plan_launch(connection, {}),
        **kwargs,
    )


def session_of(connection, **kwargs) -> SessionRequest:
    return SessionRequest(
        connection=connection,
        plan=plan_launch(connection, {}),
        kind=SessionKind.CHAT,
        project_folder=".",
        system_prompt="x" * 9000,
        **kwargs,
    )


def run_env(built, sdk, request) -> dict[str, str]:
    list(built.run(request))
    return sdk.launches[-1]["env"]


def session_env(built, request) -> dict[str, str]:
    return built.open_session(request)._options_kwargs["env"]


def cache_names(env) -> dict[str, str]:
    return {k: v for k, v in env.items() if "PROMPT_CACH" in k}


# --- what is accepted ---------------------------------------------------------------


@pytest.mark.parametrize("ttl", ["5m", "1h"])
def test_a_subscription_takes_both_claude_lifetimes(ttl):
    assert claude_sub(prompt_cache=ttl).prompt_cache == ttl
    plan = plan_prompt_cache("default", Runtime.ANTHROPIC_SDK, name="c", time=ttl)
    assert plan.ttl == ttl
    # Still a cache nobody has to ask for, so the disposition did not move.
    assert plan.disposition is PromptCacheDisposition.AUTOMATIC


def test_a_lifetime_no_claude_program_takes_is_refused():
    with pytest.raises(InvalidConnection, match="must be one of: '5m', '1h'"):
        claude_sub(prompt_cache="24h")


def test_a_subscription_can_turn_its_cache_off_and_codex_cannot():
    assert plan_prompt_cache("none", Runtime.ANTHROPIC_SDK, name="c").off
    with pytest.raises(InvalidConnection, match="offers no way to stop it"):
        codex(prompt_cache="none")
    with pytest.raises(InvalidConnection, match="accepts only"):
        codex(prompt_cache="1h")


def test_the_note_does_not_say_there_is_no_way_to_stop_it():
    note = plan_prompt_cache("default", Runtime.ANTHROPIC_SDK, name="c").note
    assert "no lever" not in note


# --- what the program is started with -------------------------------------------------


@pytest.mark.parametrize("ttl", ["5m", "1h"])
@pytest.mark.parametrize("stated", ["prompt_cache", "prompt_cache_time"])
def test_a_stated_lifetime_reaches_a_run_and_a_session(adapter, ttl, stated):
    built, sdk = adapter()
    connection = claude_sub(**{stated: ttl})
    assert cache_names(run_env(built, sdk, run_of(connection))) == {TTL: ttl}
    assert cache_names(session_env(built, session_of(connection))) == {TTL: ttl}


def test_none_turns_the_cache_off_and_pins_nothing(adapter):
    built, sdk = adapter()
    connection = claude_sub(prompt_cache="none")
    assert cache_names(run_env(built, sdk, run_of(connection))) == {OFF: "1"}
    assert cache_names(session_env(built, session_of(connection))) == {OFF: "1"}


@pytest.mark.parametrize("stated", [{}, {"prompt_cache": "default"}, {"prompt_cache": "custom"}])
def test_with_no_lifetime_stated_launches_are_what_they_were(adapter, stated):
    built, sdk = adapter()
    connection = claude_sub(**stated)
    assert cache_names(run_env(built, sdk, run_of(connection))) == {}
    assert cache_names(session_env(built, session_of(connection))) == {TTL: "1h"}


def test_auto_asks_for_the_vendors_own_so_a_session_pins_nothing(adapter):
    built, _ = adapter()
    request = session_of(claude_sub(prompt_cache_time="auto"))
    assert cache_names(session_env(built, request)) == {}
    line = built.cache_eligibility(request)
    assert line.ttl is None
    assert "modelpass pins none" in line.ttl_detail


def test_a_run_with_nothing_stated_does_not_probe_the_program(adapter):
    built, _ = adapter()
    built._claude_version = lambda binary, env: pytest.fail("probed")
    list(built.run(run_of(claude_sub())))


def test_a_callers_own_env_option_cannot_replace_the_stated_lifetime(adapter):
    built, sdk = adapter()
    options = {"env": {TTL: "1h", FORCE: "1", "OTHER": "kept"}}
    env = run_env(built, sdk, run_of(claude_sub(prompt_cache="5m"), options=options))
    assert env[TTL] == "5m"
    assert env["OTHER"] == "kept"
    env = session_env(built, session_of(claude_sub(prompt_cache="1h"), options=options))
    assert cache_names(env) == {TTL: "1h", FORCE: ""}


# --- a program too old to read it --------------------------------------------------


@pytest.mark.parametrize("version", [OLD, None])
@pytest.mark.parametrize("shape", [run_of, session_of])
def test_an_old_program_is_told_nothing_and_the_receipt_says_so(adapter, version, shape):
    built, sdk = adapter(version)
    request = shape(claude_sub(prompt_cache="1h"))
    env = (
        run_env(built, sdk, request)
        if shape is run_of
        else session_env(built, request)
    )
    assert cache_names(env) == {}
    line = built.cache_eligibility(request)
    assert line.ttl is None
    assert "The 1h this connection asks for was not applied" in line.ttl_detail


def test_the_off_switch_does_not_need_the_new_program(adapter):
    built, sdk = adapter(OLD)
    env = run_env(built, sdk, run_of(claude_sub(prompt_cache="none")))
    assert env[OFF] == "1"


# --- variables that were already there -------------------------------------------------


@pytest.mark.parametrize(
    "environment, ttl, expected",
    [
        ({FORCE: "1"}, "1h", (FORCE,)),
        ({FORCE: "1"}, "5m", ()),
        ({FORCE: "0", OFF: ""}, "1h", ()),
        ({OFF: "true"}, "5m", (OFF,)),
        ({f"{OFF}_HAIKU": "1"}, "5m", (f"{OFF}_HAIKU",)),
        # Outranked by the variable modelpass sets, so nothing to undo.
        ({"ENABLE_PROMPT_CACHING_1H": "1"}, "5m", ()),
    ],
)
def test_which_inherited_variables_would_beat_a_lifetime(environment, ttl, expected):
    assert cache_env_conflicts([environment], ttl) == expected


@pytest.mark.parametrize("shape", [run_of, session_of])
def test_a_stated_lifetime_beats_an_inherited_variable_and_says_so(adapter, monkeypatch, shape):
    monkeypatch.setenv(FORCE, "1")
    monkeypatch.setenv(OFF, "1")
    built, sdk = adapter()
    request = shape(claude_sub(prompt_cache="1h"))
    env = run_env(built, sdk, request) if shape is run_of else session_env(built, request)
    assert cache_names(env) == {TTL: "1h", FORCE: "", OFF: ""}
    line = built.cache_eligibility(request)
    assert line.ttl == "1h"
    assert f"{OFF}, {FORCE} in the environment would override it" in line.ttl_detail


def test_an_unstated_session_no_longer_claims_an_hour_it_will_not_get(adapter, monkeypatch):
    """The launch is unchanged: somebody set the variable and nobody asked otherwise."""
    monkeypatch.setenv(FORCE, "1")
    built, _ = adapter()
    request = session_of(claude_sub())
    assert cache_names(session_env(built, request)) == {TTL: "1h"}
    line = built.cache_eligibility(request)
    assert line.ttl is None
    assert FORCE in line.ttl_detail


# --- the receipt -----------------------------------------------------------------------


@pytest.mark.parametrize("shape", [run_of, session_of])
def test_the_receipt_line_names_the_lifetime_or_says_off(adapter, shape):
    built, _ = adapter()
    line = built.cache_eligibility(shape(claude_sub(prompt_cache="5m")))
    assert line.ttl == "5m"
    assert line.off is False
    assert "TTL 5m" in line.clause
    off = built.cache_eligibility(shape(claude_sub(prompt_cache="none")))
    assert off.off is True
    assert off.ttl is None
    assert off.clause == "cache: off"
    assert "prompt caching is off" in off.note
    assert off.to_dict()["off"] is True


# --- choosing per call ------------------------------------------------------------------


@pytest.fixture
def bridge(store):
    store.add(claude_sub(prompt_cache_turns=True))
    return Bridge(store=store, env={})


@pytest.mark.parametrize("ttl", ["5m", "1h", "auto"])
def test_with_prompt_cache_sets_a_lifetime_and_saves_nothing(bridge, ttl):
    picked = bridge.with_prompt_cache("claude-sub", ttl)
    assert (picked.prompt_cache, picked.prompt_cache_time) == ("default", ttl)
    assert picked.prompt_cache_turns is True
    assert bridge.connection("claude-sub").prompt_cache is None


def test_with_prompt_cache_clears_what_would_contradict_the_mode(bridge):
    hour = bridge.with_prompt_cache("claude-sub", "1h")
    for mode in ("none", "custom"):
        picked = bridge.with_prompt_cache(hour, mode)
        assert picked.prompt_cache == mode
        assert picked.prompt_cache_time is None
        assert picked.prompt_cache_turns is None
    assert bridge.with_prompt_cache(hour, "default").prompt_cache_time is None


def test_a_lifetime_keeps_the_custom_mode(bridge):
    custom = bridge.with_prompt_cache("claude-sub", "custom")
    picked = bridge.with_prompt_cache(custom, "1h")
    assert (picked.prompt_cache, picked.prompt_cache_time) == ("custom", "1h")


def test_a_lifetime_replaces_none_and_none_states_nothing(bridge):
    off = bridge.with_prompt_cache("claude-sub", "none")
    assert bridge.with_prompt_cache(off, "5m").prompt_cache == "default"
    silent = bridge.with_prompt_cache(off, None)
    assert (silent.prompt_cache, silent.prompt_cache_time) == (None, None)


def test_with_prompt_cache_refuses_what_the_file_would(bridge):
    with pytest.raises(InvalidConnection, match="must be one of"):
        bridge.with_prompt_cache("claude-sub", "24h")
    with pytest.raises(InvalidConnection):
        bridge.with_prompt_cache(codex(), "none")
    with pytest.raises(ValueError, match="not a group"):
        bridge.with_prompt_cache("group:fast", "1h")


def test_the_choice_reaches_the_program_through_ask(adapter, store):
    built, sdk = adapter()
    store.add(claude_sub())
    bridge = Bridge(store=store, env={}, adapters={Runtime.ANTHROPIC_SDK: built})
    for ttl in ("1h", "5m"):
        answer = bridge.ask(bridge.with_prompt_cache("claude-sub", ttl), "hi")
        assert sdk.launches[-1]["env"][TTL] == ttl
        assert answer.receipt.cache.ttl == ttl
    bridge.ask("claude-sub", "hi")
    assert TTL not in sdk.launches[-1]["env"]


def test_a_failover_target_keeps_its_own_setting(store):
    second = replace(claude_sub(prompt_cache="5m"), name="second")
    first = claude_sub(
        prompt_cache="1h",
        guards=Guards(on_quota_exhausted=QuotaPolicy(QuotaAction.FAILOVER, "second")),
    )
    fake = FakeAdapter(
        lambda request: [
            TerminalEvent(
                TerminalStatus.QUOTA_EXHAUSTED
                if request.connection.name == "claude-sub"
                else TerminalStatus.OK,
                request.connection.name,
                request.connection.runtime,
                request.connection.auth_mode,
            )
        ]
    )
    store.add(second)
    store.add(first)
    bridge = Bridge(store=store, env={}, adapters={Runtime.ANTHROPIC_SDK: fake})
    list(bridge.chat(connection="claude-sub", message="hi"))
    assert [r.connection.prompt_cache for r in fake.requests] == ["1h", "5m"]
