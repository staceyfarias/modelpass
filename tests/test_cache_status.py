"""What a call left in the prompt cache, when it probably goes, and what to show.

No vendor offers a lookup, so every answer here is arithmetic on what a finished
call reported. The errors worth a test are the ones that show green when the cache is
gone: a clock started at the answer instead of the request, a lifetime guessed, a
minimum read as a limit, a request taken for a fact. No test sleeps; the clock is
``modelpass.cache_status.utc_now`` and is replaced.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

import test_adapter_anthropic_api as claude_api
import test_adapter_openai_api as openai_api
import test_cache_lifetime as launch
from modelpass import (
    CacheEstimate,
    CacheOffReason,
    CacheState,
    CacheStatus,
    CacheTtlSource,
    cache_status,
)
from modelpass.adapters.anthropic import AnthropicAdapter, _RequestClock
from modelpass.bridge import Bridge
from modelpass.connections import Connection, CredentialRef, Guards, QuotaAction, QuotaPolicy
from modelpass.preflight import CacheEligibility
from modelpass.runtimes import Runtime
from modelpass.testing import FakeAdapter, FakeSessionAdapter, StallingAdapter
from modelpass.tools import ToolDef
from modelpass.types import (
    AuthMode,
    TerminalEvent,
    TerminalStatus,
    TextDeltaEvent,
    TokenUsage,
    ToolCallEvent,
    UsageEvent,
    UsageScope,
)

T0 = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)
MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
OFF, WARM, UNCERTAIN, EXPIRED = CacheState


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def forward(self, step: timedelta) -> None:
        self.now += step


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> Clock:
    made = Clock()
    monkeypatch.setattr(cache_status, "utc_now", made)
    return made


def seen(*, read=0, five=0, hour=0, split=True, started=None, scope=UsageScope.DELTA):
    return UsageEvent(
        usage=TokenUsage(
            input_tokens=3,
            output_tokens=1,
            cached_input_tokens=read,
            cache_write_tokens=five + hour,
            cache_writes_by_ttl=(("1h", hour), ("5m", five)) if split else None,
        ),
        scope=scope,
        request_started_at=started,
    )


def ending(status: TerminalStatus) -> TerminalEvent:
    return TerminalEvent(status, "", Runtime.ANTHROPIC_SDK, AuthMode.SUBSCRIPTION)


def claude_sub(name="claude-sub", **kwargs) -> Connection:
    return Connection(
        name=name,
        runtime=Runtime.ANTHROPIC_SDK,
        auth_mode=AuthMode.SUBSCRIPTION,
        credential_ref=CredentialRef.native_login(),
        **kwargs,
    )


def bridge_on(store, adapter, *connections) -> Bridge:
    for connection in connections or (claude_sub(),):
        store.add(connection)
    return Bridge(store=store, env={}, adapters={Runtime.ANTHROPIC_SDK: adapter})


def status_of(store, script, **kwargs) -> CacheStatus:
    return bridge_on(store, FakeAdapter(script, **kwargs)).ask("claude-sub", "hi").cache_status


def asked_for(ttl: str | None) -> CacheEligibility:
    return CacheEligibility(system_prompt_chars=9000, ttl=ttl)


def of(*, read=0, writes=None, requested=None, at=T0, trusted=False, off=False) -> CacheStatus:
    """One finished call, without a bridge."""
    return cache_status.observed_cache_status(
        read_tokens=read,
        written_tokens=sum((writes or {}).values()),
        writes_by_ttl=tuple(sorted(writes.items())) if writes else None,
        requested=requested,
        started_at=at,
        wrote_at=at if writes else None,
        request_trusted=trusted,
        turned_off=off,
        first_request_at=at,
        first_read_tokens=read,
    )


# --- one call ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "counts, ttl, length", [({"five": 9}, "5m", 5 * MINUTE), ({"hour": 9}, "1h", HOUR)]
)
def test_a_reported_write_gives_the_lifetime_and_the_expiry(store, counts, ttl, length):
    status = status_of(store, [seen(**counts)])
    assert (status.ttl, status.ttl_source) == (ttl, CacheTtlSource.REPORTED)
    assert (status.started_at, status.expires_at) == (T0, T0 + length)
    assert status.written_tokens == 9
    assert status.ttl_trusted is True
    assert status.expiry_is_minimum is False


def test_the_clock_starts_with_the_request_and_not_with_the_answer(store, clock):
    """A four-minute answer leaves one minute of a five-minute cache."""

    def script(request):
        clock.forward(4 * MINUTE)
        yield TextDeltaEvent("long")
        yield seen(five=9)

    status = status_of(store, script)
    assert status.remaining() == MINUTE
    assert status.state() is WARM
    clock.forward(MINUTE)
    assert status.remaining() == timedelta(0)
    clock.forward(HOUR)
    assert status.remaining() == timedelta(0)
    assert status.state() is EXPIRED


def test_two_lifetimes_written_expire_with_the_shorter(store):
    status = status_of(store, [seen(five=1, hour=900)])
    assert status.ttl == "5m"
    assert status.expires_at == T0 + 5 * MINUTE


def test_an_unknown_lifetime_is_not_guessed(store):
    status = status_of(store, [seen(read=50, split=False)])
    assert status.ttl_source is CacheTtlSource.UNKNOWN
    assert status.started_at == T0
    assert status.expires_at is None
    assert status.remaining() is None


def test_a_pure_read_falls_back_on_what_was_asked_for(store):
    status = status_of(store, [seen(read=50)], cache=asked_for("1h"))
    assert (status.ttl, status.ttl_source) == ("1h", CacheTtlSource.REQUESTED)
    # Asked for and not confirmed, which is neither yes nor no.
    assert status.ttl_as_requested is None
    assert status.ttl_trusted is False


@pytest.mark.parametrize("cache", [asked_for(None), None])
def test_a_lifetime_the_receipt_does_not_claim_is_not_used(store, cache):
    """The program was too old, so the hour the connection states never went out."""
    connection = claude_sub(prompt_cache="1h")
    bridge = bridge_on(store, FakeAdapter([seen(read=50)], cache=cache), connection)
    status = bridge.ask(connection, "hi").cache_status
    assert (status.ttl_requested, status.ttl) == (None, None)


def test_the_vendors_word_beats_ours_and_the_difference_can_be_read(store):
    status = status_of(store, [seen(five=9)], cache=asked_for("1h"))
    assert (status.ttl, status.ttl_requested) == ("5m", "1h")
    assert status.ttl_as_requested is False


def test_an_hour_that_landed_beside_a_short_write_was_still_honoured(store):
    """Server tools write at five minutes whatever was asked for."""
    status = status_of(store, [seen(five=1, hour=9)], cache=asked_for("1h"))
    assert status.ttl_as_requested is True


# --- several requests in one call ------------------------------------------------------


def test_a_tool_loop_is_timed_from_its_last_request(store, clock):
    def script(request):
        yield seen(five=900, started=T0)
        yield ToolCallEvent(name="look_up", arguments={}, id="1")
        clock.forward(3 * MINUTE)
        yield seen(read=900, started=T0 + 3 * MINUTE)
        yield seen(read=900, five=900, scope=UsageScope.RUN_TOTAL)

    status = status_of(store, script)
    assert (status.read_tokens, status.written_tokens) == (900, 900)
    assert status.expires_at == T0 + 8 * MINUTE
    # What the call's own first write let it read later is not what it found.
    assert (status.first_request_at, status.first_read_tokens) == (T0, 0)


def test_a_last_request_that_used_no_cache_does_not_move_the_clock(store, clock):
    def script(request):
        yield seen(five=900, started=T0)
        clock.forward(3 * MINUTE)
        yield seen(started=clock.now)

    assert status_of(store, script).started_at == T0


def test_without_a_request_time_the_run_start_is_used_which_is_early(store, clock):
    def script(request):
        clock.forward(2 * MINUTE)
        yield seen(five=9)
        clock.forward(2 * MINUTE)
        yield seen(read=9)

    assert status_of(store, script).started_at == T0


def test_a_run_total_alone_is_enough(store):
    status = status_of(store, [seen(hour=9, scope=UsageScope.RUN_TOTAL)])
    assert status.expires_at == T0 + HOUR


# --- calls that did not finish ------------------------------------------------------------


def test_a_call_that_failed_before_an_answer_has_no_status(store):
    adapter = FakeAdapter([ending(TerminalStatus.ERROR)])
    events = list(bridge_on(store, adapter).chat(connection="claude-sub", message="hi"))
    assert events[-1].cache_status is None


def test_zeroed_usage_is_no_report(store):
    """What an error result carries on ``anthropic-sdk``. It must not read as a miss."""
    empty = UsageEvent(usage=TokenUsage(), scope=UsageScope.RUN_TOTAL)
    assert status_of(store, [empty]) is None


def test_a_timed_out_run_keeps_what_it_had_seen(store):
    adapter = StallingAdapter(before=[seen(five=9)])
    events = list(
        bridge_on(store, adapter).chat(connection="claude-sub", message="hi", timeout=0.2)
    )
    assert events[-1].status is TerminalStatus.TIMED_OUT
    assert events[-1].cache_status.expires_at == T0 + 5 * MINUTE


def test_a_guard_stop_reports_the_cache_too(store):
    events = list(
        bridge_on(store, FakeAdapter([seen(five=900)])).chat(
            connection="claude-sub", message="hi", stop_at_tokens=100
        )
    )
    assert events[-1].status is TerminalStatus.GUARD_STOP
    assert events[-1].cache_status.written_tokens == 900


def test_a_failover_reports_the_connection_that_answered(store):
    def script(request):
        if request.connection.name == "claude-sub":
            return [seen(hour=9), ending(TerminalStatus.QUOTA_EXHAUSTED)]
        return [seen(five=4)]

    first = claude_sub(
        guards=Guards(on_quota_exhausted=QuotaPolicy(QuotaAction.FAILOVER, "second"))
    )
    bridge = bridge_on(store, FakeAdapter(script), claude_sub("second"), first)
    status = bridge.ask("claude-sub", "hi").cache_status
    assert (status.written_tokens, status.ttl) == (4, "5m")
    assert status.ttl_previous is None


def test_the_async_door_answers_alike(store):
    bridge = bridge_on(store, FakeAdapter([seen(hour=9)]))
    assert (
        asyncio.run(bridge.aask("claude-sub", "hi")).cache_status
        == bridge.ask("claude-sub", "hi").cache_status
    )


# --- the state and its color ---------------------------------------------------------------


def test_the_colors():
    assert [s.color for s in CacheState] == [None, "green", "orange", "red"]


def test_the_buffer_is_half_a_minute_or_a_tenth():
    assert cache_status.state_buffer(5 * MINUTE) == 30 * SECOND
    assert cache_status.state_buffer(HOUR) == 6 * MINUTE


def boundaries(status: CacheStatus, *turns: tuple[timedelta, CacheState]) -> None:
    """Each turn takes effect at its moment, is announced, and is not early."""
    before, first = turns[0]
    assert before == timedelta(0)
    assert status.state(T0) is first
    current, at = first, T0
    for offset, after in turns[1:]:
        moment = T0 + offset
        assert status.next_change_at(at) == moment
        assert status.state(moment - timedelta(microseconds=1)) is current
        assert status.state(moment) is after
        current, at = after, moment
    assert status.next_change_at(at) is None
    assert status.state(T0 + timedelta(days=9)) is current


def test_a_reported_five_minutes():
    boundaries(
        of(writes={"5m": 9}),
        (timedelta(0), WARM),
        (4 * MINUTE + 30 * SECOND, UNCERTAIN),
        (5 * MINUTE + 30 * SECOND, EXPIRED),
    )


def test_a_reported_hour():
    boundaries(
        of(writes={"1h": 9}),
        (timedelta(0), WARM),
        (54 * MINUTE, UNCERTAIN),
        (66 * MINUTE, EXPIRED),
    )


def test_a_lifetime_only_asked_for_on_a_subscription_is_green_for_five_minutes():
    """Nobody confirmed the hour, and five minutes is what it would be otherwise."""
    boundaries(
        of(read=9, requested="1h"),
        (timedelta(0), WARM),
        (4 * MINUTE + 30 * SECOND, UNCERTAIN),
        (66 * MINUTE, EXPIRED),
    )


def test_a_lifetime_we_put_on_the_wire_with_a_key_is_trusted():
    boundaries(
        of(read=9, requested="1h", trusted=True),
        (timedelta(0), WARM),
        (54 * MINUTE, UNCERTAIN),
        (66 * MINUTE, EXPIRED),
    )


def test_an_unknown_lifetime_is_never_green_and_never_red():
    boundaries(of(read=9), (timedelta(0), UNCERTAIN))


def test_a_minimum_that_has_passed_is_not_red():
    status = of(writes={"30m": 9})
    assert status.expiry_is_minimum is True
    boundaries(status, (timedelta(0), WARM), (27 * MINUTE, UNCERTAIN))


@pytest.mark.parametrize("retention", ["in-memory", "24h"])
def test_an_openai_retention_policy_gives_no_expiry(retention):
    """Up to a day is not a day."""
    status = of(read=9, requested=retention, trusted=True)
    assert status.ttl == retention
    assert status.expires_at is None
    boundaries(status, (timedelta(0), UNCERTAIN))


def test_off_says_which_of_two_things_it_means(store):
    unused = status_of(store, [seen()])
    assert (unused.started_at, unused.expires_at, unused.remaining()) == (None, None, None)
    boundaries(unused, (timedelta(0), OFF))
    assert unused.off_reason is CacheOffReason.NOT_USED

    adapter = FakeAdapter([seen()])
    bridge = Bridge(store=store, env={}, adapters={Runtime.ANTHROPIC_SDK: adapter})
    stopped = bridge.ask(bridge.with_prompt_cache("claude-sub", "none"), "hi").cache_status
    assert stopped.state() is OFF
    assert stopped.off_reason is CacheOffReason.TURNED_OFF
    assert of(read=9).off_reason is None


def test_a_carried_lifetime_is_trusted_as_far_as_the_one_it_came_from():
    reported = of(read=9).after(of(writes={"1h": 9}))
    assert reported.state(T0 + 30 * MINUTE) is WARM
    only_asked = of(read=9).after(of(read=9, requested="1h"))
    assert only_asked.ttl_source is CacheTtlSource.CARRIED
    assert only_asked.state(T0 + 30 * MINUTE) is UNCERTAIN


# --- one status after another -----------------------------------------------------------


def test_a_pure_read_takes_the_earlier_lifetime_and_starts_it_again():
    later = T0 + 40 * MINUTE
    status = of(read=9, at=later).after(of(writes={"1h": 9}))
    assert (status.ttl, status.ttl_source) == ("1h", CacheTtlSource.CARRIED)
    assert status.expires_at == later + HOUR


def test_what_was_established_beats_what_is_now_asked_for():
    """Asking for an hour does not lengthen an entry written at five minutes."""
    status = of(read=9, requested="1h").after(of(writes={"5m": 9}))
    assert (status.ttl, status.ttl_as_requested) == ("5m", False)
    assert status.expires_at == T0 + 5 * MINUTE


def test_the_drop_from_an_hour_to_five_minutes_shows():
    """A subscription on usage credits, with nothing asked for either time."""
    first = of(writes={"1h": 9, "5m": 0})
    second = of(read=9, writes={"1h": 0, "5m": 2}).after(first)
    assert (second.ttl, second.ttl_previous, second.ttl_changed) == ("5m", "1h", True)
    assert second.ttl_as_requested is None
    third = of(read=9).after(second)
    assert (third.ttl, third.ttl_changed) == ("5m", False)


def test_a_disagreement_is_carried_with_its_lifetime():
    first = of(writes={"5m": 9}, requested="1h")
    assert of(read=9, requested="1h").after(first).ttl_as_requested is False
    honoured = of(writes={"5m": 1, "1h": 9}, requested="1h")
    assert of(read=9, requested="1h").after(honoured).ttl_as_requested is True


def test_a_call_that_used_no_cache_does_not_lose_the_lifetime_for_the_next():
    missed = of().after(of(writes={"1h": 9}))
    assert missed.expires_at is None
    assert of(read=9).after(missed).ttl == "1h"


def test_nothing_before_changes_nothing():
    status = of(read=9)
    assert status.after(None) is status


def test_a_read_does_not_restart_a_twelve_hour_entry():
    first = of(writes={"12h": 9})
    assert first.expires_at == T0 + 12 * HOUR
    assert of(read=9, at=T0 + HOUR).after(first).expires_at == T0 + 12 * HOUR
    late = T0 + 11 * HOUR + 50 * MINUTE
    assert of(read=9, at=late).after(first).expires_at == late + 30 * MINUTE


# --- how the last estimate turned out ---------------------------------------------------------


def test_a_warm_estimate_that_was_read_held():
    status = of(read=9, at=T0 + 2 * MINUTE).after(of(writes={"5m": 9}))
    assert status.previous_estimate is CacheEstimate.HELD


def test_a_warm_estimate_that_was_not_read_is_reported_as_that_and_no_more():
    """The prompt may have changed. Nothing says that the cache had expired."""
    for new in (of(writes={"5m": 9}, at=T0 + 2 * MINUTE), of(at=T0 + 2 * MINUTE)):
        outcome = new.after(of(writes={"5m": 9})).previous_estimate
        assert outcome is CacheEstimate.EXPECTED_HIT_GOT_NONE


def test_reading_its_own_first_write_does_not_make_the_estimate_hold(store, clock):
    before = of(writes={"5m": 9})
    clock.forward(MINUTE)
    status = status_of(
        store, [seen(five=9, started=clock.now), seen(read=9, started=clock.now)]
    )
    assert status.read_tokens == 9
    assert status.after(before).previous_estimate is CacheEstimate.EXPECTED_HIT_GOT_NONE


@pytest.mark.parametrize("late", [4 * MINUTE + 30 * SECOND, 9 * MINUTE])
def test_an_estimate_that_did_not_say_warm_has_nothing_to_hold(late):
    assert of(at=T0 + late).after(of(writes={"5m": 9})).previous_estimate is None


def test_turning_the_cache_off_is_not_a_miss():
    assert of(off=True).after(of(writes={"1h": 9})).previous_estimate is None


# --- sessions ----------------------------------------------------------------------------------


def session_on(store, adapter):
    return bridge_on(store, adapter).new_chat(connection="claude-sub", system_prompt="s")


def test_a_session_carries_the_lifetime_from_turn_to_turn(store, clock):
    adapter = FakeSessionAdapter([seen(hour=900)])
    with session_on(store, adapter) as session:
        assert session.cache_status is None
        list(session.send("one"))
        assert session.cache_status.expires_at == T0 + HOUR

        clock.forward(50 * MINUTE)
        adapter.script = [seen(read=900)]
        terminal = list(session.send("two"))[-1]
        assert terminal.cache_status == session.cache_status
        assert session.cache_status.ttl_source is CacheTtlSource.CARRIED
        assert session.cache_status.previous_estimate is CacheEstimate.HELD
        assert session.cache_status.remaining() == HOUR
        # This turn's tokens, not the session's.
        assert session.cache_status.written_tokens == 0


@pytest.mark.parametrize("ended", [TerminalStatus.ERROR, TerminalStatus.CANCELLED])
def test_a_turn_that_confirmed_nothing_leaves_the_last_status(store, clock, ended):
    """It may well have used the cache. Nobody said so, so nothing turns green."""
    adapter = FakeSessionAdapter([seen(five=900)])
    with session_on(store, adapter) as session:
        list(session.send("one"))
        before = session.cache_status
        clock.forward(10 * MINUTE)
        adapter.script = [TextDeltaEvent("x"), ending(ended)]
        assert list(session.send("two"))[-1].cache_status is None
        assert session.cache_status == before
        assert session.cache_status.state() is EXPIRED


def test_an_abandoned_turn_still_counts_what_it_saw(store, clock):
    adapter = FakeSessionAdapter([seen(hour=900)])
    with session_on(store, adapter) as session:
        list(session.send("one"))
        clock.forward(MINUTE)
        adapter.script = [seen(read=900), TextDeltaEvent("x"), TextDeltaEvent("y")]
        turn = session.send("two")
        for event in turn:
            if isinstance(event, TextDeltaEvent):
                break
        turn.close()
        assert session.cache_status.expires_at == T0 + MINUTE + HOUR


def test_the_async_turn_carries_it_too(store, clock):
    adapter = FakeSessionAdapter([seen(five=900)])

    async def turns(session):
        async for _ in session.asend("one"):
            pass
        clock.forward(MINUTE)
        adapter.script = [seen(read=900)]
        async for _ in session.asend("two"):
            pass

    with session_on(store, adapter) as session:
        asyncio.run(turns(session))
        assert session.cache_status.ttl_source is CacheTtlSource.CARRIED
        assert session.cache_status.expires_at == T0 + 6 * MINUTE


# --- the adapters' own clocks -----------------------------------------------------------------


@pytest.mark.parametrize("module", [claude_api, openai_api])
def test_the_api_runtimes_stamp_every_request_of_a_tool_loop(module, clock):
    def handler(arguments):
        clock.forward(2 * MINUTE)
        return "found"

    tool = ToolDef(name="look_up", description="d", handler=handler)
    rounds = [module.tool_round("c1", "look_up", {}), module.text_round("done")]
    events = module.drive(
        replace(module.run_request(), tools=(tool,)), module.Factory(rounds)
    )
    started = [e.request_started_at for e in events if isinstance(e, UsageEvent)]
    assert started == [T0, T0 + 2 * MINUTE]


def _message(name, **fields):
    return type(name, (), fields)()


def test_claude_codes_clock_moves_on_a_tool_result_and_on_nothing_else(clock):
    """One reply is several messages, and all of them answer one request."""
    timer = _RequestClock()
    clock.forward(MINUTE)
    timer.saw(_message("AssistantMessage"))
    assert timer.started_at == T0
    timer.saw(_message("UserMessage"))
    assert timer.started_at == T0 + MINUTE


def test_claude_codes_clock_stops_once_messages_are_read_late(clock):
    timer = _RequestClock()
    timer.hold()
    clock.forward(MINUTE)
    timer.saw(_message("UserMessage"))
    assert timer.started_at == T0


@pytest.fixture
def scripted_claude(monkeypatch, clock):
    """The real adapter on a scripted SDK: a reply in pieces, a tool, a second reply."""

    def raw(read, hour):
        return {
            "input_tokens": 2,
            "output_tokens": 1,
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": hour,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": hour,
            },
        }

    def reply(text, usage, message_id):
        return _message(
            "AssistantMessage",
            content=[_message("TextBlock", text=text)],
            usage=usage,
            message_id=message_id,
            error=None,
        )

    result = _message("ToolResultBlock", tool_use_id="a", content="found", is_error=False)

    class Client(launch.Client):
        async def receive_response(self):
            clock.forward(MINUTE)
            yield reply("a", raw(0, 900), "m1")
            yield reply("b", raw(0, 900), "m1")
            clock.forward(3 * MINUTE)
            yield _message("UserMessage", content=[result])
            clock.forward(MINUTE)
            yield reply("c", raw(900, 40), "m2")
            yield launch.ResultMessage(usage=raw(900, 940))

    class Sdk(launch.Sdk):
        def ClaudeSDKClient(self, options):
            return Client(options)

    sdk = Sdk()
    monkeypatch.setattr(AnthropicAdapter, "is_available", classmethod(lambda cls: True))
    monkeypatch.setattr(AnthropicAdapter, "_sdk", staticmethod(lambda: sdk))
    monkeypatch.setattr(
        AnthropicAdapter, "_cli_status", staticmethod(lambda _s: ("/usr/bin/claude", None))
    )
    return AnthropicAdapter(
        claude_version=lambda binary, env: launch.NEW,
        auth_status=lambda binary, env: {"loggedIn": True, "subscriptionType": "max"},
    )


def test_a_claude_subscription_end_to_end(store, scripted_claude):
    """The tool result came back at 14:04, so the second request started then."""
    bridge = bridge_on(store, scripted_claude)
    status = bridge.ask(bridge.with_prompt_cache("claude-sub", "1h"), "hi").cache_status
    assert (status.read_tokens, status.written_tokens) == (900, 940)
    assert (status.ttl, status.ttl_source) == ("1h", CacheTtlSource.REPORTED)
    assert status.ttl_as_requested is True
    assert status.first_request_at == T0
    assert status.started_at == T0 + 4 * MINUTE
    assert status.expires_at == T0 + 4 * MINUTE + HOUR


def test_a_claude_session_end_to_end(store, scripted_claude):
    bridge = bridge_on(store, scripted_claude)
    with bridge.new_chat(connection="claude-sub") as session:
        list(session.send("hi"))
        assert session.cache_status.ttl_requested == "1h"
        assert session.cache_status.started_at == T0 + 4 * MINUTE


# --- the value --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status",
    [
        CacheStatus(),
        of(off=True),
        of(writes={"5m": 1, "1h": 9}, requested="1h"),
        of(read=9, requested="1h").after(of(writes={"5m": 9})),
    ],
)
def test_it_goes_to_json_and_back(status):
    data = json.loads(json.dumps(status.to_dict()))
    assert CacheStatus.from_dict(data) == status
    assert hash(status) == hash(CacheStatus.from_dict(data))


def test_the_written_state_is_of_the_moment_it_was_written(clock):
    status = of(writes={"5m": 9})
    first = status.to_dict()
    assert (first["state"], first["color"], first["state_at"]) == (
        "warm",
        "green",
        T0.isoformat(),
    )
    assert first["next_change_at"] == (T0 + 4 * MINUTE + 30 * SECOND).isoformat()
    clock.forward(6 * MINUTE)
    later = status.to_dict()
    assert (later["state"], later["color"], later["next_change_at"]) == ("expired", "red", None)
    assert later["expires_at"] == first["expires_at"]
    # A kept one is worked out again and not believed.
    assert CacheStatus.from_dict(first).state() is EXPIRED


def test_the_events_that_carry_it_still_serialise(store):
    events = list(
        bridge_on(store, FakeAdapter([seen(hour=9, started=T0)])).chat(
            connection="claude-sub", message="hi"
        )
    )
    wire = json.loads(json.dumps([e.to_dict() for e in events]))
    assert wire[1]["request_started_at"] == T0.isoformat()
    assert wire[-1]["cache_status"]["expires_at"] == (T0 + HOUR).isoformat()
