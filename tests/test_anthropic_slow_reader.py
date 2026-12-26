"""A stateless Claude run whose reader is slower than the model (2026-12-26).

The run's events are bounded so that a fast answer cannot fill memory ahead of a
slow reader. The bound used to be a full queue, and the thread blocked on it is the
one that runs the SDK's loop -- so an interrupt or a disconnect sent to that loop
could not run. A caller who stopped reading a long answer early waited 40 seconds
and left the run, and its child process, alive.

Two promises: a run that is being stopped is stopped promptly however much is
unread, and a run that is not is still held back.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from modelpass.bridge import Bridge
from modelpass.runtimes import Runtime
from modelpass.types import TerminalEvent, TerminalStatus
from test_concurrent_runs import (
    GatedSdk,
    OfflineAnthropicAdapter,
    ResultMessage,
    SystemMessage,
)
from test_concurrent_runs import claude_sub as claude_sub

FLOOD = 2000


class FloodClient:
    """Sends :data:`FLOOD` messages as fast as they are taken, then waits."""

    def __init__(self, options) -> None:
        self.sent = 0
        self.interrupts = 0
        self.disconnected = threading.Event()
        self._stop = False

    async def connect(self, prompt) -> None:
        pass

    async def receive_response(self):
        while self.sent < FLOOD and not self._stop:
            self.sent += 1
            yield SystemMessage(subtype="init")
            await asyncio.sleep(0)
        while not self._stop:
            await asyncio.sleep(0.005)
        yield ResultMessage(
            terminal_reason="aborted_streaming", usage={"input_tokens": 7, "output_tokens": 3}
        )

    async def interrupt(self) -> None:
        self.interrupts += 1
        self._stop = True

    async def disconnect(self) -> None:
        self._stop = True
        self.disconnected.set()


@pytest.fixture
def flooded(store, claude_sub):
    clients: list[FloodClient] = []

    class Sdk(GatedSdk):
        def ClaudeSDKClient(self, options):
            clients.append(FloodClient(options))
            return clients[-1]

    store.add(claude_sub)
    adapter = OfflineAnthropicAdapter(Sdk())
    bridge = Bridge(store=store, adapters={Runtime.ANTHROPIC_SDK: adapter}, env={})
    return bridge, clients


def settled(client: FloodClient) -> int:
    """How many messages the run has taken once it stops taking more."""
    before = -1
    while client.sent != before:
        before = client.sent
        time.sleep(0.3)
    return before


def first_event(stream):
    next(stream)  # the receipt
    return next(stream)


def test_closing_a_run_with_much_unread_ends_it_promptly(flooded):
    bridge, clients = flooded
    stream = bridge.chat(connection="claude-sub", message="hi")
    first_event(stream)
    settled(clients[0])

    started = time.monotonic()
    stream.close()

    assert time.monotonic() - started < 3
    assert clients[0].interrupts == 1
    assert clients[0].disconnected.wait(1), "the child is told to go"


def test_closing_an_async_run_with_much_unread_ends_it_promptly(flooded):
    bridge, clients = flooded

    async def go() -> float:
        stream = bridge.achat(connection="claude-sub", message="hi")
        await anext(stream)
        await anext(stream)
        await asyncio.to_thread(settled, clients[0])
        started = time.monotonic()
        await stream.aclose()
        return time.monotonic() - started

    assert asyncio.run(go()) < 3
    assert clients[0].disconnected.wait(1)


def test_a_bound_holds_when_the_reader_was_busy(flooded):
    bridge, clients = flooded
    started = time.monotonic()
    stream = bridge.chat(connection="claude-sub", message="hi", timeout=1)
    first_event(stream)
    time.sleep(1.5)  # rendering, a slow disk, a network write
    last = list(stream)[-1]

    assert isinstance(last, TerminalEvent)
    assert last.status is TerminalStatus.TIMED_OUT
    assert time.monotonic() - started < 5
    assert clients[0].disconnected.wait(1)


def test_a_slow_reader_still_holds_the_run_back(flooded):
    """What the bound is for: memory does not grow with the length of the answer."""
    bridge, clients = flooded
    stream = bridge.chat(connection="claude-sub", message="hi")
    first_event(stream)

    assert settled(clients[0]) <= 300
    stream.close()


def test_nothing_is_lost_when_a_slow_reader_reads_to_the_end(flooded):
    bridge, clients = flooded
    stream = bridge.chat(connection="claude-sub", message="hi")
    first_event(stream)
    settled(clients[0])
    vendor = 1
    for event in stream:
        vendor += event.type == "vendor_event"
        if vendor == FLOOD:
            break
    stream.close()

    assert vendor == FLOOD


def test_a_cancel_read_to_the_end_keeps_the_usage(claude_sub, flooded):
    """Stopping the adapter's stream does not drop what the run says it spent."""
    _, clients = flooded

    class Sdk(GatedSdk):
        def ClaudeSDKClient(self, options):
            clients.append(FloodClient(options))
            return clients[-1]

    from test_async_cancel import request_for

    stream = OfflineAnthropicAdapter(Sdk()).run(request_for(claude_sub))
    next(stream)
    settled(clients[0])
    stream.cancel()
    events = list(stream)

    assert [e.usage.total_tokens for e in events if e.type == "usage"] == [10]
    assert events[-1].status is TerminalStatus.CANCELLED
