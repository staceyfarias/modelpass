"""Does a vendor really read a shared document back from its cache? (2026-12-21)

One measurement for every route: a long document that does not change, and a
different question on each call. The offline suite pins what modelpass sends and
how it reads the usage; only a real vendor can say whether the second call paid for
the document again. Before this, a shared document on the Claude subscription was
written to the cache on every call and read on none, for months, and nothing failed.

What a route can promise differs, so each is judged by its own rule:

* **every** -- each call after the first reads most of its input from the cache.
  Claude, where modelpass says where the cached part ends, and any session, where
  the runtime keeps the conversation.
* **eventually** -- one call within a handful does. OpenAI and Google cache by
  themselves and route each call where they like, so a miss is normal and a run of
  nothing but misses is not.
* **watched** -- reported, never failed. One-shot calls on the ChatGPT subscription:
  on 2026-12-21 one run hit on its third call, one on its sixth, and others on none
  of four and none of eight. Nothing is promised there, and a check that is red at
  random is a check nobody reads. A conversation on the same login is ``every``.

Run it on your own connections::

    python tests/cache_reuse.py                     # every subscription you have
    python tests/cache_reuse.py my-api-connection   # a named one; an API key SPENDS MONEY
    python tests/cache_reuse.py --record            # and add the rows to docs/cache-reuse.md

or as tests, on a throwaway store: ``tests/live/test_cache_reuse_live.py``.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelpass.runtimes import Runtime
from modelpass.types import CacheControl, TextBlock, TokenUsage, UsageEvent

EVERY, EVENTUALLY, WATCHED = "every", "eventually", "watched"

#: The part of a call's input that must come from the cache for it to count.
SHARE = 0.6
#: Calls on an ``every`` route; the most tried on the others, and the pause between
#: those (a cache entry is not readable the instant it is written).
CALLS, MOST_CALLS, PAUSE = 3, 8, 5.0

#: How each runtime's one-shot calls are judged. A session is always ``every``.
ONE_SHOT = {
    Runtime.ANTHROPIC_SDK: EVERY,
    Runtime.ANTHROPIC_API: EVERY,
    Runtime.OPENAI_SDK: WATCHED,
    Runtime.OPENAI_API: EVENTUALLY,
    Runtime.GOOGLE_API: EVENTUALLY,
}
SESSIONS = (Runtime.ANTHROPIC_SDK, Runtime.OPENAI_SDK)

#: Small models where the runtime has one by a stable name; elsewhere the connection's.
MODELS = {Runtime.ANTHROPIC_SDK: "claude-haiku-5-5", Runtime.ANTHROPIC_API: "claude-haiku-5-5"}

SYSTEM = "Answer in one word."
RECORD = Path(__file__).resolve().parents[1] / "docs" / "cache-reuse.md"


def shared_document() -> str:
    """About 8,000 tokens of stable text, over every vendor's floor, and new each run:
    a cache entry left by the last run must not pass this one."""
    lines = [
        f"Section {i}: applies to members enrolled before year {2000 + i % 25}, copay "
        f"{i % 9 + 1}0 dollars per visit, limit {i % 7 + 2} visits per quarter."
        for i in range(160)
    ]
    return f'<document id="{uuid.uuid4()}">\n' + "\n".join(lines) + "\n</document>"


def question(n: int) -> str:
    return f"What is the copay in section {n + 3}?"


def share(usage: TokenUsage) -> float:
    """How much of a call's input was read from the cache, 0 to 1."""
    total = usage.input_tokens + usage.cached_input_tokens + usage.cache_write_tokens
    return usage.cached_input_tokens / total if total else 0.0


@dataclass(frozen=True)
class Reuse:
    """What a route did, call by call, and whether that is what it promises."""

    runtime: str
    shape: str
    rule: str
    shares: tuple[float, ...]
    model: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the route kept its promise; a watched route makes none."""
        return self.rule == WATCHED or passes(self.rule, self.shares)

    @property
    def verdict(self) -> str:
        if passes(self.rule, self.shares):
            return "reused"
        return "none (not promised)" if self.rule == WATCHED else "NOT REUSED"

    def line(self) -> str:
        calls = " ".join(f"{s:.0%}" for s in self.shares)
        return f"{self.runtime:14} {self.shape:9} {self.verdict:20} read per call: {calls}"

    def row(self, day: str) -> str:
        calls = ", ".join(f"{s:.0%}" for s in self.shares)
        model = self.model or "default"
        return f"| {day} | `{self.runtime}` | {self.shape} | {model} | {calls} | {self.verdict} |"


def passes(rule: str, shares: Iterable[float]) -> bool:
    """The first call only writes: whatever it read, it is not evidence."""
    later = list(shares)[1:]
    if not later:
        return False
    hits = [s >= SHARE for s in later]
    return all(hits) if rule == EVERY else any(hits)


def collect(
    rule: str, call: Callable[[int], TokenUsage], pause: float = PAUSE
) -> tuple[float, ...]:
    """Make the calls a rule needs: three on ``every``, else until the first hit."""
    shares: list[float] = []
    for n in range(CALLS if rule == EVERY else MOST_CALLS):
        if rule != EVERY and n:
            time.sleep(pause)
        shares.append(share(call(n)))
        if rule != EVERY and passes(rule, shares):
            break
    return tuple(shares)


def _usage(events: Iterable[Any]) -> TokenUsage:
    usages = [e.usage for e in events if isinstance(e, UsageEvent)]
    if not usages:
        raise RuntimeError("the call reported no usage, so nothing can be said of its cache")
    return usages[-1]


def one_shot(bridge: Any, connection: Any, model: str | None = None, pause: float = PAUSE) -> Reuse:
    """One ``chat()`` a question: the document marked for caching, then the question."""
    document = TextBlock(shared_document(), cache_control=CacheControl())
    model = model or MODELS.get(connection.runtime)

    def call(n: int) -> TokenUsage:
        return _usage(
            bridge.chat(
                connection=connection.name,
                model=model,
                system_prompt=SYSTEM,
                message=(document, TextBlock("\n\nQuestion: " + question(n))),
                expect_auth_mode=connection.auth_mode,
            )
        )

    rule = ONE_SHOT[connection.runtime]
    return Reuse(connection.runtime.value, "one-shot", rule, collect(rule, call, pause), model)


def session(bridge: Any, connection: Any, model: str | None = None) -> Reuse:
    """One conversation: the document in its system prompt, a turn a question."""
    model = model or MODELS.get(connection.runtime)
    with bridge.new_chat(
        connection=connection.name,
        model=model,
        system_prompt=f"{SYSTEM}\n\n{shared_document()}",
        # Codex keeps a conversation only as a saved thread; Claude needs nothing on disk.
        persist=connection.runtime is Runtime.OPENAI_SDK,
        expect_auth_mode=connection.auth_mode,
    ) as chat:
        shares = collect(EVERY, lambda n: _usage(chat.send(question(n))))
    return Reuse(connection.runtime.value, "session", EVERY, shares, model)


def check(bridge: Any, connection: Any, model: str | None = None) -> list[Reuse]:
    """Every shape this connection's runtime has."""
    out = [one_shot(bridge, connection, model)]
    if connection.runtime in SESSIONS:
        out.append(session(bridge, connection, model))
    return out


def record(results: Iterable[Reuse], path: Path = RECORD) -> None:
    day = datetime.date.today().isoformat()
    with path.open("a", encoding="utf-8") as f:
        f.writelines(r.row(day) + "\n" for r in results)


def main(argv: list[str] | None = None) -> int:
    from modelpass import Bridge
    from modelpass.types import AuthMode

    ap = argparse.ArgumentParser(description="Is a shared document read back from the cache?")
    ap.add_argument("connections", nargs="*", help="default: one of each subscription runtime")
    ap.add_argument("--model", help="for every connection named")
    ap.add_argument("--record", action="store_true", help=f"add the rows to {RECORD.name}")
    args = ap.parse_args(argv)
    bridge = Bridge()
    if args.connections:
        chosen = [bridge.connection(name) for name in args.connections]
    else:   # an API connection spends money, so it is only ever run by name
        first: dict[Runtime, Any] = {}
        for c in bridge.connections():
            if c.enabled and c.auth_mode is AuthMode.SUBSCRIPTION and c.runtime in SESSIONS:
                if bridge.preflight(c.name).ok:
                    first.setdefault(c.runtime, c)
        chosen = list(first.values())
    results: list[Reuse] = []
    for c in chosen:
        if c.runtime not in ONE_SHOT:
            print(f"{c.runtime.value:14} not covered: nothing is known of its cache")
            continue
        for result in check(bridge, c, args.model):
            print(result.line(), flush=True)
            results.append(result)
    if args.record:
        record(results)
    return 0 if results and all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
