"""The judgement behind the live cache check (tests/cache_reuse.py), offline.

The live half (tests/live/test_cache_reuse_live.py) is only as good as what it calls
a pass, so the readings that were real failures are held here as failures.
"""

from __future__ import annotations

import pytest

import cache_reuse
from cache_reuse import (
    EVENTUALLY,
    EVERY,
    ONE_SHOT,
    SESSIONS,
    WATCHED,
    Reuse,
    collect,
    passes,
    share,
)
from modelpass.runtimes import Runtime
from modelpass.types import TokenUsage


def usage(fresh: int, cached: int, write: int = 0) -> TokenUsage:
    return TokenUsage(input_tokens=fresh, cached_input_tokens=cached, cache_write_tokens=write)


def test_a_document_written_on_every_call_and_never_read_fails():
    """0.3.0 on the Claude subscription, as measured on 2026-12-21."""
    shares = [share(u) for u in (usage(4, 0, 19018), usage(4, 0, 19024), usage(2, 0, 9509))]
    assert not passes(EVERY, shares)
    assert not passes(EVENTUALLY, shares)


def test_a_document_read_back_by_every_later_call_passes():
    """0.3.1 on the same subscription, the same day."""
    shares = [share(u) for u in (usage(2, 0, 9511), usage(2, 8858, 656), usage(2, 8858, 653))]
    assert passes(EVERY, shares)


def test_one_later_miss_fails_where_every_call_should_read():
    assert not passes(EVERY, [0.0, 0.9, 0.0])
    assert passes(EVENTUALLY, [0.0, 0.0, 0.9])


def test_a_small_steady_read_is_not_the_document():
    """A cached preamble of the runtime's own is no evidence about the shared part."""
    assert not passes(EVERY, [0.2, 0.2, 0.2])


def test_the_first_call_is_never_evidence():
    assert not passes(EVENTUALLY, [0.95])
    assert not passes(EVENTUALLY, [0.95, 0.0])


def test_a_call_with_no_input_reads_nothing():
    assert share(usage(0, 0)) == 0.0


def test_an_automatic_cache_is_tried_until_it_hits_and_no_further():
    replies = [usage(7858, 0), usage(7857, 0), usage(178, 7680), usage(178, 7680)]
    asked = []

    def call(n):
        asked.append(n)
        return replies[n]

    shares = collect(EVENTUALLY, call, pause=0)
    assert asked == [0, 1, 2]
    assert passes(EVENTUALLY, shares)


def test_an_automatic_cache_that_never_hits_is_given_up_on():
    shares = collect(EVENTUALLY, lambda n: usage(7858, 0), pause=0)
    assert len(shares) == cache_reuse.MOST_CALLS
    assert not passes(EVENTUALLY, shares)


def test_a_watched_route_says_what_happened_and_never_fails():
    missed = Reuse("openai-sdk", "one-shot", WATCHED, (0.0,) * 8)
    assert missed.ok
    assert "none (not promised)" in missed.line()
    assert "reused" in Reuse("openai-sdk", "one-shot", WATCHED, (0.0, 0.0, 0.98)).line()


def test_only_one_route_is_excused():
    """Any other route quietly moved to ``watched`` would stop being a check."""
    assert [r for r, rule in ONE_SHOT.items() if rule == WATCHED] == [Runtime.OPENAI_SDK]


def test_each_run_has_a_document_of_its_own():
    """Or an entry left by the last run would pass this one."""
    assert cache_reuse.shared_document() != cache_reuse.shared_document()


def test_every_route_that_caches_is_judged():
    assert set(ONE_SHOT) == {
        Runtime.ANTHROPIC_SDK,
        Runtime.ANTHROPIC_API,
        Runtime.OPENAI_SDK,
        Runtime.OPENAI_API,
        Runtime.GOOGLE_API,
    }
    assert set(SESSIONS) <= set(ONE_SHOT)


@pytest.mark.parametrize("shares, word", [((0.0, 0.9, 0.9), "reused"), ((0.0, 0.0, 0.0), "NOT")])
def test_the_printed_line_says_which(shares, word):
    assert word in Reuse("anthropic-sdk", "one-shot", EVERY, shares).line()


def test_a_recorded_row_names_the_runtime_and_never_the_connection(tmp_path):
    path = tmp_path / "cache-reuse.md"
    path.write_text("| head |\n", encoding="utf-8")
    cache_reuse.record([Reuse("openai-sdk", "session", EVERY, (0.0, 0.99, 0.99))], path)
    rows = path.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    assert "`openai-sdk` | session | default | 0%, 99%, 99% | reused |" in rows[1]
