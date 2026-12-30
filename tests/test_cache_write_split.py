"""Cache writes by lifetime: what each vendor reports, and what adding does to it.

A vendor that says how long a write lives says it once, on the call that wrote.
``TokenUsage.cache_writes_by_ttl`` keeps that, and these tests hold the three
things that would make it useless: a count added twice, a silence read as zero,
and a vendor's nested count left inside ``input_tokens``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from modelpass.adapters import anthropic as sdk_adapter
from modelpass.adapters import anthropic_api, openai_api
from modelpass.guards import Guards, GuardTracker
from modelpass.runlog import RunRecord
from modelpass.types import TokenUsage, UsageScope

CAPTURE = (
    Path(__file__).parent
    / "fixtures/structured_output/anthropic-structured-output-2026-08-17.json"
)


def claude(five: int, hour: int, *, read: int = 0) -> dict:
    return {
        "input_tokens": 2,
        "output_tokens": 1,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": five + hour,
        "cache_creation": {
            "ephemeral_5m_input_tokens": five,
            "ephemeral_1h_input_tokens": hour,
        },
    }


def test_the_captured_subscription_run_reports_an_hour():
    """Real usage from ``anthropic-sdk``, not a shape assumed from the API."""
    messages = json.loads(CAPTURE.read_text(encoding="utf-8"))
    raw = [m["usage"] for m in messages if m.get("usage")]
    assert raw
    for usage in raw:
        mapped = sdk_adapter.token_usage(usage)
        assert dict(mapped.cache_writes_by_ttl) == {"5m": 0, "1h": 605}
        assert mapped.cache_write_tokens == 605


def test_both_claude_runtimes_read_the_split_alike():
    usage = claude(100, 400)
    as_object = SimpleNamespace(
        **{**usage, "cache_creation": SimpleNamespace(**usage["cache_creation"])}
    )
    expected = (("1h", 400), ("5m", 100))
    assert sdk_adapter.token_usage(usage).cache_writes_by_ttl == expected
    assert anthropic_api.token_usage(usage).cache_writes_by_ttl == expected
    assert anthropic_api.token_usage(as_object).cache_writes_by_ttl == expected


@pytest.mark.parametrize("creation", [None, {}, "5m", {"ephemeral_5m_input_tokens": True}])
def test_no_split_is_none_and_not_a_zero(creation):
    usage = {**claude(0, 0), "cache_creation": creation}
    assert sdk_adapter.token_usage(usage).cache_writes_by_ttl is None
    assert anthropic_api.token_usage(usage).cache_writes_by_ttl is None


OPENAI = {
    # The usage example in the vendor's prompt-caching guide, read 2026-12-30.
    "input_tokens": 12000,
    "output_tokens": 10,
    "input_tokens_details": {
        "cached_tokens": 4000,
        "cache_write_tokens": 7000,
        "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 4000},
    },
}


def test_openai_writes_come_out_of_input_tokens():
    usage = openai_api.token_usage(OPENAI)
    assert usage.input_tokens == 1000
    assert usage.cached_input_tokens == 4000
    assert usage.cache_write_tokens == 7000
    assert dict(usage.cache_writes_by_ttl) == {"30m": 3000, "12h": 4000}
    # Moved, not lost: the vendor's own total is unchanged.
    assert usage.prompt_tokens == 12000


def test_openai_fields_the_installed_sdk_does_not_type_are_still_read():
    models = pytest.importorskip("openai.types.responses.response_usage")
    built = models.ResponseUsage.construct(
        **OPENAI, output_tokens_details={"reasoning_tokens": 0}, total_tokens=12010
    )
    usage = openai_api.token_usage(built)
    assert usage.input_tokens == 1000
    assert dict(usage.cache_writes_by_ttl) == {"30m": 3000, "12h": 4000}


def test_an_openai_model_that_reports_no_writes_reads_as_before():
    usage = openai_api.token_usage(
        {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 30}}
    )
    assert usage == TokenUsage(input_tokens=70, cached_input_tokens=30)


def test_adding_sums_each_lifetime_and_a_silence_changes_nothing():
    one = TokenUsage(cache_write_tokens=5, cache_writes_by_ttl=(("5m", 5),))
    two = TokenUsage(cache_write_tokens=9, cache_writes_by_ttl=(("1h", 7), ("5m", 2)))
    assert (one + two).cache_writes_by_ttl == (("1h", 7), ("5m", 7))
    assert (one + TokenUsage()).cache_writes_by_ttl == (("5m", 5),)
    assert (TokenUsage() + TokenUsage()).cache_writes_by_ttl is None


def test_a_run_total_is_folded_with_a_maximum_like_every_other_count():
    tracker = GuardTracker(Guards(), "c")
    tracker.observe(sdk_adapter.token_usage(claude(0, 600)), UsageScope.DELTA)
    tracker.observe(sdk_adapter.token_usage(claude(100, 0)), UsageScope.DELTA)
    tracker.observe(sdk_adapter.token_usage(claude(100, 600)), UsageScope.RUN_TOTAL)
    assert dict(tracker.total.cache_writes_by_ttl) == {"5m": 100, "1h": 600}


def test_the_split_is_a_breakdown_and_never_a_sixth_count():
    usage = sdk_adapter.token_usage(claude(100, 400))
    assert usage.total_tokens == 2 + 1 + 500
    assert usage.billable_input_tokens == 502


def test_a_reply_in_pieces_reports_its_split_once():
    counted: dict = {}
    whole = sdk_adapter.token_usage(claude(100, 400))
    assert sdk_adapter._not_yet_counted(whole, "m1", counted) == whole
    assert sdk_adapter._not_yet_counted(whole, "m1", counted) is None
    grown = sdk_adapter.token_usage(claude(150, 400))
    more = sdk_adapter._not_yet_counted(grown, "m1", counted)
    assert more.cache_write_tokens == 50
    assert dict(more.cache_writes_by_ttl) == {"5m": 50, "1h": 0}
    assert counted["m1"].cache_writes_by_ttl == grown.cache_writes_by_ttl


def test_it_hashes_and_serialises():
    usage = sdk_adapter.token_usage(claude(100, 400))
    assert hash(usage) == hash(sdk_adapter.token_usage(claude(100, 400)))
    data = json.loads(json.dumps(usage.to_dict()))
    assert data["cache_writes_by_ttl"] == {"1h": 400, "5m": 100}
    assert TokenUsage().to_dict()["cache_writes_by_ttl"] is None


def test_the_run_log_line_did_not_change_shape():
    assert "cache_writes_by_ttl" not in {f for f in RunRecord.__dataclass_fields__}
