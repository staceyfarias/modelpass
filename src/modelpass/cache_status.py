"""What a call left in the vendor's prompt cache, and until when it probably lasts.

**No vendor can be asked.** There is no call that says whether a cached prompt is
still there. What exists is what a finished call reported -- tokens read from the
cache, tokens written to it, and on some runtimes how long each write lives -- and
the time the request started. Everything about the future here is worked out from
those, so it is an estimate and is named as one. The next call confirms or corrects
it.

**The clock starts with the request, not with the answer.** Claude's documentation
measures a lifetime from the start of the request that wrote or read the entry, so a
four-minute answer leaves one minute of a five-minute cache.

**A warm cache still has to be matched.** It helps a call that begins with the same
text on the same model. Nothing here says that the next one will.

modelpass remembers nothing between stateless calls. A session carries its status from
turn to turn; for calls of your own, :meth:`CacheStatus.after` combines a new status
with the one you kept.

This module imports nothing from the package, so :mod:`modelpass.types` can use it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

__all__ = [
    "CACHE_LIFETIMES",
    "MINIMUM_LIFETIMES",
    "STATE_BUFFER_MINIMUM",
    "STATE_BUFFER_SHARE",
    "CacheEstimate",
    "CacheOffReason",
    "CacheState",
    "CacheStatus",
    "CacheTtlSource",
    "observed_cache_status",
    "state_buffer",
    "utc_now",
]

#: How long each lifetime a vendor names is, for the ones that name a time an entry
#: is kept after its last use. OpenAI's ``"in-memory"`` and ``"24h"`` are not here:
#: they are retention policies whose entries usually go much sooner, so no expiry can
#: be worked out from them.
CACHE_LIFETIMES: dict[str, timedelta] = {
    "5m": timedelta(minutes=5),
    "1h": timedelta(hours=1),
    "30m": timedelta(minutes=30),
    "12h": timedelta(hours=12),
}

#: The lifetimes that are a minimum. OpenAI may keep an entry longer than it said;
#: Claude's two are when it goes.
MINIMUM_LIFETIMES: frozenset[str] = frozenset({"30m", "12h"})

#: What a read adds to an OpenAI entry written for twelve hours. A read renews a
#: 30-minute entry in full, and never restarts a 12-hour clock.
_LONG_ENTRY = "12h"
_READ_RENEWS = CACHE_LIFETIMES["30m"]


#: Claude's shorter lifetime: how long an entry lasts even if a longer one that was
#: asked for was not given.
_SHORTEST = "5m"

#: How far either side of an expiry :meth:`CacheStatus.state` stays ``uncertain``: the
#: larger of these two, the second as a share of the lifetime. **modelpass's own
#: judgement, not a vendor's figure.** It covers what the arithmetic cannot see: the
#: time a next request takes to start, clocks, and a vendor that is not exact.
STATE_BUFFER_MINIMUM = timedelta(seconds=30)
STATE_BUFFER_SHARE = 0.1


def state_buffer(lifetime: timedelta) -> timedelta:
    """The buffer for one lifetime: 30 seconds for 5 minutes, 6 minutes for an hour."""
    return max(STATE_BUFFER_MINIMUM, lifetime * STATE_BUFFER_SHARE)


def utc_now() -> datetime:
    """The clock. Call it through this module, so a test can replace it."""
    return datetime.now(UTC)


class CacheTtlSource(StrEnum):
    """How :attr:`CacheStatus.ttl` is known, strongest first."""

    #: The vendor said it, on the writes of this call.
    REPORTED = "reported"
    #: This call only read. The lifetime is the one an earlier call established.
    CARRIED = "carried"
    #: Nobody reported one. It is what modelpass asked for.
    REQUESTED = "requested"
    #: Not known, so there is no expiry either.
    UNKNOWN = "unknown"


class CacheState(StrEnum):
    """A recommendation for a display. See :meth:`CacheStatus.state` for the rules."""

    OFF = "off"
    WARM = "warm"
    UNCERTAIN = "uncertain"
    EXPIRED = "expired"

    @property
    def color(self) -> str | None:
        """The recommended color. ``None`` for :attr:`OFF`: show none."""
        return {"warm": "green", "uncertain": "orange", "expired": "red"}.get(self.value)


class CacheOffReason(StrEnum):
    """The two things ``off`` can mean."""

    #: The connection says ``promptCache = "none"``.
    TURNED_OFF = "turned_off"
    #: Caching was on and the call neither read nor wrote. The prompt may be shorter
    #: than the vendor caches.
    NOT_USED = "not_used"


class CacheEstimate(StrEnum):
    """How an earlier ``warm`` turned out, once the next call had been made."""

    #: It said warm, and the next call read from the cache.
    HELD = "held"
    #: It said warm, and the next call read nothing. **Not proof that the cache had
    #: expired**: a changed model, prompt or tool list looks exactly the same.
    EXPECTED_HIT_GOT_NONE = "expected_hit_got_none"


@dataclass(frozen=True, slots=True)
class CacheStatus:
    """What one call, or one turn, did with the prompt cache.

    :attr:`expires_at` is the fact to build on. :meth:`state` is modelpass's
    recommendation for showing it.

    A call that neither read nor wrote left nothing cached, so it has no expiry. That
    is not the same as a call whose vendor reported no usage, which has no status at
    all.
    """

    #: Tokens read from the cache, over the whole call.
    read_tokens: int = 0
    #: Tokens written to it, over the whole call.
    written_tokens: int = 0
    #: The lifetime the expiry is worked out from, in the vendor's spelling. The
    #: shortest one, where a call wrote at two.
    ttl: str | None = None
    ttl_source: CacheTtlSource = CacheTtlSource.UNKNOWN
    #: Whether :attr:`ttl` is known well enough to call the cache warm on: the vendor
    #: reported it, it was carried from one that was, or modelpass put it on the wire
    #: itself with an API key. ``False`` for one only asked for on a subscription,
    #: where a program decides what is sent.
    ttl_trusted: bool = False
    #: The lifetime modelpass asked for on this call, or ``None`` where it asked for
    #: none and the vendor's own applied.
    ttl_requested: str | None = None
    #: Whether the vendor used the lifetime asked for. ``None`` where nothing was
    #: asked or nothing was reported. ``False`` is worth showing: a caller who chose
    #: an hour has five minutes.
    ttl_as_requested: bool | None = None
    #: The lifetime of the status this one was combined with. See :attr:`ttl_changed`.
    ttl_previous: str | None = None
    #: The writes by lifetime, as ``TokenUsage.cache_writes_by_ttl``.
    writes_by_ttl: tuple[tuple[str, int], ...] | None = None
    #: When the last request that read or wrote the cache started, in UTC. Where an
    #: adapter cannot tell a request inside a run apart, it is when the run started,
    #: which makes the expiry early and never late.
    started_at: datetime | None = None
    #: When the cache probably goes, unless something uses it again first. ``None``
    #: when the lifetime is not known. Read with :attr:`expiry_is_minimum`.
    expires_at: datetime | None = None
    #: Whether this call was made with caching turned off.
    turned_off: bool = False
    #: When this call's first request started, and what that request read. The two
    #: facts that say how an earlier estimate turned out: a later request in the same
    #: call reads what the first one wrote, which proves nothing about before.
    first_request_at: datetime | None = None
    first_read_tokens: int = 0
    #: How the previous status's estimate turned out, set by :meth:`after`. ``None``
    #: when it had not said warm, so there was nothing to hold.
    previous_estimate: CacheEstimate | None = None

    @property
    def cached(self) -> bool:
        """Whether this call touched the cache at all."""
        return self.read_tokens > 0 or self.written_tokens > 0

    @property
    def expiry_is_minimum(self) -> bool:
        """Whether the vendor may keep the entry past :attr:`expires_at` (OpenAI)."""
        return self.ttl in MINIMUM_LIFETIMES

    @property
    def ttl_changed(self) -> bool:
        """Whether the lifetime differs from the previous call's.

        How a Claude subscription that starts drawing on usage credits shows up when
        no lifetime was asked for: Claude Code's own default drops from an hour to
        five minutes.
        """
        return None not in (self.ttl, self.ttl_previous) and self.ttl != self.ttl_previous

    def remaining(self, now: datetime | None = None) -> timedelta | None:
        """The estimated time left, never below zero. ``None`` when not known."""
        if self.expires_at is None:
            return None
        return max(self.expires_at - (now or utc_now()), timedelta(0))

    def state(self, now: datetime | None = None) -> CacheState:
        """What to show a person about this cache, leaning away from good news.

        ====================  ======  ==============================================
        state                 color   when
        ====================  ======  ==============================================
        ``off``               none    caching is turned off, or the call used none
                                      (:attr:`off_reason` says which)
        ``warm``              green   a confirmed read or write, a trusted lifetime,
                                      and more than the buffer left
        ``uncertain``         orange  within the buffer of the expiry on either side;
                                      or the lifetime is not known; or a minimum is
                                      running out or has passed
        ``expired``           red     the buffer after the expiry has passed too
        ====================  ======  ==============================================

        A lifetime that is not trusted (:attr:`ttl_trusted`) is green only as long as
        the shortest one Claude has would be.

        **It speaks about time only.** A changed model, system prompt or tool list
        misses the cache on green as well.
        """
        if not self.cached:
            return CacheState.OFF
        warm_until, expired_from = self._turns()
        now = now or utc_now()
        if warm_until is not None and now < warm_until:
            return CacheState.WARM
        if expired_from is not None and now >= expired_from:
            return CacheState.EXPIRED
        return CacheState.UNCERTAIN

    def next_change_at(self, now: datetime | None = None) -> datetime | None:
        """When :meth:`state` next changes by itself, or ``None`` if it will not.

        For a display that wants one timer instead of polling. Another call on the
        same prompt changes it sooner.
        """
        if not self.cached:
            return None
        now = now or utc_now()
        return next((turn for turn in self._turns() if turn is not None and now < turn), None)

    @property
    def off_reason(self) -> CacheOffReason | None:
        """Why the state is ``off``, or ``None`` when it is not."""
        if self.cached:
            return None
        return CacheOffReason.TURNED_OFF if self.turned_off else CacheOffReason.NOT_USED

    def _turns(self) -> tuple[datetime | None, datetime | None]:
        """When green ends, and when red begins. ``None`` where that never comes."""
        lifetime = CACHE_LIFETIMES.get(self.ttl or "")
        if lifetime is None or self.started_at is None or self.expires_at is None:
            return None, None
        buffer = state_buffer(lifetime)
        warm_until = self.expires_at - buffer
        if not self.ttl_trusted:
            short = CACHE_LIFETIMES[_SHORTEST]
            warm_until = min(warm_until, self.started_at + short - state_buffer(short))
        # OpenAI documents no moment by which an entry is certainly gone, only how
        # long it is kept at least. So there is no red there.
        return warm_until, None if self.expiry_is_minimum else self.expires_at + buffer

    def after(self, previous: CacheStatus | None) -> CacheStatus:
        """This status, knowing the one before it for the same prompt.

        A call that only reads is told no lifetime, so it takes the earlier one, and
        with it a new expiry. A call that wrote keeps its own. Pass the status of an
        earlier call on the same connection and model with the same beginning;
        nothing here can check that.
        """
        if previous is None:
            return self
        known = previous.ttl or previous.ttl_previous
        outcome = None
        if (
            self.first_request_at is not None
            and not self.turned_off
            and previous.state(self.first_request_at) is CacheState.WARM
        ):
            outcome = (
                CacheEstimate.HELD
                if self.first_read_tokens
                else CacheEstimate.EXPECTED_HIT_GOT_NONE
            )
        status = replace(self, ttl_previous=known, previous_estimate=outcome)
        if known is None or not self.read_tokens or self.written_tokens:
            return status
        asked = self.ttl_requested
        if asked is None:
            as_asked = None
        elif previous.ttl_requested == asked and previous.ttl_as_requested is not None:
            as_asked = previous.ttl_as_requested
        else:
            as_asked = known == asked
        expires = _expiry(known, self.started_at, None)
        if known == _LONG_ENTRY and previous.expires_at is not None and expires is not None:
            expires = max(expires, previous.expires_at)
        return replace(
            status,
            ttl=known,
            ttl_source=CacheTtlSource.CARRIED,
            ttl_trusted=previous.ttl_trusted,
            ttl_as_requested=as_asked,
            expires_at=expires,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (D11). Times are ISO 8601, in UTC.

        ``state``, ``color`` and ``next_change_at`` are **as of the moment of
        serialising**, which is ``state_at``. A reader that keeps this should work
        from ``expires_at``, or call :meth:`from_dict` and ask again.
        """
        now = utc_now()
        state = self.state(now)
        change = self.next_change_at(now)
        return {
            "state": state.value,
            "color": state.color,
            "state_at": now.isoformat(),
            "next_change_at": change and change.isoformat(),
            "off_reason": self.off_reason and self.off_reason.value,
            "read_tokens": self.read_tokens,
            "written_tokens": self.written_tokens,
            "ttl": self.ttl,
            "ttl_source": self.ttl_source.value,
            "ttl_trusted": self.ttl_trusted,
            "ttl_requested": self.ttl_requested,
            "ttl_as_requested": self.ttl_as_requested,
            "ttl_previous": self.ttl_previous,
            "writes_by_ttl": None if self.writes_by_ttl is None else dict(self.writes_by_ttl),
            "started_at": self.started_at and self.started_at.isoformat(),
            "expires_at": self.expires_at and self.expires_at.isoformat(),
            "expiry_is_minimum": self.expiry_is_minimum,
            "turned_off": self.turned_off,
            "first_request_at": self.first_request_at and self.first_request_at.isoformat(),
            "first_read_tokens": self.first_read_tokens,
            "previous_estimate": self.previous_estimate and self.previous_estimate.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CacheStatus:
        """Read back :meth:`to_dict`, for a caller that keeps one between runs.

        The state in it is not read: it is worked out again when asked for.
        """

        def moment(name: str) -> datetime | None:
            value = data.get(name)
            return datetime.fromisoformat(value) if value else None

        writes = data.get("writes_by_ttl")
        estimate = data.get("previous_estimate")
        return cls(
            read_tokens=data.get("read_tokens", 0),
            written_tokens=data.get("written_tokens", 0),
            ttl=data.get("ttl"),
            ttl_source=CacheTtlSource(data.get("ttl_source", "unknown")),
            ttl_trusted=data.get("ttl_trusted", False),
            ttl_requested=data.get("ttl_requested"),
            ttl_as_requested=data.get("ttl_as_requested"),
            ttl_previous=data.get("ttl_previous"),
            writes_by_ttl=None if writes is None else tuple(sorted(writes.items())),
            started_at=moment("started_at"),
            expires_at=moment("expires_at"),
            turned_off=data.get("turned_off", False),
            first_request_at=moment("first_request_at"),
            first_read_tokens=data.get("first_read_tokens", 0),
            previous_estimate=CacheEstimate(estimate) if estimate else None,
        )


def _expiry(
    ttl: str | None, started_at: datetime | None, wrote_at: datetime | None
) -> datetime | None:
    lifetime = CACHE_LIFETIMES.get(ttl or "")
    if lifetime is None or started_at is None:
        return None
    if ttl != _LONG_ENTRY:
        return started_at + lifetime
    renewed = started_at + _READ_RENEWS
    return renewed if wrote_at is None else max(renewed, wrote_at + lifetime)


def observed_cache_status(
    *,
    read_tokens: int,
    written_tokens: int,
    writes_by_ttl: tuple[tuple[str, int], ...] | None,
    requested: str | None,
    started_at: datetime,
    wrote_at: datetime | None = None,
    request_trusted: bool = False,
    turned_off: bool = False,
    first_request_at: datetime | None = None,
    first_read_tokens: int = 0,
) -> CacheStatus:
    """The status of one finished call, on its own.

    ``started_at`` is when the last request that touched the cache began, and
    ``wrote_at`` when the first one that wrote did. ``request_trusted`` says that
    ``requested`` went on the wire as modelpass's own words.
    """
    if not read_tokens and not written_tokens:
        return CacheStatus(
            ttl_requested=requested,
            writes_by_ttl=writes_by_ttl,
            turned_off=turned_off,
            first_request_at=first_request_at,
        )
    reported = [ttl for ttl, tokens in writes_by_ttl or () if tokens]
    as_asked = None
    if reported:
        # The shorter, because part of the prompt goes then. One nobody has a length
        # for comes first: an expiry that ignored it would be a guess.
        ttl = min(reported, key=lambda name: CACHE_LIFETIMES.get(name, timedelta(0)))
        source = CacheTtlSource.REPORTED
        if requested is not None:
            as_asked = requested in reported
    elif requested is not None:
        ttl, source = requested, CacheTtlSource.REQUESTED
    else:
        ttl, source = None, CacheTtlSource.UNKNOWN
    return CacheStatus(
        read_tokens=read_tokens,
        written_tokens=written_tokens,
        ttl=ttl,
        ttl_source=source,
        ttl_trusted=source is CacheTtlSource.REPORTED
        or (source is CacheTtlSource.REQUESTED and request_trusted),
        ttl_requested=requested,
        ttl_as_requested=as_asked,
        writes_by_ttl=writes_by_ttl,
        started_at=started_at,
        expires_at=_expiry(ttl, started_at, wrote_at),
        turned_off=turned_off,
        first_request_at=first_request_at,
        first_read_tokens=first_read_tokens,
    )
