"""Keep a run's own API key out of everything modelpass says about the run.

An API adapter quotes the vendor: a terminal's reason, a probe's finding and
several of modelpass's own errors carry the vendor SDK's message, and that message
is the endpoint's own words. An endpoint that answers ``invalid key sk-...`` -- a
gateway, usually -- therefore put the key in a receipt, a ``to_dict()`` and a log
line (2026-12-26). The vendor's words are worth keeping; the key is not in them.

Two layers, because one cannot do it alone:

* :func:`redacts_key` goes on the adapter methods a caller reaches. It cleans every
  event and exception on the way out, so an adapter that gains a new message does
  not have to remember this module.
* :meth:`KeyRedactor.error` is called where an adapter catches a vendor exception,
  *before* it quotes it. Some quotes are cut to a length, and half a key left by
  the cut is something the outer layer could no longer recognise.

What it does not reach: the vendor's own request and response objects, which hang
off a vendor exception and hold the headers that were sent. They are not text
modelpass writes, and a caller who prints one is printing the vendor's object.
"""

from __future__ import annotations

import functools
import json
import re
import urllib.parse
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

from ..connections import Connection
from ..preflight import ModelListProbe, resolve_credential
from ..types import AgentEvent, TerminalEvent, VendorEvent

__all__ = ["REDACTED", "KeyRedactor", "key_redactor", "redacts_key"]

#: What stands where a key was. The spelling
#: :class:`~modelpass.secrets.PendingSecret` already uses.
REDACTED = "<redacted>"

#: A key shorter than this is replaced only where it stands as a word. Local
#: servers accept any key, so ``x`` and ``ollama`` are real configurations, and
#: replacing every ``x`` would destroy the message to protect nothing.
_WORD_ONLY_BELOW = 8


class KeyRedactor:
    """Replaces one connection's key, in every spelling a message quotes it in."""

    __slots__ = ("_pattern",)

    def __init__(self, key: str = "") -> None:
        spellings: set[str] = set()
        for value in {key, key.strip()}:
            spellings |= {
                value,
                json.dumps(value)[1:-1],
                json.dumps(value, ensure_ascii=False)[1:-1],
                # The standard library quotes a refused header with ``repr``.
                repr(value)[1:-1],
                urllib.parse.quote(value, safe=""),
                urllib.parse.quote(value),
            }
        # Longest first, so a spelling that contains another is taken whole.
        parts = [
            re.escape(spelled)
            if len(spelled) >= _WORD_ONLY_BELOW
            else rf"(?<!\w){re.escape(spelled)}(?!\w)"
            for spelled in sorted(spellings, key=len, reverse=True)
            if spelled.strip()
        ]
        self._pattern = re.compile("|".join(parts)) if parts else None

    def __repr__(self) -> str:
        return f"KeyRedactor({'<a key>' if self._pattern else ''})"

    def text(self, text: str) -> str:
        return text if self._pattern is None else self._pattern.sub(REDACTED, text)

    def value(self, value: Any) -> Any:
        """``value`` with every string in it cleaned. The same object if none held a key."""
        if self._pattern is None:
            return value
        if isinstance(value, str):
            # A str subclass (an enum member) that holds no key stays what it is.
            return self.text(value) if self._pattern.search(value) else value
        if isinstance(value, bytes):
            text = value.decode("utf-8", "surrogateescape")
            if self._pattern.search(text):
                return self.text(text).encode("utf-8", "surrogateescape")
            return value
        if isinstance(value, Mapping):
            cleaned = {self.value(k): self.value(v) for k, v in value.items()}
            same = len(cleaned) == len(value) and all(
                k in cleaned and cleaned[k] is v for k, v in value.items()
            )
            return value if same else cleaned
        if type(value) in (list, tuple):
            items = [self.value(item) for item in value]
            if all(new is old for new, old in zip(items, value, strict=True)):
                return value
            return type(value)(items)
        return value

    def error(self, exc: BaseException) -> BaseException:
        """Clean an exception, and those it was raised from, **in place**.

        In place because the cause matters: ``raise ... from exc`` is what makes a
        traceback useful, and a traceback prints the cause's own message.
        """
        if self._pattern is None:
            return exc
        pending, seen = [exc], set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            for name, held in list(getattr(current, "__dict__", {}).items()):
                cleaned = self.value(held)
                if cleaned is not held:
                    try:
                        setattr(current, name, cleaned)
                    except Exception:  # a read-only property over the same name
                        current.__dict__[name] = cleaned
            args = self.value(current.args)
            if args is not current.args:
                current.args = args
            pending.extend(
                linked
                for linked in (current.__cause__, current.__context__)
                if linked is not None
            )
            if isinstance(current, BaseExceptionGroup):
                pending.extend(current.exceptions)
        return exc

    def event(self, event: AgentEvent) -> AgentEvent:
        """Clean the two events that carry the vendor's words about a failure."""
        if isinstance(event, TerminalEvent) and event.reason:
            reason = self.text(event.reason)
            return event if reason == event.reason else replace(event, reason=reason)
        if isinstance(event, VendorEvent):
            data = self.value(event.data)
            return event if data is event.data else replace(event, data=data)
        return event


def key_redactor(adapter: Any, connection: Connection) -> KeyRedactor:
    """The redactor for the key ``adapter`` would send on ``connection``.

    Reads the key the way the adapter does, at the moment of use. A connection
    with no key, or one that does not resolve, has nothing to hide.
    """
    try:
        return KeyRedactor(
            resolve_credential(
                connection,
                getattr(adapter, "_env", None),
                secrets=getattr(adapter, "_secrets", None),
            )
        )
    except Exception:
        return KeyRedactor()


class _CleanEvents(Iterator[AgentEvent]):
    """A run's events, cleaned. A class, so ``close()`` reaches the run unstarted too."""

    def __init__(self, events: Iterator[AgentEvent], redact: KeyRedactor) -> None:
        self._events, self._redact = events, redact

    def __next__(self) -> AgentEvent:
        try:
            return self._redact.event(next(self._events))
        except StopIteration:
            raise
        except Exception as exc:
            self._redact.error(exc)
            raise

    def close(self) -> None:
        close = getattr(self._events, "close", None)
        if callable(close):
            close()


class _CleanAsyncEvents(AsyncIterator[AgentEvent]):
    """:class:`_CleanEvents`, awaited."""

    def __init__(self, events: AsyncIterator[AgentEvent], redact: KeyRedactor) -> None:
        self._events, self._redact = events, redact

    async def __anext__(self) -> AgentEvent:
        try:
            return self._redact.event(await self._events.__anext__())
        except StopAsyncIteration:
            raise
        except Exception as exc:
            self._redact.error(exc)
            raise

    async def aclose(self) -> None:
        close = getattr(self._events, "aclose", None)
        if callable(close):
            await close()


def redacts_key(method: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate an adapter method that takes a request and talks to the vendor.

    What it returns is cleaned -- a run's events as they are read, a probe's
    finding -- and so is what it raises.
    """

    @functools.wraps(method)
    def cleaned(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        redact = key_redactor(self, request.connection)
        try:
            result = method(self, request, *args, **kwargs)
        except Exception as exc:
            redact.error(exc)
            raise
        if isinstance(result, ModelListProbe):
            return replace(result, detail=redact.text(result.detail))
        # ``RunStream`` and the object ``native_run`` returns: both hold the
        # adapter's own iterator there, and keep their cancel.
        events = getattr(result, "_events", None)
        if events is not None:
            wrap = _CleanAsyncEvents if hasattr(events, "__anext__") else _CleanEvents
            result._events = wrap(events, redact)
        return result

    return cleaned
