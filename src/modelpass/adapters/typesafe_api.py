"""The ``typesafe-api`` adapter: TypeSafe's decision endpoint (2026-12-15).

TypeSafe's Jev is a *decision model*: ``POST /v1/systemone`` takes a block of
state and named, typed questions and returns one typed answer per question with
probabilities. It generates no text. So this is the one adapter whose
:meth:`run` serves :meth:`Bridge.decide <modelpass.bridge.Bridge.decide>` and
nothing else -- ``chat`` is a checked ``unsupported`` on this row, refused at the
bridge before an adapter is asked.

**Where every wire fact here was read**: TypeSafe's OpenAPI document,
https://api.typesafe.ai/openapi.json, version 0.2.0, on 2026-12-15. The request
is ``SystemOneRequest`` (``model``, ``state``, ``questions``), the answers are
``NoulAnswer`` / ``ChoiceAnswer`` / ``ScoreAnswer``, usage is ``input_tokens``
and ``output_tokens``, and the one security scheme is HTTP bearer. The offline
tests drive a fake transport; the three live tests ran green on 2026-12-15
against ``jev-1.14.0``.

**No vendor package, on purpose.** The whole surface is one JSON POST. TypeSafe
ships ``typesafe-sdk``, and its documentation says that client retries 429 and
529 by default; modelpass never retries and lets nothing under it retry
(``docs/api-and-runtimes.md`` section 1.5b), so using the SDK would mean
switching off behaviour on a surface nobody here has read. The standard
library's ``http.client`` makes one request, follows no redirect, and reads no
credential or endpoint from the environment, which is the whole contract.

What that choice costs, stated: **proxy environment variables are not honoured
on this runtime.** ``http.client`` connects to the host in the URL. The vendor
SDK clients on the other API runtimes read ``HTTPS_PROXY`` through their HTTP
layer; this one does not.

What is mapped:

* :class:`~modelpass.decisions.YesNo` -> ``{"type": "noul", "instructions",
  "criteria": {"true", "false"}}``, the criteria only where the caller gave one.
* :class:`~modelpass.decisions.Choice` -> ``{"type": "choice", "instructions",
  "criteria": {<option>: <description or null>}}``.
* :class:`~modelpass.decisions.Score` -> ``{"type": "score", "instructions",
  "criteria": [<level>, ...]}``.

What is not sent: ``box`` questions and ``assets`` (images), which have no place
in modelpass's vocabulary yet, and therefore never the
``TypeSafe-Danger-Zone-Images`` header.

One option: ``options={"long_context": True}`` sends
``TypeSafe-Danger-Zone-Long-Context: true``, the vendor's switch for its larger
context limits. Off unless asked for.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

from ..connections import Connection
from ..decisions import (
    Answer,
    Choice,
    ChoiceAnswer,
    DecisionRequest,
    Question,
    Score,
    ScoreAnswer,
    YesNo,
    YesNoAnswer,
)
from ..errors import AdapterNotImplemented, PreflightFailed
from ..preflight import ModelListProbe, Receipt, api_preflight, resolve_credential
from ..runtimes import Runtime
from ..types import (
    AgentEvent,
    AuthMode,
    DecisionEvent,
    SessionInfo,
    TerminalEvent,
    TerminalStatus,
    TokenUsage,
    UsageEvent,
    UsageScope,
)
from ._redact import KeyRedactor, key_redactor, redacts_key
from .base import Adapter, InFlight, RunCancel, RunRequest, RunStream, SessionHandle, SessionRequest

__all__ = [
    "DEFAULT_BASE_URL",
    "HttpResponse",
    "TypeSafeAPIAdapter",
    "answer_from_wire",
    "question_param",
    "request_body",
    "token_usage",
]

#: Where the endpoint lives when the connection names no ``baseUrl``. Stated
#: here and never read from the environment: LiteLLM's integration reads a
#: ``TYPESAFE_API_BASE`` variable, and a connection's key must not go wherever a
#: variable in the process says (D2).
DEFAULT_BASE_URL = "https://api.typesafe.ai"

_SYSTEM_ONE_PATH = "/v1/systemone"
_MODELS_PATH = "/v1/models"

#: The socket timeout on a request nobody bounded. A ``timeout=`` on the call is
#: enforced by the bridge's own timer, which cancels the run and closes this
#: connection; this is only the floor under a call with no bound at all, and it
#: matches the ten minutes the vendor SDK clients default to elsewhere.
_SOCKET_TIMEOUT = 600.0

#: How much of a vendor's error body is quoted in a terminal's reason.
_DETAIL_LIMIT = 600

_PROBE_LIMIT = 20


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """One HTTP response, as much of it as this adapter reads."""

    status: int
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""


#: ``transport(method, url, headers, body, cancel) -> HttpResponse``. The seam
#: every offline test runs through. ``cancel`` is this run's own cancel state; a
#: transport that blocks registers a hook on it so a cancel can reach the wait.
Transport = Callable[[str, str, Mapping[str, str], bytes | None, RunCancel], HttpResponse]


def _http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    cancel: RunCancel,
) -> HttpResponse:
    """One request with the standard library: no retry, no redirect, no proxy.

    ``http.client`` rather than ``urllib.request``, for two reasons. urllib
    follows redirects and re-sends the request's headers to wherever it is
    redirected, which would hand a bearer token to a host the connection never
    named. And an ``http.client`` connection can be shut down from another
    thread, which is how a cancel reaches a request that is not answering.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, parts.port, timeout=_SOCKET_TIMEOUT
        )
    else:
        conn = http.client.HTTPConnection(host, parts.port, timeout=_SOCKET_TIMEOUT)

    def interrupt() -> None:
        sock = conn.sock
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        with suppress(Exception):
            conn.close()

    cancel.on_cancel(interrupt)
    try:
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        conn.request(method, path, body=body, headers=dict(headers))
        response = conn.getresponse()
        return HttpResponse(
            status=response.status,
            headers={name.lower(): value for name, value in response.getheaders()},
            body=response.read(),
        )
    finally:
        with suppress(Exception):
            conn.close()


def question_param(question: Question) -> dict[str, Any]:
    """One question in TypeSafe's shape (openapi.json 0.2.0, read 2026-12-15)."""
    if isinstance(question, YesNo):
        out: dict[str, Any] = {"type": "noul", "instructions": question.instructions}
        criteria = {}
        if question.yes is not None:
            criteria["true"] = question.yes
        if question.no is not None:
            criteria["false"] = question.no
        if criteria:
            out["criteria"] = criteria
        return out
    if isinstance(question, Choice):
        return {
            "type": "choice",
            "instructions": question.instructions,
            "criteria": dict(question.options),
        }
    if isinstance(question, Score):
        return {
            "type": "score",
            "instructions": question.instructions,
            "criteria": list(question.levels),
        }
    raise TypeError(f"not a decision question: {type(question).__name__}")


def request_body(model: str, decision: DecisionRequest) -> dict[str, Any]:
    """The ``SystemOneRequest`` for one call. ``state`` goes as the caller wrote it."""
    return {
        "model": model,
        "state": decision.state,
        "questions": {name: question_param(q) for name, q in decision.questions},
    }


def token_usage(usage: Any) -> TokenUsage:
    """The vendor's two counts, and nothing it did not report.

    ``input_tokens`` is the billable one; the vendor describes ``output_tokens``
    as free of charge and still reports it, so it is carried.
    """
    if not isinstance(usage, Mapping):
        return TokenUsage()

    def count(key: str) -> int:
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return 0
        return value

    return TokenUsage(input_tokens=count("input_tokens"), output_tokens=count("output_tokens"))


def answer_from_wire(name: str, question: Question, value: Any) -> Answer:
    """Read one answer, or raise ``ValueError`` saying why it cannot be read.

    The answer's ``type`` must be the one its question asked for. A choice the
    question never offered, or a probability table that is not the question's
    options or levels, is refused rather than passed on: it would be an answer
    to a different question.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"the answer to {name!r} is not an object")
    kind = value.get("type")
    if isinstance(question, YesNo):
        if kind != "noul":
            raise ValueError(f"the answer to {name!r} has type {kind!r}, expected 'noul'")
        return YesNoAnswer(probability=value.get("noul"))
    if isinstance(question, Choice):
        if kind != "choice":
            raise ValueError(f"the answer to {name!r} has type {kind!r}, expected 'choice'")
        choice = value.get("choice")
        if choice not in question.options:
            raise ValueError(
                f"the answer to {name!r} chose {choice!r}, which the question did not offer"
            )
        probabilities = value.get("probabilities")
        if not isinstance(probabilities, Mapping) or set(probabilities) != set(question.options):
            raise ValueError(
                f"the answer to {name!r} does not give one probability per option"
            )
        return ChoiceAnswer(
            choice=choice,
            confidence=value.get("confidence"),
            # In the question's own option order, whatever order the vendor used.
            probabilities={option: probabilities[option] for option in question.options},
        )
    if kind != "score":
        raise ValueError(f"the answer to {name!r} has type {kind!r}, expected 'score'")
    probabilities = value.get("probabilities")
    levels = [str(index) for index in range(len(question.levels))]
    if not isinstance(probabilities, Mapping) or set(probabilities) != set(levels):
        raise ValueError(f"the answer to {name!r} does not give one probability per level")
    return ScoreAnswer(
        score=value.get("score"),
        confidence=value.get("confidence"),
        probabilities=tuple(probabilities[level] for level in levels),
    )


def _bare_terminal(
    status: TerminalStatus,
    reason: str | None,
    *,
    status_code: int | None = None,
    retry_after: float | None = None,
) -> TerminalEvent:
    """A terminal carrying a status only; the bridge owns the stamp."""
    return TerminalEvent(
        status=status,
        connection="",
        runtime=Runtime.TYPESAFE_API,
        auth_mode=AuthMode.API_KEY,
        reason=reason,
        status_code=status_code,
        retry_after=retry_after,
    )


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """The seconds a ``retry-after`` header names, where it names a number."""
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _error_detail(body: bytes, redact: KeyRedactor) -> str:
    """The vendor's own ``detail``, shortened, or the start of the body.

    The key goes before the cut, which could otherwise leave half of one.
    """
    text = body.decode("utf-8", errors="replace")
    with suppress(ValueError):
        parsed = json.loads(text)
        if isinstance(parsed, Mapping) and "detail" in parsed:
            detail = parsed["detail"]
            text = detail if isinstance(detail, str) else json.dumps(detail)
    return redact.text(text)[:_DETAIL_LIMIT]


_NO_MODEL = (
    "connection {name!r} names no model and this call passed none. TypeSafe's "
    "request requires one and has no default, so there is nothing to send: set "
    "a model on the connection (for example jev-latest), or pass model= to the "
    "call"
)

_NOT_A_DECISION = (
    f"runtime {Runtime.TYPESAFE_API.value!r} answers typed questions and "
    "generates no text, so there is nothing for a chat call to run. Use "
    "bridge.decide(connection, state, questions)"
)

_NO_SESSIONS = (
    f"the adapter for runtime {Runtime.TYPESAFE_API.value!r} has not implemented "
    "{call}, and will not: a decision endpoint holds no conversation. Use "
    "bridge.decide(connection, state, questions)"
)


class TypeSafeAPIAdapter(Adapter):
    """Drives TypeSafe's ``/v1/systemone`` with an explicit key."""

    runtime = Runtime.TYPESAFE_API

    #: A closed set, so an unknown key is reported on the receipt.
    option_keys = frozenset({"long_context", "probe_credential"})

    def __init__(
        self,
        *,
        transport: Transport | None = None,
        env: Mapping[str, str] | None = None,
        secrets: Any = None,
    ) -> None:
        """``transport`` is the seam every offline test runs through.

        The default makes one real HTTP request with the standard library. A
        test passes a function that records what it was given and returns an
        :class:`HttpResponse`.
        """
        self._transport: Transport = transport or _http_transport
        self._env = env
        self._secrets = secrets
        self._runs = InFlight()

    def bind_resolution(
        self, *, env: Mapping[str, str] | None, secrets: Any = None
    ) -> None:
        """Point credential resolution at a bridge's own environment and secrets."""
        self._env = env
        self._secrets = secrets

    @classmethod
    def is_available(cls) -> bool:
        """Always: there is no vendor package to be missing."""
        return True

    # --- the wire ---------------------------------------------------------------

    def _headers(self, connection: Connection) -> dict[str, str]:
        key = resolve_credential(connection, self._env, secrets=self._secrets)
        return {
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "modelpass",
        }

    @staticmethod
    def _url(connection: Connection, path: str) -> str:
        return (connection.base_url or DEFAULT_BASE_URL).rstrip("/") + path

    # --- preflight --------------------------------------------------------------

    def preflight(self, request: RunRequest) -> Receipt:
        """The API checks: the credential resolves and the endpoint is safe.

        Nothing here sends anything. The model-list probe is opt-in
        (``options={"probe_credential": True}``), token-free, and cached.
        """
        probe = None
        if request.options.get("probe_credential"):
            probe = self.cached_probe(request)
        receipt = api_preflight(
            request.connection,
            request.plan,
            self._env,
            runtime_available=True,
            probe=probe,
            secrets=self._secrets,
        )
        notes = list(receipt.notes)
        notes.append(
            "the request is made with the standard library: one attempt, no "
            "redirect followed, and proxy environment variables are not read"
        )
        if request.options.get("long_context"):
            notes.append(
                "long context was asked for: the TypeSafe-Danger-Zone-Long-Context "
                "header is sent"
            )
        if receipt.ok and not (request.model or request.connection.model):
            notes.append(_NO_MODEL.format(name=request.connection.name))
        return replace(receipt, notes=tuple(notes))

    @redacts_key
    def probe(self, request: RunRequest) -> ModelListProbe | None:
        """``GET /v1/models``: token-free, and the only pre-run proof a key is live."""
        connection = request.connection
        try:
            response = self._transport(
                "GET",
                self._url(connection, _MODELS_PATH),
                self._headers(connection),
                None,
                RunCancel(),
            )
        except PreflightFailed:
            raise
        except Exception as exc:
            return ModelListProbe(ok=False, detail=f"{type(exc).__name__}: {exc}")
        if response.status != 200:
            return ModelListProbe(
                ok=False,
                detail=f"HTTP {response.status}: "
                + _error_detail(response.body, key_redactor(self, connection)),
            )
        try:
            listed = json.loads(response.body.decode("utf-8")).get("models") or ()
            names = [m["name"] for m in listed if isinstance(m.get("name"), str)]
        except Exception as exc:
            return ModelListProbe(
                ok=False, detail=f"the model list could not be read ({type(exc).__name__})"
            )
        return ModelListProbe(ok=True, models=tuple(names[:_PROBE_LIMIT]))

    # --- the run ----------------------------------------------------------------

    @redacts_key
    def run(self, request: RunRequest) -> Iterator[AgentEvent]:
        """One decision call: a usage report, the answers, a terminal.

        Two refusals are raised before anything is sent, because nothing has
        been asked of the vendor yet: a request that is not a decision, and a
        call with no model anywhere.
        """
        decision = request.decision
        if decision is None:
            raise AdapterNotImplemented(_NOT_A_DECISION)
        model = request.model or request.connection.model
        if not model:
            raise PreflightFailed(_NO_MODEL.format(name=request.connection.name))
        headers = self._headers(request.connection)
        headers["Content-Type"] = "application/json"
        if request.options.get("long_context"):
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        body = json.dumps(request_body(model, decision), allow_nan=False).encode("utf-8")
        cancel = RunCancel()
        self._runs.add(cancel)
        url = self._url(request.connection, _SYSTEM_ONE_PATH)
        redact = key_redactor(self, request.connection)
        return RunStream(
            self._call(url, headers, body, decision, cancel, redact), cancel.cancel
        )

    def _call(
        self,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        decision: DecisionRequest,
        cancel: RunCancel,
        redact: KeyRedactor,
    ) -> Iterator[AgentEvent]:
        if cancel.is_set():
            yield _bare_terminal(TerminalStatus.CANCELLED, "cancelled by caller")
            return
        outcome: list[Any] = []

        # The request runs on its own thread so a cancel can end the wait on
        # any transport, including one that cannot be interrupted.
        def send() -> None:
            try:
                outcome.append(self._transport("POST", url, headers, body, cancel))
            except BaseException as exc:
                outcome.append(exc)

        done = threading.Event()

        def worker() -> None:
            try:
                send()
            finally:
                done.set()

        cancel.on_cancel(done.set)
        threading.Thread(target=worker, name="modelpass-typesafe", daemon=True).start()
        done.wait()
        if cancel.is_set():
            yield _bare_terminal(TerminalStatus.CANCELLED, "cancelled by caller")
            return
        result = outcome[0] if outcome else None
        if isinstance(result, BaseException):
            yield _bare_terminal(
                TerminalStatus.ERROR,
                f"the request did not complete ({type(result).__name__}: {result})",
            )
            return
        if not isinstance(result, HttpResponse):
            yield _bare_terminal(TerminalStatus.ERROR, "the transport returned no response")
            return
        if result.status != 200:
            yield self._failure(result, redact)
            return
        try:
            payload = json.loads(result.body.decode("utf-8"))
            if not isinstance(payload, Mapping):
                raise ValueError("the response is not an object")
        except ValueError as exc:
            yield _bare_terminal(
                TerminalStatus.ERROR,
                f"the endpoint answered HTTP 200 with a body that is not JSON ({exc})",
                status_code=200,
            )
            return

        # Usage first: the call was billed whether or not its answers can be
        # read, and the terminal's usage is folded from this event.
        yield UsageEvent(usage=token_usage(payload.get("usage")), scope=UsageScope.DELTA)

        wire = payload.get("answers")
        answers: dict[str, Answer] = {}
        try:
            if not isinstance(wire, Mapping):
                raise ValueError("the response carries no answers object")
            for name, question in decision.questions:
                if name not in wire:
                    raise ValueError(f"the response has no answer to {name!r}")
                answers[name] = answer_from_wire(name, question, wire[name])
        except ValueError as exc:
            # All or nothing: a partial set of answers is not handed over.
            yield _bare_terminal(
                TerminalStatus.ERROR,
                f"the endpoint's answers could not be read: {exc}",
                status_code=200,
            )
            return
        served = payload.get("model")
        yield DecisionEvent(answers=answers, model=served if isinstance(served, str) else None)
        yield _bare_terminal(TerminalStatus.OK, None)

    @staticmethod
    def _failure(response: HttpResponse, redact: KeyRedactor) -> TerminalEvent:
        """A non-200 as a terminal, typed off the status code and never the text."""
        detail = _error_detail(response.body, redact)
        if response.status == 429:
            return _bare_terminal(
                TerminalStatus.QUOTA_EXHAUSTED,
                f"the endpoint reported HTTP 429 (rate limit / quota): {detail}",
                status_code=429,
                retry_after=_retry_after(response.headers),
            )
        return _bare_terminal(
            TerminalStatus.ERROR,
            f"HTTP {response.status}: {detail}",
            status_code=response.status,
            retry_after=_retry_after(response.headers),
        )

    def cancel(self) -> None:
        """Cancel every run in flight on this adapter."""
        self._runs.cancel_all()

    # --- sessions: refused ------------------------------------------------------

    def open_session(self, request: SessionRequest) -> SessionHandle:
        raise AdapterNotImplemented(_NO_SESSIONS.format(call="bridge.new_chat()"))

    def resume_session(self, request: SessionRequest) -> SessionHandle:
        raise AdapterNotImplemented(_NO_SESSIONS.format(call="bridge.resume_chat()"))

    def list_sessions(self, request: SessionRequest) -> tuple[SessionInfo, ...]:
        raise AdapterNotImplemented(_NO_SESSIONS.format(call="bridge.list_sessions()"))
