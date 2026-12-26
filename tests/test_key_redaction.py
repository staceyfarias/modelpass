"""An endpoint that repeats the API key does not get it past modelpass (2026-12-26).

A gateway that answers "invalid key sk-..." is quoted: the vendor SDK puts the body
in its exception, and modelpass puts the exception in the terminal's reason, in a
receipt, in its own errors. README promises that no secret value reaches any of
them. The other route is modelpass's own HTTP call on ``typesafe-api``, where the
standard library quotes a header it refuses to send.

Driven with the real vendor SDKs against a loopback server that answers with
whatever key it was sent, because what is quoted, and where, is the SDK's doing.
The keys are made up and nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import threading
import traceback
import urllib.parse
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from modelpass.adapters._redact import REDACTED, KeyRedactor
from modelpass.adapters.base import RunRequest
from modelpass.bridge import Bridge
from modelpass.capabilities import VerifiedCapabilities
from modelpass.connections import Connection, CredentialRef
from modelpass.decisions import YesNo
from modelpass.errors import (
    DocumentRejected,
    PreflightFailed,
    StructuredOutputRejected,
    SubpassError,
)
from modelpass.preflight import plan_launch
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import AuthMode, DocumentBlock, Message, Role, TerminalEvent, TextBlock

KEY = "sk-made-up-LEAKCHECK-0123456789"

CHAT = {
    Runtime.ANTHROPIC_API: ("anthropic", "claude-sonnet-5-6"),
    Runtime.OPENAI_API: ("openai", "gpt-5.1"),
    Runtime.OPENAI_COMPATIBLE: ("openai", "local-model"),
    Runtime.GOOGLE_API: ("google.genai", "gemini-3-flash"),
}


def installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


class Echo:
    """A loopback endpoint that puts the key it was sent into what it answers."""

    def __init__(self) -> None:
        self.status = 401
        #: ``{key}`` is replaced by the key the request carried.
        self.message = "invalid key {key}"
        self.stream: str | None = None
        echo = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("content-length") or 0))
                key = (
                    self.headers.get("x-api-key")
                    or self.headers.get("x-goog-api-key")
                    or (self.headers.get("authorization") or "").removeprefix("Bearer ")
                )
                text = echo.message.replace("{key}", key)
                if echo.stream is not None and self.command == "POST":
                    status, kind = 200, "text/event-stream"
                    body = echo.stream.replace("{key}", key)
                else:
                    status, kind = echo.status, "application/json"
                    body = json.dumps(
                        {
                            "type": "error",
                            "detail": text,
                            "error": {
                                "type": "invalid_request_error",
                                "code": echo.status,
                                "status": "REFUSED",
                                "message": text,
                            },
                        }
                    )
                raw = body.encode()
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = _answer

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def echo():
    server = Echo()
    yield server
    server.close()


@pytest.fixture
def bridge(tmp_path):
    return Bridge(store=ConnectionStore(tmp_path / "home"), env={"MADE_UP_KEY": KEY})


def connect(bridge: Bridge, runtime: Runtime, url: str) -> Connection:
    connection = Connection(
        name="keyed",
        runtime=runtime,
        auth_mode=AuthMode.API_KEY,
        credential_ref=CredentialRef.parse("env:MADE_UP_KEY"),
        base_url=url,
        model=CHAT.get(runtime, ("", "jev-latest"))[1],
        # openai-compatible is refused until a drive has found that it can chat.
        verified_capabilities=(
            VerifiedCapabilities(supported=("chat", "streaming"), checked_at="2026-12-26")
            if runtime is Runtime.OPENAI_COMPATIBLE
            else VerifiedCapabilities()
        ),
    )
    bridge.store.add(connection)
    return connection


def request_for(connection: Connection, bridge: Bridge) -> RunRequest:
    return RunRequest(
        connection=connection,
        messages=(),
        plan=plan_launch(connection, bridge.env),
        model=connection.model,
        options={},
    )


@pytest.fixture(params=list(CHAT), ids=lambda runtime: runtime.value)
def chat_runtime(request):
    if not installed(CHAT[request.param][0]):
        pytest.skip(f"{CHAT[request.param][0]} is not installed")
    return request.param


@pytest.fixture(params=["sync", "async"])
def call(request, bridge):
    """``bridge.chat`` on either face, drained."""

    def drive(**kwargs):
        if request.param == "sync":
            return list(bridge.chat(connection="keyed", **kwargs))

        async def go():
            return [e async for e in bridge.achat(connection="keyed", **kwargs)]

        return asyncio.run(go())

    return drive


def everything_said(exc: BaseException) -> str:
    """What a log line, a debugger and an unhandled traceback show of an error."""
    chain, seen = [], exc
    while seen is not None:
        chain.append(f"{seen} {seen!r} {vars(seen).get('detail')} {vars(seen).get('body')}")
        seen = seen.__cause__ or seen.__context__
    return "\n".join([*traceback.format_exception(exc), *chain])


def assert_clean(text: str) -> None:
    assert "LEAKCHECK" not in text
    assert REDACTED in text, "the message says a key was there, not nothing"


def test_the_final_event_and_the_run_log(bridge, echo, chat_runtime, call):
    connect(bridge, chat_runtime, echo.url)
    events = call(message="hi")

    terminal = events[-1]
    assert isinstance(terminal, TerminalEvent) and terminal.status_code == 401
    assert_clean(terminal.reason)
    assert "invalid key" in terminal.reason, "the rest of the vendor's words stay"
    assert "LEAKCHECK" not in json.dumps([e.to_dict() for e in events], default=str)
    assert "LEAKCHECK" not in repr(events)
    assert "LEAKCHECK" not in bridge.run_log.path.read_text("utf-8")


def test_the_exception_ask_raises(bridge, echo, chat_runtime, caplog):
    connect(bridge, chat_runtime, echo.url)
    with pytest.raises(Exception) as raised:
        bridge.ask("keyed", "hi")
    try:
        raise raised.value
    except Exception:
        logging.getLogger("an.application").exception("the call failed")

    assert_clean(everything_said(raised.value))
    assert "LEAKCHECK" not in caplog.text


def test_a_failed_probe_and_its_receipt(bridge, echo, chat_runtime):
    connect(bridge, chat_runtime, echo.url)
    with pytest.raises(PreflightFailed) as refused:
        list(bridge.chat(connection="keyed", message="hi", options={"probe_credential": True}))
    assert "LEAKCHECK" not in everything_said(refused.value)

    adapter = bridge.adapter_for(chat_runtime)
    request = replace(
        request_for(bridge.connection("keyed"), bridge), options={"probe_credential": True}
    )
    receipt = adapter.preflight(request)
    assert not receipt.ok
    said = json.dumps(receipt.to_dict(), default=str) + adapter.cached_probe(request).detail
    assert "LEAKCHECK" not in said
    if chat_runtime is not Runtime.GOOGLE_API:
        # There the probe fails before it asks (its client is collected first), so
        # there is no answer of the endpoint's to clean.
        assert_clean(said)


def test_a_refused_file(bridge, echo, call):
    """The vendor's words are cut to a length here, and the cut must not leave the
    front half of a key behind: every position of the key around it is tried."""
    if not installed("anthropic"):
        pytest.skip("anthropic is not installed")
    connect(bridge, Runtime.ANTHROPIC_API, echo.url)
    echo.status = 400
    message = [
        DocumentBlock(data=b"%PDF-1.4 made up", media_type="application/pdf", title="a.pdf"),
        TextBlock("what is this?"),
    ]
    for padding in range(520, 600, 10):
        echo.message = "x" * padding + " {key}"
        with pytest.raises(DocumentRejected) as refused:
            call(message=message)
        said = everything_said(refused.value)
        assert "sk-made" not in said and "LEAKCHECK" not in said


@pytest.mark.parametrize("face", ["sync", "async"])
def test_a_refused_schema(bridge, echo, face):
    if not installed("openai"):
        pytest.skip("openai is not installed")
    connection = connect(bridge, Runtime.OPENAI_COMPATIBLE, echo.url)
    echo.status = 400
    echo.message = "response_format json_schema is not supported for {key}"
    request = replace(
        request_for(connection, bridge),
        messages=(Message(role=Role.USER, content="hi"),),
        schema={"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
        schema_name="s",
    )
    adapter = bridge.adapter_for(Runtime.OPENAI_COMPATIBLE)

    async def drain():
        return [event async for event in adapter.arun(request)]

    with pytest.raises(StructuredOutputRejected) as refused:
        list(adapter.run(request)) if face == "sync" else asyncio.run(drain())
    assert_clean(everything_said(refused.value))


def test_an_error_that_arrives_inside_the_stream(bridge, echo, call):
    """The raw event is passed through for the caller to read, key and all."""
    if not installed("openai"):
        pytest.skip("openai is not installed")
    connect(bridge, Runtime.OPENAI_API, echo.url)
    response = {"id": "r", "object": "response", "created_at": 1, "model": "m",
                "output": [], "status": "in_progress", "parallel_tool_calls": True,
                "tool_choice": "auto", "tools": []}
    frames = [
        {"type": "response.created", "sequence_number": 0, "response": response},
        {"type": "response.failed", "sequence_number": 1, "response": {
            **response, "status": "failed",
            "error": {"code": "server_error", "message": "no access for {key}"}}},
    ]
    echo.stream = "".join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n" for f in frames)
    events = call(message="hi")

    assert "LEAKCHECK" not in json.dumps([e.to_dict() for e in events], default=str)
    assert_clean(json.dumps([e.to_dict() for e in events], default=str))


def test_asking_what_a_model_takes(bridge, echo):
    if not installed("anthropic"):
        pytest.skip("anthropic is not installed")
    connect(bridge, Runtime.ANTHROPIC_API, echo.url)
    assert_clean(bridge.input_support("keyed").detail)


def test_verifying_an_endpoint(bridge, echo):
    if not installed("openai"):
        pytest.skip("openai is not installed")
    connection = connect(bridge, Runtime.OPENAI_COMPATIBLE, echo.url)
    report = bridge.adapter_for(Runtime.OPENAI_COMPATIBLE).verify_capabilities(
        request_for(connection, bridge)
    )
    assert_clean(repr(asdict(report)))


# --- typesafe-api: modelpass's own HTTP call ---------------------------------------


def decide(bridge):
    return bridge.decide("keyed", "the sky", {"blue": YesNo("Is it blue?")})


def test_a_decision_endpoint_that_repeats_the_key(bridge, echo):
    connect(bridge, Runtime.TYPESAFE_API, echo.url)
    for padding in range(0, 620, 31):  # its error detail is cut to a length too
        echo.message = "x" * padding + " {key}"
        with pytest.raises(SubpassError) as refused:
            decide(bridge)
        assert "sk-made" not in everything_said(refused.value)


def test_a_key_with_a_newline_in_it_is_not_quoted_back(bridge, echo):
    """``KEY=$(cat file)`` gone wrong. The header is refused by the standard library,
    which quotes it, with the newline written as an escape."""
    bridge = Bridge(store=bridge.store, env={"MADE_UP_KEY": KEY + "\n"})
    connect(bridge, Runtime.TYPESAFE_API, echo.url)
    with pytest.raises(SubpassError) as refused:
        decide(bridge)
    assert_clean(everything_said(refused.value))


def test_a_key_with_a_newline_in_it_on_the_chat_runtimes(bridge, echo, chat_runtime):
    bridge = Bridge(store=bridge.store, env={"MADE_UP_KEY": KEY + "\n"})
    connect(bridge, chat_runtime, echo.url)
    try:
        said = repr(list(bridge.chat(connection="keyed", message="hi")))
    except Exception as exc:
        said = everything_said(exc)
    assert "LEAKCHECK" not in said


# --- the replacement itself ----------------------------------------------------------


def test_a_short_placeholder_key_is_matched_as_a_word():
    """Local servers take any key, so people write ``x`` or ``ollama``. Replacing
    every such letter would make each error unreadable."""
    redact = KeyRedactor("x")
    assert redact.text("next: invalid key 'x'") == f"next: invalid key '{REDACTED}'"


def test_the_spellings_a_key_is_quoted_in():
    key = 'made/up+key="quoted"'
    redact = KeyRedactor(key)
    for spelled in (key, json.dumps(key), repr(key), urllib.parse.quote(key, safe="")):
        assert "made" not in redact.text(f"refused {spelled}")


def test_no_key_changes_nothing():
    assert KeyRedactor().text("as it was") == "as it was"
