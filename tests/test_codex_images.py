"""Images on the ChatGPT subscription runtime (``openai-sdk``, 2026-12-21).

The other half of ``tests/test_sdk_images.py``: King's Unit plays from
screenshots on either subscription, and a picture to ``openai-sub`` was refused
on the ``document_input`` cell. Codex takes one as a ``localImage`` item, a file
path, on the app-server's ``turn/start``.

What is held here, offline, against the real adapter and a scripted app-server:

1. **The turn carries the picture.** Each image of the current message is
   written unaltered to a run-scoped file under a neutral name and sent as a
   ``localImage`` item in block order beside the text; the files are gone when
   the run ends, however it ends. The item is the protocol's own variant.
2. **Only images, only in the current message, only ones Codex reads.** A PDF,
   an image in history and a format Codex would silently drop are each refused
   on ``document_input`` with their own message before preflight, on failover
   too. ``transport="exec"`` has no document channel in modelpass.
3. **Everything else is any call's.** ``schema=`` is still ``outputSchema``, the
   run lands in the run log as ``subscription``, a vendor failure is a terminal,
   and no event or record carries the bytes.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from modelpass.adapters import openai as openai_module
from modelpass.adapters.openai import (
    TRANSPORT_EXEC,
    OpenAIAdapter,
    app_server_history_items,
    app_server_input_items,
    app_server_turn_input,
)
from modelpass.bridge import Bridge
from modelpass.capabilities import Capability, CapabilityRegistry, Support
from modelpass.connections import Guards, QuotaAction, QuotaPolicy
from modelpass.errors import AuthModeMismatch, CapabilityNotSupported
from modelpass.preflight import Receipt
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.testing import FakeAdapter
from modelpass.types import (
    AudioBlock,
    AuthMode,
    DocumentBlock,
    Message,
    Role,
    TerminalEvent,
    TerminalStatus,
    TextBlock,
)
from test_adapter_openai_appserver import (
    ScriptedAppServer,
    _RefusingInjectItems,
    adapter_for,
    exploding_spawn,
    inject_script,
    request_for,
    script_for,
    turn_completed,
)
from test_document_blocks import ENV, _api_connection, _connection_for
from test_sdk_images import PNG

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
SCHEMA_FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "appserver"
    / "user-input-schema-0.177.3-2026-12-14.json"
)


def image(data: bytes = PNG, media_type: str = "image/png") -> DocumentBlock:
    return DocumentBlock(data=data, media_type=media_type, title="the-answer-is-e4")


class Recording(ScriptedAppServer):
    """Reads each ``localImage`` file back at ``turn/start``, as Codex would."""

    def __init__(self, script: Any) -> None:
        super().__init__(script)
        self.files: dict[str, bytes] = {}

    def on_write(self, text: str) -> None:
        message = json.loads(text)
        if message.get("method") == "turn/start":
            for item in message["params"]["input"]:
                if item["type"] == "localImage":
                    self.files[item["path"]] = Path(item["path"]).read_bytes()
        super().on_write(text)


def image_request(*blocks: Any, **kwargs: Any):
    return request_for((Message(Role.USER, list(blocks)),), **kwargs)


def bridge_over(tmp_path, adapter: OpenAIAdapter) -> tuple[Bridge, list[Any]]:
    """A bridge on the real adapter, and the preflights it was asked for."""
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(_connection_for(Runtime.OPENAI_SDK))
    preflights: list[Any] = []

    def preflight(request: Any) -> Receipt:
        preflights.append(request)
        return Receipt(
            connection=request.connection.name,
            runtime=request.connection.runtime,
            requested_auth_mode=request.connection.auth_mode,
            detected_auth_mode=request.connection.auth_mode,
        )

    adapter.preflight = preflight  # type: ignore[method-assign]
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={Runtime.OPENAI_SDK: adapter},
        env=dict(ENV),
    )
    return bridge, preflights


def unlaunchable() -> OpenAIAdapter:
    return OpenAIAdapter(
        codex_bin="C:/codex/codex.exe", spawn=exploding_spawn, app_server_spawn=exploding_spawn
    )


# --- 1. the turn carries the picture ------------------------------------------------


def test_the_app_server_turn_carries_local_image_items_in_block_order(tmp_path):
    server = Recording(script_for())
    adapter, _ = adapter_for(server)
    bridge, _ = bridge_over(tmp_path, adapter)
    events = list(
        bridge.chat(
            connection="api",
            message=[
                TextBlock("Before: "),
                image(),
                TextBlock("After: "),
                image(JPEG, "image/jpeg"),
                TextBlock("What moved?"),
            ],
            expect_auth_mode=AuthMode.SUBSCRIPTION,
        )
    )
    assert events[-1].status is TerminalStatus.OK
    assert events[0].receipt.documents == 2
    items = server.params_of("turn/start")["input"]
    assert [i["type"] for i in items] == ["text", "localImage", "text", "localImage", "text"]
    assert [i["text"] for i in items if i["type"] == "text"] == [
        "Before: ",
        "After: ",
        "What moved?",
    ]
    paths = [i["path"] for i in items if i["type"] == "localImage"]
    assert [server.files[p] for p in paths] == [PNG, JPEG]
    assert [Path(p).name for p in paths] == ["image-1.png", "image-2.jpg"]
    assert all(os.path.isabs(p) for p in paths)
    assert Path(paths[0]).parent.name.startswith("modelpass-image-")
    # The model sees the path, never the caller's title.
    assert "the-answer-is-e4" not in json.dumps(items)
    # Gone with the run.
    assert not Path(paths[0]).parent.exists()


def test_the_item_modelpass_sends_is_the_protocols_local_image_variant():
    """The excerpt is 0.177.3's; 0.179.0-alpha.5.1 generates the same UserInput."""
    schema = json.loads(SCHEMA_FIXTURE.read_text(encoding="utf-8"))
    variants = {v["title"]: v for v in schema["UserInput"]["oneOf"]}
    local = variants["LocalImageUserInput"]
    assert local["properties"]["type"]["enum"] == ["localImage"]
    assert set(local["required"]) == {"path", "type"}
    (sent,) = app_server_turn_input((Message(Role.USER, [image()]),), (), ("C:/x/image-1.png",))
    assert sent == {"type": "localImage", "path": "C:/x/image-1.png"}


def test_images_and_audio_keep_their_own_paths_and_order():
    clip = AudioBlock(data=b"RIFF\x00\x00\x00\x00WAVE")
    message = Message(Role.USER, [image(), clip, TextBlock("q"), image()])
    assert app_server_turn_input((message,), ("a1",), ("i1", "i2")) == [
        {"type": "localImage", "path": "i1"},
        {"type": "localAudio", "path": "a1"},
        {"type": "text", "text": "q"},
        {"type": "localImage", "path": "i2"},
    ]


def test_a_path_count_that_does_not_match_the_images_raises_rather_than_drops():
    message = Message(Role.USER, [image(), TextBlock("q")])
    with pytest.raises(ValueError, match="an image is never dropped"):
        app_server_turn_input((message,))
    with pytest.raises(ValueError, match="an image is never dropped"):
        app_server_input_items((message,))
    with pytest.raises(ValueError, match="carries no image"):
        app_server_turn_input((Message(Role.USER, "q"),), (), ("stray",))


def test_the_labelled_fallback_still_carries_the_image():
    """A build that refuses thread/inject_items gets the labels, and the picture."""
    server = _RefusingInjectItems(inject_script())
    adapter, _ = adapter_for(server)
    messages = (
        Message(Role.USER, "first move?"),
        Message(Role.ASSISTANT, "e4"),
        Message(Role.USER, [TextBlock("and now?"), image()]),
    )
    list(adapter.run(request_for(messages)))
    items = server.params_of("turn/start")["input"]
    assert items[:3] == [
        {"type": "text", "text": "User: first move?"},
        {"type": "text", "text": "Assistant: e4"},
        {"type": "text", "text": "User: and now?"},
    ]
    assert [i["type"] for i in items[3:]] == ["localImage"]


@pytest.fixture
def written(monkeypatch) -> list[str]:
    """Every image file a run writes, so a test can check it is gone."""
    paths: list[str] = []
    real = openai_module._write_run_images

    def spy(messages: Any):
        folder, made = real(messages)
        paths.extend(made)
        return folder, made

    monkeypatch.setattr(openai_module, "_write_run_images", spy)
    return paths


def test_the_files_go_when_the_run_raises(written):
    server = ScriptedAppServer({**script_for(), "thread/start": ({"thread": {}}, [])})
    adapter, _ = adapter_for(server)
    with pytest.raises(Exception, match="without a thread id"):
        list(adapter.run(image_request(image(), TextBlock("q"))))
    assert written and not any(Path(p).exists() for p in written)


def test_the_files_go_when_the_caller_abandons_the_stream(written):
    adapter, _ = adapter_for(ScriptedAppServer(script_for()))
    events = adapter.run(image_request(image(), TextBlock("q")))
    next(events)
    assert written and all(Path(p).exists() for p in written)
    events.close()
    assert not any(Path(p).exists() for p in written)


def test_a_text_run_writes_no_image_files():
    assert openai_module._write_run_images((Message(Role.USER, "q"),)) == (None, ())


# --- 2. only images, only now, only ones Codex reads ----------------------------------


@pytest.mark.parametrize(
    ("block", "said"),
    [
        (DocumentBlock(data=b"%PDF-1.4 x"), "application/pdf"),
        (DocumentBlock(data=b"notes", media_type="text/plain"), "text/plain"),
        (image(b"II*\x00rest", "image/tiff"), "Codex drops the picture"),
        (image(b"<svg/>", "image/svg+xml"), "Codex drops the picture"),
        # By its bytes, not by what it is called.
        (image(b"II*\x00rest", "image/png"), "Codex drops the picture"),
    ],
    ids=["pdf", "text", "tiff", "svg", "tiff-called-png"],
)
def test_what_codex_cannot_carry_is_refused_before_anything_runs(tmp_path, block, said):
    bridge, preflights = bridge_over(tmp_path, unlaunchable())
    with pytest.raises(CapabilityNotSupported) as excinfo:
        list(bridge.chat(connection="api", message=[block, TextBlock("q")]))
    assert excinfo.value.capability == "document_input"
    assert excinfo.value.runtime == "openai-sdk"
    assert said in str(excinfo.value)
    assert preflights == []
    assert not bridge.run_log.path.exists()


@pytest.mark.parametrize(
    ("data", "suffix"),
    [
        (PNG, ".png"),
        (JPEG, ".jpg"),
        (b"GIF89a..", ".gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", ".webp"),
        (b"BM....", ".bmp"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", None),
    ],
)
def test_the_suffix_comes_from_the_bytes(data, suffix):
    assert openai_module._image_suffix(data) == suffix


def test_an_image_in_history_is_refused_with_its_own_message(tmp_path):
    history = [Message(Role.USER, [image(), TextBlock("q1")]), Message(Role.ASSISTANT, "a1")]
    bridge, preflights = bridge_over(tmp_path, unlaunchable())
    with pytest.raises(CapabilityNotSupported, match="an image in history"):
        bridge.ask("api", "and now?", history=history)
    assert preflights == []
    messages = (*history, Message(Role.USER, "and now?"))
    for door in (app_server_history_items, app_server_input_items, app_server_turn_input):
        with pytest.raises(CapabilityNotSupported, match="an image in history"):
            door(messages)


def test_the_exec_transport_has_no_document_channel(tmp_path):
    adapter = unlaunchable()
    bridge, preflights = bridge_over(tmp_path, adapter)
    options = {"transport": TRANSPORT_EXEC}
    with pytest.raises(CapabilityNotSupported, match="document_input"):
        bridge.ask("api", [image(), TextBlock("q")], options=options)
    assert preflights == []
    assert adapter.support_for(Capability.DOCUMENT_INPUT, options) is Support.UNSUPPORTED
    assert adapter.support_for(Capability.DOCUMENT_INPUT, {}) is None
    # The second lock, for a caller who drives the adapter directly.
    with pytest.raises(CapabilityNotSupported, match="document_input"):
        adapter.run(image_request(image(), TextBlock("q"), options=options))


def test_a_failover_onto_codex_refuses_a_pdf_before_it_runs(tmp_path):
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(
        replace(
            _api_connection(),
            guards=Guards(on_quota_exhausted=QuotaPolicy(QuotaAction.FAILOVER, "sub")),
        )
    )
    store.add(replace(_connection_for(Runtime.OPENAI_SDK), name="sub"))
    exhausted = TerminalEvent(
        status=TerminalStatus.QUOTA_EXHAUSTED,
        connection="",
        runtime=Runtime.ANTHROPIC_API,
        auth_mode=AuthMode.API_KEY,
        reason="allowance exhausted",
    )
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={
            Runtime.ANTHROPIC_API: FakeAdapter([exhausted], runtime=Runtime.ANTHROPIC_API),
            Runtime.OPENAI_SDK: unlaunchable(),
        },
        env=dict(ENV),
    )
    pdf = DocumentBlock(data=b"%PDF-1.4 x")
    end = list(bridge.chat(connection="api", message=[pdf, TextBlock("q")]))[-1]
    assert end.status is TerminalStatus.QUOTA_EXHAUSTED
    assert "failover to 'sub' could not run" in (end.reason or "")
    assert "application/pdf" in (end.reason or "")


# --- 3. everything else is any call's -------------------------------------------------


def test_a_schema_with_an_image_goes_out_as_output_schema():
    schema = {
        "type": "object",
        "properties": {"colour": {"type": "string"}},
        "required": ["colour"],
        "additionalProperties": False,
    }
    server = ScriptedAppServer(script_for())
    adapter, _ = adapter_for(server)
    list(adapter.run(image_request(image(), TextBlock("What colour?"), schema=schema)))
    params = server.params_of("turn/start")
    assert params["outputSchema"] == schema
    assert [i["type"] for i in params["input"]] == ["localImage", "text"]


def test_an_image_run_is_logged_as_subscription_and_nothing_carries_the_bytes(tmp_path):
    adapter, _ = adapter_for(ScriptedAppServer(script_for()))
    bridge, _ = bridge_over(tmp_path, adapter)
    events = list(bridge.chat(connection="api", message=[image(), TextBlock("q")]))
    assert events[-1].auth_mode is AuthMode.SUBSCRIPTION
    log = bridge.run_log.path.read_text("utf-8")
    row = json.loads(log.splitlines()[-1])
    assert row["connection"] == "api" and row["auth_mode"] == "subscription"
    encoded = base64.b64encode(PNG).decode("ascii")
    assert encoded not in log
    assert encoded not in json.dumps([e.to_dict() for e in events])


def test_expect_auth_mode_still_fails_closed_with_an_image(tmp_path):
    bridge, _ = bridge_over(tmp_path, unlaunchable())
    with pytest.raises(AuthModeMismatch):
        list(
            bridge.chat(
                connection="api",
                message=[image(), TextBlock("q")],
                expect_auth_mode=AuthMode.API_KEY,
            )
        )


def test_a_vendor_refusal_is_a_terminal_not_an_exception(tmp_path):
    failed = turn_completed("failed", {"message": "Invalid image data"})
    adapter, _ = adapter_for(ScriptedAppServer(script_for([failed])))
    bridge, _ = bridge_over(tmp_path, adapter)
    end = list(bridge.chat(connection="api", message=[image(), TextBlock("q")]))[-1]
    assert end.status is TerminalStatus.ERROR
    assert "Invalid image data" in (end.reason or "")


def test_the_cell_says_images_and_nothing_else():
    registry = CapabilityRegistry()
    assert registry.support(Runtime.OPENAI_SDK, Capability.DOCUMENT_INPUT) is Support.SUPPORTED
    note = registry.note(Runtime.OPENAI_SDK, Capability.DOCUMENT_INPUT) or ""
    assert "2026-12-21" in note and "0.179.0-alpha.5.1" in note
    assert "image/*" in note and "application/pdf" in note and "localImage" in note
    assert "test_the_app_server_turn_carries_local_image_items_in_block_order" in note
