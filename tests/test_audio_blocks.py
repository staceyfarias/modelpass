"""Audio files as message content (2026-12-14).

The consumer that asked: a music tool wants a model to *listen* -- to a test
sound, to passages of a song, to a whole take. A spike on 2026-12-14 proved the
route by monkeypatching the Codex app-server turn input: a ``localAudio`` item
beside the text reached ``gpt-6.3-astra`` on an ``openai-sdk`` subscription
connection, and the model described what it heard. This file holds what replaced
the monkeypatch.

Six promises, each held here:

1. **The block is its own type.** :class:`AudioBlock` is a sibling of
   :class:`DocumentBlock`, not a kind of one, so no adapter's document channel
   can pick it up by ``isinstance``. Raw bytes, an ``audio/`` media type, a
   title for records; ``repr`` and ``summary()`` never carry the bytes; user
   messages only; no characters in ``.text`` or ``.flat_text``.
2. **Refused, never dropped.** Every runtime but ``openai-sdk`` has no audio
   channel; the bridge refuses before preflight and every flattening adapter
   refuses again if a block reaches it by another door. ``openai-sdk`` with
   ``transport="exec"`` is refused the same way.
3. **The app-server turn carries it.** Each block is written unaltered to a
   run-scoped file under a neutral name, sent as a ``localAudio`` item in block
   order, and the files are gone when the run ends -- on success, on a raise
   and on an abandoned stream. The item shape is held against the protocol
   schema the shipped binary generates.
4. **History audio is refused**, because the history channels on this route
   carry text, and a replay without the audio would answer a different question.
5. **Too large is refused before the turn**, against the vendor's observed
   52,428,800-character data-URL limit, with the limit, the size and the fact
   that modelpass does not alter audio in the message.
6. **Records carry counts, never bytes**: the receipt counts audio and its
   bytes, nothing written carries the file, and a durable conversation refuses
   audio as it refuses documents.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import pytest

from modelpass import AudioBlock
from modelpass import AudioTooLarge as ExportedAudioTooLarge
from modelpass.adapters.anthropic import split_messages
from modelpass.adapters.anthropic_api import conversation_param
from modelpass.adapters.base import RunRequest, refuse_audio
from modelpass.adapters.google_api import flatten as google_flatten
from modelpass.adapters.google_api import turn_parts
from modelpass.adapters.openai import (
    APP_SERVER_AUDIO_DATA_URL_LIMIT,
    INJECT_ITEMS_METHOD,
    TRANSPORT_EXEC,
    OpenAIAdapter,
    app_server_audio_data_url_chars,
    app_server_history_items,
    app_server_input_items,
    app_server_turn_input,
    check_app_server_audio,
)
from modelpass.adapters.openai_api import flatten as openai_flatten
from modelpass.adapters.openai_api import turn_content
from modelpass.bridge import Bridge
from modelpass.capabilities import Capability, CapabilityRegistry, Support
from modelpass.errors import AudioTooLarge, CapabilityNotSupported, ConversationError
from modelpass.preflight import plan_launch
from modelpass.retry import Retryable
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import (
    DocumentBlock,
    Message,
    Role,
    TerminalStatus,
    TextBlock,
    TextDeltaEvent,
    count_cache_breakpoints,
    normalize_content,
)
from test_adapter_openai_appserver import (
    ScriptedAppServer,
    _RefusingInjectItems,
    adapter_for,
    exploding_spawn,
    inject_script,
    request_for,
    script_for,
)
from test_document_blocks import (
    ENV,
    PDF,
    _api_connection,
    _bridge,
    _connection_for,
)

#: Bytes that sit inside the "audio" so a copy of it anywhere is findable.
MARKER = b"MODELPASS-AUDIO-MARKER-91C2"
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + MARKER + b"\x00" * 64
WAV_B64 = base64.b64encode(WAV).decode("ascii")
SCHEMA_FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "appserver"
    / "user-input-schema-0.177.3-2026-12-14.json"
)


def clip(data: bytes = WAV, **kwargs: Any) -> AudioBlock:
    return AudioBlock(data=data, **{"title": "take-3-final", **kwargs})



# --- 1. the block -----------------------------------------------------------------


def test_the_block_is_exported_and_is_not_a_document():
    from modelpass.types import AudioBlock as TypesAudioBlock

    assert AudioBlock is TypesAudioBlock
    assert ExportedAudioTooLarge is AudioTooLarge
    block = clip()
    assert block.type == "audio"
    assert block.media_type == "audio/wav"
    # The safety property: no document channel can take it by isinstance.
    assert not isinstance(block, DocumentBlock)
    assert not issubclass(AudioBlock, DocumentBlock)
    assert block.cache_control is None


def test_construction_validates_data_media_type_and_title():
    assert AudioBlock(data=bytearray(WAV)).data == WAV
    with pytest.raises(TypeError, match="AudioBlock data must be bytes"):
        AudioBlock(data="not bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        AudioBlock(data=b"")
    for bad in ("application/pdf", "wav", "", "text/plain"):
        with pytest.raises(ValueError, match="must be an audio type"):
            AudioBlock(data=WAV, media_type=bad)
    with pytest.raises(TypeError, match="title must be str or None"):
        AudioBlock(data=WAV, title=3)  # type: ignore[arg-type]
    assert AudioBlock(data=WAV, media_type="audio/mpeg").media_type == "audio/mpeg"


def test_from_path_reads_the_file_and_titles_it_by_its_stem(tmp_path):
    path = tmp_path / "night-bus.wav"
    path.write_bytes(WAV)
    block = AudioBlock.from_path(path)
    assert block.data == WAV
    assert block.title == "night-bus"
    assert block.media_type in ("audio/wav", "audio/x-wav")
    assert AudioBlock.from_path(path, title="t", media_type="audio/wav").title == "t"
    unknown = tmp_path / "clip.nosuchsuffix"
    unknown.write_bytes(WAV)
    with pytest.raises(ValueError, match="pass media_type="):
        AudioBlock.from_path(unknown)
    # A suffix the table reads as something other than audio is refused too.
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(PDF)
    with pytest.raises(ValueError, match="must be an audio type"):
        AudioBlock.from_path(pdf)


def test_to_dict_and_coerce_round_trip_with_type_audio():
    block = clip()
    wire = block.to_dict()
    assert wire == {
        "type": "audio",
        "source": {"type": "base64", "media_type": "audio/wav", "data": WAV_B64},
        "title": "take-3-final",
    }
    assert "\n" not in wire["source"]["data"]
    assert AudioBlock.coerce(wire) == block
    assert AudioBlock.coerce(block) is block
    untitled = AudioBlock(data=WAV)
    assert "title" not in untitled.to_dict()
    assert AudioBlock.coerce(untitled.to_dict()) == untitled


def test_coerce_refuses_what_it_would_otherwise_have_to_drop():
    wire = clip().to_dict()
    with pytest.raises(ValueError, match="does not carry these audio block keys: format"):
        AudioBlock.coerce({**wire, "format": "wav"})
    with pytest.raises(ValueError, match="source must be base64"):
        AudioBlock.coerce({**wire, "source": {"type": "url", "url": "https://x"}})
    with pytest.raises(ValueError, match="not valid base64"):
        AudioBlock.coerce({**wire, "source": {**wire["source"], "data": "@@@"}})
    with pytest.raises(TypeError, match="must be a base64 str"):
        AudioBlock.coerce({**wire, "source": {**wire["source"], "data": b"x"}})
    with pytest.raises(ValueError, match="has type 'audio'"):
        AudioBlock.coerce({**wire, "type": "document"})
    with pytest.raises(TypeError):
        AudioBlock.coerce("audio")  # type: ignore[arg-type]


def test_repr_and_summary_name_the_file_and_never_carry_it():
    block = clip()
    text = repr(block)
    assert "take-3-final" in text and block.sha256 in text and str(len(WAV)) in text
    assert WAV_B64 not in text and MARKER.decode() not in text
    assert block.summary() == {
        "type": "audio",
        "media_type": "audio/wav",
        "title": "take-3-final",
        "bytes": len(WAV),
        "sha256": block.sha256,
    }
    assert WAV_B64 not in json.dumps(block.summary())


def test_message_content_dispatches_audio_and_text_never_includes_it():
    content = normalize_content([TextBlock("before "), clip().to_dict(), "after"])
    assert isinstance(content, tuple) and isinstance(content[1], AudioBlock)
    message = Message(Role.USER, [TextBlock("before "), clip(), TextBlock("after")])
    assert message.audio == (clip(),)
    assert message.documents == ()
    assert message.text == "before after"
    assert message.flat_text == "before \n\nafter"
    assert message.cache_breakpoints == 0
    assert count_cache_breakpoints(message.content) == 0
    # The mapping form survives a Message round trip.
    assert Message.coerce(message.to_dict()) == message
    # A document and audio side by side keep their own channels.
    both = Message(Role.USER, [DocumentBlock(data=PDF), clip(), TextBlock("q")])
    assert len(both.documents) == 1 and len(both.audio) == 1


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.ASSISTANT])
def test_audio_is_refused_outside_a_user_message(role):
    with pytest.raises(ValueError, match="audio block can only be sent in a user message"):
        Message(role, [clip(), TextBlock("x")])


# --- 2. refused on every runtime that cannot carry it --------------------------------


@pytest.mark.parametrize(
    "runtime",
    # ``typesafe-api`` has no chat at all, so a chat call there is refused on
    # the ``chat`` cell before the audio one is reached (tests/test_decisions.py).
    [r for r in Runtime if r not in (Runtime.OPENAI_SDK, Runtime.TYPESAFE_API)],
    ids=lambda r: r.value,
)
def test_a_runtime_with_no_audio_channel_refuses_before_any_network(tmp_path, runtime):
    bridge, fake = _bridge(tmp_path, _connection_for(runtime))
    with pytest.raises(CapabilityNotSupported) as excinfo:
        list(bridge.chat(connection="api", message=[clip(), TextBlock("What is this?")]))
    assert excinfo.value.capability == "audio_input"
    assert excinfo.value.runtime == runtime.value
    assert "never flattened, never dropped" in str(excinfo.value)
    assert fake.preflights == [] and fake.requests == []
    assert not bridge.run_log.path.exists()


def test_openai_sdk_on_the_exec_transport_is_refused_before_anything_launches(tmp_path):
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(_connection_for(Runtime.OPENAI_SDK))
    adapter = OpenAIAdapter(
        codex_bin="C:/codex/codex.exe", spawn=exploding_spawn, app_server_spawn=exploding_spawn
    )
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={Runtime.OPENAI_SDK: adapter},
        env=dict(ENV),
    )
    with pytest.raises(CapabilityNotSupported) as excinfo:
        bridge.ask(
            "api", [clip(), TextBlock("q")], options={"transport": TRANSPORT_EXEC}
        )
    assert excinfo.value.capability == "audio_input"
    assert adapter.support_for(Capability.AUDIO_INPUT, {"transport": "exec"}) is (
        Support.UNSUPPORTED
    )
    assert adapter.support_for(Capability.AUDIO_INPUT, {}) is None
    # The second lock, for a caller who drives the adapter directly.
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        adapter.run(
            request_for(
                (Message(Role.USER, [clip(), TextBlock("q")]),),
                options={"transport": TRANSPORT_EXEC},
            )
        )


def test_the_flattening_adapters_refuse_audio_handed_to_them_directly():
    """The second lock: no adapter without a channel joins a file into nothing."""
    blocks = (clip(), TextBlock("q"))
    with pytest.raises(CapabilityNotSupported, match=r"google-api.*audio_input"):
        google_flatten(blocks)
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        turn_parts((DocumentBlock(data=PDF), *blocks))
    with pytest.raises(CapabilityNotSupported, match=r"openai-api.*audio_input"):
        openai_flatten(blocks)
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        turn_content(blocks)
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        turn_content((DocumentBlock(data=PDF), *blocks))
    with pytest.raises(CapabilityNotSupported, match="openai-compatible"):
        openai_flatten(blocks, runtime=Runtime.OPENAI_COMPATIBLE)
    with pytest.raises(CapabilityNotSupported, match=r"anthropic-sdk.*audio_input"):
        split_messages((Message(Role.USER, list(blocks)),))
    conn = _api_connection()
    api_request = RunRequest(
        connection=conn,
        messages=(Message(Role.USER, list(blocks)),),
        plan=plan_launch(conn, {}),
    )
    with pytest.raises(CapabilityNotSupported, match=r"anthropic-api.*audio_input"):
        conversation_param(api_request)
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        refuse_audio(Runtime.GOOGLE_SDK, [Message(Role.USER, list(blocks))])
    # Text is untouched by the lock.
    refuse_audio(Runtime.GOOGLE_SDK, [Message(Role.USER, "fine"), TextBlock("x")])
    assert openai_flatten((TextBlock("a"), TextBlock("b"))) == "a\n\nb"


# --- 3. the app-server turn carries it ------------------------------------------------


def test_the_app_server_turn_carries_local_audio_items_in_block_order():
    first, second = clip(title="a"), clip(data=WAV + b"2", title="b")
    message = Message(
        Role.USER,
        [TextBlock("Compare "), TextBlock("these: "), first, TextBlock("and"), second],
    )
    assert app_server_turn_input((message,), ("/tmp/x/audio-1.wav", "/tmp/x/audio-2.wav")) == [
        {"type": "text", "text": "Compare these: "},
        {"type": "localAudio", "path": "/tmp/x/audio-1.wav"},
        {"type": "text", "text": "and"},
        {"type": "localAudio", "path": "/tmp/x/audio-2.wav"},
    ]
    # Audio first, text after: the order is the caller's.
    opening = Message(Role.USER, [first, TextBlock("What is this?")])
    assert app_server_turn_input((opening,), ("p1",)) == [
        {"type": "localAudio", "path": "p1"},
        {"type": "text", "text": "What is this?"},
    ]
    # A text turn is the one item it always was.
    text = Message(Role.USER, [TextBlock("a"), TextBlock("b")])
    assert app_server_turn_input((text,)) == [{"type": "text", "text": "ab"}]


def test_a_path_count_that_does_not_match_the_audio_raises_rather_than_drops():
    message = Message(Role.USER, [clip(), TextBlock("q")])
    with pytest.raises(ValueError, match="never dropped"):
        app_server_turn_input((message,))
    with pytest.raises(ValueError, match="carries no audio block"):
        app_server_turn_input((Message(Role.USER, "q"),), ("stray",))
    with pytest.raises(ValueError, match="never dropped"):
        app_server_input_items((message,))


def test_the_item_modelpass_sends_is_the_protocols_local_audio_variant():
    """Held against the schema codex-cli 0.177.3 generates (read 2026-12-14)."""
    schema = json.loads(SCHEMA_FIXTURE.read_text(encoding="utf-8"))
    assert schema["TurnStartParams.properties.input"]["items"] == {
        "$ref": "#/definitions/UserInput"
    }
    variants = {v["title"]: v for v in schema["UserInput"]["oneOf"]}
    local = variants["LocalAudioUserInput"]
    assert local["properties"]["type"]["enum"] == ["localAudio"]
    assert set(local["required"]) == {"path", "type"}
    assert "AudioUserInput" in variants  # the url/fileId sibling modelpass does not send
    sent = app_server_turn_input((Message(Role.USER, [clip()]),), ("C:/x/audio-1.wav",))
    assert sent == [{"type": "localAudio", "path": "C:/x/audio-1.wav"}]
    assert set(sent[0]) == set(local["properties"])


class _Recording(ScriptedAppServer):
    """Reads each ``localAudio`` file back at ``turn/start``, as Codex would."""

    def __init__(self, script):
        super().__init__(script)
        self.files: dict[str, bytes] = {}

    def on_write(self, text: str) -> None:
        message = json.loads(text)
        if message.get("method") == "turn/start":
            for item in message["params"]["input"]:
                if item["type"] == "localAudio":
                    self.files[item["path"]] = Path(item["path"]).read_bytes()
        super().on_write(text)


def _audio_request(*blocks: Any, **kwargs: Any) -> RunRequest:
    return request_for((Message(Role.USER, list(blocks)),), **kwargs)


def test_the_files_hold_the_bytes_unaltered_under_neutral_names_and_go_when_the_run_ends():
    server = _Recording(script_for())
    adapter, _ = adapter_for(server)
    second = clip(data=WAV + b"second", title="b")
    events = list(adapter.run(_audio_request(TextBlock("Listen: "), clip(), second)))

    assert events[-1].status is TerminalStatus.OK
    items = server.params_of("turn/start")["input"]
    assert [i["type"] for i in items] == ["text", "localAudio", "localAudio"]
    paths = [i["path"] for i in items if i["type"] == "localAudio"]
    assert [Path(p).name for p in paths] == ["audio-1.wav", "audio-2.wav"]
    assert all(os.path.isabs(p) for p in paths)
    assert "take-3-final" not in json.dumps(items)  # the title never reaches the model
    assert [server.files[p] for p in paths] == [WAV, WAV + b"second"]
    assert Path(paths[0]).parent.name.startswith("modelpass-audio-")
    # Gone with the run.
    assert not any(Path(p).exists() for p in paths)
    assert not Path(paths[0]).parent.exists()


def _spy_on_written(monkeypatch) -> list[str]:
    """Record every audio file a run writes, so a test can check it is gone."""
    from modelpass.adapters import openai as openai_module

    written: list[str] = []
    real = openai_module._write_run_audio

    def spy(messages):
        folder, paths = real(messages)
        written.extend(paths)
        return folder, paths

    monkeypatch.setattr(openai_module, "_write_run_audio", spy)
    return written


def test_the_files_go_when_the_run_raises(monkeypatch):
    written = _spy_on_written(monkeypatch)
    server = ScriptedAppServer({**script_for(), "thread/start": ({"thread": {}}, [])})
    adapter, _ = adapter_for(server)
    with pytest.raises(Exception, match="without a thread id"):
        list(adapter.run(_audio_request(clip(), TextBlock("q"))))
    assert written and not any(Path(p).exists() for p in written)


def test_the_files_go_when_the_caller_abandons_the_stream(monkeypatch):
    written = _spy_on_written(monkeypatch)
    server = ScriptedAppServer(script_for())
    adapter, _ = adapter_for(server)
    events = adapter.run(_audio_request(clip(), TextBlock("q")))
    next(events)
    assert written and all(Path(p).exists() for p in written)
    events.close()
    assert not any(Path(p).exists() for p in written)


def test_a_text_run_writes_no_audio_files(monkeypatch):
    from modelpass.adapters import openai as openai_module

    assert openai_module._write_run_audio((Message(Role.USER, "q"),)) == (None, ())
    server = ScriptedAppServer(script_for())
    adapter, _ = adapter_for(server)
    list(adapter.run(request_for()))
    assert server.params_of("turn/start")["input"] == [
        {"type": "text", "text": "Reply with exactly OK"}
    ]


def test_output_schema_rides_beside_audio(tmp_path):
    schema = {
        "type": "object",
        "properties": {"heard": {"type": "boolean"}},
        "required": ["heard"],
        "additionalProperties": False,
    }
    server = ScriptedAppServer(script_for())
    adapter, _ = adapter_for(server)
    list(adapter.run(_audio_request(clip(), TextBlock("q"), schema=schema)))
    params = server.params_of("turn/start")
    assert params["outputSchema"] == schema
    assert params["input"][0]["type"] == "localAudio"


def test_the_labelled_fallback_still_carries_the_audio():
    """A build that refuses thread/inject_items gets the labels, and the audio."""
    server = _RefusingInjectItems(inject_script())
    adapter, _ = adapter_for(server)
    messages = (
        Message(Role.USER, "My song reads -6.4 LUFS."),
        Message(Role.ASSISTANT, "Got it."),
        Message(Role.USER, [TextBlock("Does this one?"), clip()]),
    )
    list(adapter.run(request_for(messages)))
    items = server.params_of("turn/start")["input"]
    assert items[:3] == [
        {"type": "text", "text": "User: My song reads -6.4 LUFS."},
        {"type": "text", "text": "Assistant: Got it."},
        {"type": "text", "text": "User: Does this one?"},
    ]
    assert items[3]["type"] == "localAudio"
    assert len(items) == 4
    assert server.sent(INJECT_ITEMS_METHOD)
    opening = Message(Role.USER, [clip(), TextBlock("q")])
    assert app_server_input_items((Message(Role.ASSISTANT, "a"), opening), ("p",)) == [
        {"type": "text", "text": "Assistant: a"},
        {"type": "text", "text": "User:"},
        {"type": "localAudio", "path": "p"},
        {"type": "text", "text": "q"},
    ]


# --- 4. history audio is refused -----------------------------------------------------


def test_audio_in_a_history_turn_is_refused_before_anything_launches():
    history = (
        Message(Role.USER, [clip(), TextBlock("first listen")]),
        Message(Role.ASSISTANT, "It is a guitar."),
        Message(Role.USER, "And the tempo?"),
    )
    adapter = OpenAIAdapter(
        codex_bin="C:/codex/codex.exe", spawn=exploding_spawn, app_server_spawn=exploding_spawn
    )
    with pytest.raises(CapabilityNotSupported, match="only in the message being sent now"):
        adapter.run(request_for(history))
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        app_server_history_items(history)
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        app_server_input_items(history)


def test_the_bridge_refuses_history_audio_before_preflight(tmp_path):
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(_connection_for(Runtime.OPENAI_SDK))
    adapter = OpenAIAdapter(
        codex_bin="C:/codex/codex.exe", spawn=exploding_spawn, app_server_spawn=exploding_spawn
    )
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={Runtime.OPENAI_SDK: adapter},
        env=dict(ENV),
    )
    with pytest.raises(CapabilityNotSupported, match="only in the message being sent now"):
        bridge.ask(
            "api",
            "and the tempo?",
            history=[Message(Role.USER, [clip()]), Message(Role.ASSISTANT, "a guitar")],
        )
    assert not bridge.run_log.path.exists()


# --- 5. too large is refused before the turn -----------------------------------------


def _largest_that_fits() -> int:
    prefix = len("data:audio/wav;base64,")
    return (APP_SERVER_AUDIO_DATA_URL_LIMIT - prefix) // 4 * 3


def test_the_limit_is_the_vendors_observed_number_and_the_size_is_computed_exactly():
    assert APP_SERVER_AUDIO_DATA_URL_LIMIT == 52_428_800
    for size in (1, 2, 3, 4, 1000, 1001):
        block = AudioBlock(data=b"\x01" * size)
        built = f"data:audio/wav;base64,{base64.b64encode(block.data).decode()}"
        assert app_server_audio_data_url_chars(block) == len(built)


def test_a_block_over_the_limit_is_refused_and_one_at_the_limit_is_not():
    fits = AudioBlock(data=bytes(_largest_that_fits()), title="whole-song")
    assert app_server_audio_data_url_chars(fits) <= APP_SERVER_AUDIO_DATA_URL_LIMIT
    check_app_server_audio((Message(Role.USER, [fits]),))
    over = AudioBlock(data=bytes(_largest_that_fits() + 1), title="whole-song")
    with pytest.raises(AudioTooLarge) as excinfo:
        check_app_server_audio((Message(Role.USER, [over]),))
    error = excinfo.value
    assert isinstance(error, CapabilityNotSupported)
    assert error.capability == "audio_input" and error.runtime == "openai-sdk"
    assert error.limit == APP_SERVER_AUDIO_DATA_URL_LIMIT
    assert error.size == app_server_audio_data_url_chars(over)
    message = str(error)
    assert "52,428,800" in message
    assert f"{error.size:,}" in message
    assert "does not alter audio" in message
    assert error.retryable is Retryable.NO


def test_too_large_is_refused_by_the_bridge_before_preflight(tmp_path):
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(_connection_for(Runtime.OPENAI_SDK))
    adapter = OpenAIAdapter(
        codex_bin="C:/codex/codex.exe", spawn=exploding_spawn, app_server_spawn=exploding_spawn
    )
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={Runtime.OPENAI_SDK: adapter},
        env=dict(ENV),
    )
    over = AudioBlock(data=bytes(_largest_that_fits() + 1))
    with pytest.raises(AudioTooLarge):
        bridge.ask("api", [TextBlock("q"), over])
    assert not bridge.run_log.path.exists()


def test_a_type_with_no_file_suffix_is_refused_rather_than_sent_unnamed():
    odd = AudioBlock(data=WAV, media_type="audio/x-modelpass-unknown")
    with pytest.raises(CapabilityNotSupported, match="no file suffix"):
        check_app_server_audio((Message(Role.USER, [odd]),))


# --- 6. receipts, the run log, conversations ------------------------------------------


def test_the_receipt_counts_audio_and_bytes_and_nothing_written_carries_the_file(tmp_path):
    bridge, fake = _bridge(
        tmp_path,
        _connection_for(Runtime.OPENAI_SDK),
        script=[TextDeltaEvent("a guitar")],
    )
    events = list(bridge.chat(connection="api", message=[clip(), TextBlock("What is it?")]))
    receipt = events[0].receipt
    assert receipt.audio == 1 and receipt.audio_bytes == len(WAV)
    assert receipt.documents == 0
    assert receipt.to_dict()["audio"] == 1
    assert receipt.to_dict()["audio_bytes"] == len(WAV)
    assert fake.requests[0].audio == (clip(),)
    serialized = json.dumps([e.to_dict() for e in events])
    assert WAV_B64 not in serialized and MARKER.decode() not in serialized
    written = [p for p in (tmp_path / "modelpass-home").rglob("*") if p.is_file()]
    assert bridge.run_log.path in written
    for path in written:
        content = path.read_bytes()
        assert WAV_B64.encode() not in content and MARKER not in content, path


def test_a_receipt_for_a_text_call_reports_no_audio(tmp_path):
    bridge, _ = _bridge(tmp_path, _api_connection(), script=[TextDeltaEvent("x")])
    receipt = bridge.preflight("api")
    assert receipt.audio == 0 and receipt.audio_bytes == 0


def test_a_managed_conversation_refuses_audio_rather_than_store_it(tmp_path):
    bridge, _ = _bridge(tmp_path, _connection_for(Runtime.OPENAI_SDK))
    conversations = bridge.conversations(tmp_path / "chats", application="listener")
    with pytest.raises(ConversationError, match="cannot hold audio"):
        conversations.create(
            connection="api",
            model="gpt-6.3-astra",
            seed_history=[
                Message(Role.USER, [clip(), TextBlock("q")]),
                Message(Role.ASSISTANT, "a"),
            ],
        )
    for path in (tmp_path / "chats").rglob("*"):
        if path.is_file():
            assert MARKER not in path.read_bytes()


# --- the capability cell and input_support ---------------------------------------------


def test_audio_input_is_supported_on_openai_sdk_only_with_dated_evidence():
    registry = CapabilityRegistry()
    assert Capability.AUDIO_INPUT.value == "audio_input"
    for runtime in Runtime:
        expected = (
            Support.SUPPORTED if runtime is Runtime.OPENAI_SDK else Support.UNSUPPORTED
        )
        assert registry.support(runtime, Capability.AUDIO_INPUT) is expected, runtime
        note = registry.note(runtime, Capability.AUDIO_INPUT) or ""
        assert "2026-12-14" in note, runtime
    note = registry.note(Runtime.OPENAI_SDK, Capability.AUDIO_INPUT) or ""
    assert "codex-cli 0.177.3" in note and "localAudio" in note
    assert "gpt-6.3-astra" in note
    assert "user-input-schema-0.177.3-2026-12-14.json" in note
    assert "test_the_app_server_turn_carries_local_audio_items_in_block_order" in note
    assert "does not document" in note
    other = registry.note(Runtime.OPENAI_API, Capability.AUDIO_INPUT) or ""
    assert "not known here" in other
    assert "test_a_runtime_with_no_audio_channel_refuses_before_any_network" in other
    # The document cells are untouched.
    assert registry.support(Runtime.OPENAI_SDK, Capability.DOCUMENT_INPUT) is (
        Support.UNSUPPORTED
    )


def test_input_support_says_whether_the_runtime_carries_audio(tmp_path):
    bridge, _ = _bridge(tmp_path, _connection_for(Runtime.OPENAI_SDK))
    support = bridge.input_support("api")
    assert support.carries_audio is True and support.carries_files is False
    assert support.to_dict()["carries_audio"] is True
    api_bridge, _ = _bridge(tmp_path / "api", _api_connection())
    support = api_bridge.input_support("api")
    assert support.carries_audio is False and support.carries_files is True


def test_the_happy_path_through_the_bridge_reaches_a_real_turn(tmp_path):
    """``Bridge.chat`` -> gate -> check_request -> receipt -> app-server turn."""
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(_connection_for(Runtime.OPENAI_SDK))
    server = _Recording(script_for())
    adapter, _ = adapter_for(server)
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={Runtime.OPENAI_SDK: adapter},
        env=dict(ENV),
    )
    adapter.preflight = lambda request: _ok_receipt(request)  # type: ignore[method-assign]
    events = list(bridge.chat(connection="api", message=[TextBlock("Hear: "), clip()]))
    assert events[0].receipt.audio == 1
    items = server.params_of("turn/start")["input"]
    assert items[0] == {"type": "text", "text": "Hear: "}
    assert server.files[items[1]["path"]] == WAV
    assert events[-1].status is TerminalStatus.OK


def _ok_receipt(request: RunRequest):
    from modelpass.preflight import Receipt

    return Receipt(
        connection=request.connection.name,
        runtime=request.connection.runtime,
        requested_auth_mode=request.connection.auth_mode,
        detected_auth_mode=request.connection.auth_mode,
    )
