"""Audio through the LangChain door: converted exactly or refused, never dropped (2026-12-14).

Found in review of the audio-input commit: ``_convert_content`` kept only text and
document parts, and any other part sent the whole list to ``_flatten_content``,
which joined the text and dropped the rest. Three audio spellings beside a text
part all came back as the text alone, so on ``openai-sdk`` the model would have
answered about a clip it never received.

What is held here:

1. **Four spellings convert, exactly**, each to the same :class:`AudioBlock`:
   modelpass's own ``AudioBlock.to_dict()``, LangChain's v1 audio part
   (``base64`` + ``mime_type``), LangChain's v0 part (``source_type: "base64"``,
   ``data``, ``mime_type``), and OpenAI's ``input_audio`` (``data`` +
   ``format``, typed ``audio/<format>`` as langchain-core 1.3.2's own OpenAI
   translator types it). Shapes read off the installed langchain-core 1.3.2 on
   2026-12-14.
2. **Every other audio spelling is refused** with a ``ValueError`` that says
   what converts: a URL, a file id, ``audio_url``, extra keys.
3. **The flatten guard catches any audio-typed part**, so an audio part beside a
   part modelpass has no block for (an image) raises instead of vanishing.
4. **End to end**: a ``HumanMessage`` carrying audio reaches the request as an
   ``AudioBlock`` in order.
"""

from __future__ import annotations

import base64

import pytest

pytest.importorskip("langchain_core", reason="needs the modelpass[langchain] extra")

from langchain_core.messages import HumanMessage

from modelpass.langchain_adapter import (
    ChatSubpass,
    _convert_content,
    _flatten_content,
)
from modelpass.types import AudioBlock, DocumentBlock, TextBlock, TextDeltaEvent
from test_langchain_adapter import codex_bridge

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"MODELPASS-LC-AUDIO" + b"\x00" * 32
B64 = base64.b64encode(WAV).decode("ascii")
TEXT = {"type": "text", "text": "What is this?"}

MODELPASS = AudioBlock(data=WAV).to_dict()
LC_V1 = {"type": "audio", "base64": B64, "mime_type": "audio/wav"}
LC_V1_WITH_ID = {**LC_V1, "id": "lc_123"}
LC_V0 = {"type": "audio", "source_type": "base64", "data": B64, "mime_type": "audio/wav"}
OPENAI = {"type": "input_audio", "input_audio": {"data": B64, "format": "wav"}}


# --- 1. the spellings that convert ---------------------------------------------------


@pytest.mark.parametrize(
    "part",
    [MODELPASS, LC_V1, LC_V1_WITH_ID, LC_V0, OPENAI],
    ids=["modelpass", "langchain-v1", "langchain-v1-id", "langchain-v0", "openai-input_audio"],
)
def test_each_exact_spelling_becomes_the_same_audio_block_in_order(part):
    converted = _convert_content([TEXT, part, "and after"])
    assert converted == (
        TextBlock("What is this?"),
        AudioBlock(data=WAV, media_type="audio/wav"),
        TextBlock("and after"),
    )


def test_input_audio_is_typed_by_its_format_as_langchain_types_it():
    mp3 = {"type": "input_audio", "input_audio": {"data": B64, "format": "mp3"}}
    (block,) = _convert_content([mp3])
    assert block == AudioBlock(data=WAV, media_type="audio/mp3")


def test_the_langchain_spellings_are_the_installed_packages_own():
    """The shapes above are langchain-core's, re-read on every run where it is installed."""
    from langchain_core.messages.content import AudioContentBlock, create_audio_block

    keys = set(AudioContentBlock.__annotations__)
    assert {"type", "id", "base64", "mime_type"} <= keys
    made = create_audio_block(base64=B64, mime_type="audio/wav")
    assert set(made) <= {"type", "id", "base64", "mime_type"}
    (block,) = _convert_content([dict(made)])
    assert block == AudioBlock(data=WAV, media_type="audio/wav")


def test_modelpass_blocks_in_a_langchain_list_are_carried_as_they_are():
    audio, doc = AudioBlock(data=WAV, title="t"), DocumentBlock(data=b"%PDF-1.4 x")
    assert _convert_content([TEXT, audio, doc]) == (TextBlock("What is this?"), audio, doc)


# --- 2. the spellings that are refused ------------------------------------------------


@pytest.mark.parametrize(
    "part",
    [
        {"type": "audio", "url": "https://example.com/a.wav", "mime_type": "audio/wav"},
        {"type": "audio", "file_id": "file-123"},
        {"type": "audio", "source_type": "url", "url": "https://example.com/a.wav"},
        {"type": "audio", "source_type": "id", "id": "file-123"},
        {**LC_V1, "extras": {"voice": "x"}},
        {**LC_V0, "cache_control": {"type": "ephemeral"}},
        {"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}},
        {"type": "input_audio", "input_audio": {"data": B64}},
        {"type": "input_audio", "input_audio": {"data": B64, "format": ""}},
        {"type": "input_audio", "input_audio": {"data": B64, "format": "wav", "x": 1}},
        {"type": "Audio", "base64": B64, "mime_type": "audio/wav"},
    ],
    ids=[
        "url",
        "file_id",
        "v0-url",
        "v0-id",
        "v1-extras",
        "v0-extra-key",
        "audio_url",
        "input_audio-no-format",
        "input_audio-empty-format",
        "input_audio-extra-key",
        "other-casing",
    ],
)
def test_every_other_audio_spelling_is_refused_not_dropped(part):
    with pytest.raises(ValueError, match="cannot carry this audio content part"):
        _convert_content([TEXT, part])


def test_bad_base64_and_a_missing_type_are_refused():
    with pytest.raises(ValueError, match="not valid base64"):
        _convert_content([{**LC_V1, "base64": "@@@"}])
    with pytest.raises(ValueError, match="must be an audio type"):
        _convert_content([{"type": "audio", "base64": B64}])


# --- 3. the flatten guard --------------------------------------------------------------


@pytest.mark.parametrize(
    "part",
    [MODELPASS, LC_V1, LC_V0, OPENAI, {"type": "audio_url", "audio_url": "x"},
     AudioBlock(data=WAV)],
    ids=["modelpass", "langchain-v1", "langchain-v0", "openai", "audio_url", "block"],
)
def test_the_flatten_guard_refuses_any_audio_beside_a_part_with_no_block(part):
    image = {"type": "image_url", "image_url": {"url": "https://example.com/i.png"}}
    with pytest.raises(ValueError, match="audio part"):
        _flatten_content([TEXT, part, image])
    with pytest.raises(ValueError, match="audio part"):
        _convert_content([TEXT, part, image])


def test_the_document_guard_still_says_what_it_said_and_now_sees_document_objects():
    image = {"type": "image_url", "image_url": "x"}
    with pytest.raises(ValueError, match="document part"):
        _flatten_content([TEXT, DocumentBlock(data=b"%PDF-1.4 x"), image])
    # Text and images alone still flatten, as they always did.
    assert _flatten_content([TEXT, image]) == "What is this?"


# --- 4. end to end ------------------------------------------------------------------------


@pytest.mark.parametrize("part", [MODELPASS, LC_V1, LC_V0, OPENAI])
def test_a_human_message_with_audio_reaches_the_request_as_audio(tmp_path, part):
    bridge, adapter = codex_bridge(tmp_path, [TextDeltaEvent(text="a guitar")])
    model = ChatSubpass(connection="codex-sub", bridge=bridge)
    model.invoke([HumanMessage(content=[TEXT, part])])
    request = adapter.requests[0]
    assert request.audio == (AudioBlock(data=WAV, media_type="audio/wav"),)
    (question,) = [m for m in request.messages if m.role.value == "user"]
    assert question.blocks[0] == TextBlock("What is this?")
