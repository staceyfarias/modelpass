"""Files on the subscription runtime (``anthropic-sdk``): images 2026-12-20, PDFs
and plain text 2026-12-21.

The consumer that asked: King's Unit's newcomer tester plays from screenshots,
one call a step, and its test runs moved onto the claude.ai subscription. A
picture to ``claude-sub`` was refused on the ``document_input`` cell, so it
stepped around modelpass to the Agent SDK -- and lost the run log and the auth
check with it.

What is held here, offline, against the real adapter with the SDK stood in:

1. **One streaming-input user message carries the picture.** A current user
   message holding a ``DocumentBlock`` of ``image/*`` reaches the client as one
   ``{"type": "user", "message": {"role": "user", "content": [...]}}`` dict
   whose content is the image block and the text, in the caller's order.
   Nothing is flattened, and the connect carries no string prompt.
   A PDF and a ``text/plain`` file travel the same way, as the ``document``
   blocks ``anthropic-api`` sends, title and all.
2. **Only those three kinds, only in the current message.** Any other type, a
   ``text/plain`` file that is not UTF-8, and any file in history are refused on
   ``document_input`` before preflight and before any client exists.
3. **Everything else is any call's.** ``schema=`` still goes out as
   ``output_format``, the run lands in the run log stamped ``subscription``,
   an API-key init message still raises, and a vendor refusal is a terminal.
4. **Text calls are unchanged**: a string prompt, as before.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from modelpass.adapters.anthropic import split_prompt
from modelpass.bridge import Bridge
from modelpass.capabilities import Capability, CapabilityRegistry, Support
from modelpass.connections import Connection, CredentialRef
from modelpass.errors import AuthModeMismatch, CapabilityNotSupported
from modelpass.runtimes import Runtime
from modelpass.types import (
    AuthMode,
    DocumentBlock,
    Message,
    Role,
    StructuredOutputEvent,
    TerminalEvent,
    TerminalStatus,
    TextBlock,
)
from test_concurrent_runs import OfflineAnthropicAdapter
from test_document_blocks import PDF

#: The smallest valid PNG there is: one transparent pixel.
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c63000100000500010d0a2db40000000049454e44ae426082"
)


@dataclass
class SdkText:
    text: str


SdkText.__name__ = "TextBlock"


@dataclass
class SystemMessage:
    subtype: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssistantMessage:
    content: list[Any] = field(default_factory=list)
    model: str = "claude-haiku-4-5"
    error: str | None = None
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None


@dataclass
class ResultMessage:
    subtype: str = "success"
    is_error: bool = False
    session_id: str = "s"
    usage: dict[str, Any] | None = None
    total_cost_usd: float | None = None
    result: str | None = None
    terminal_reason: str | None = None
    api_error_status: int | None = None
    num_turns: int = 1
    duration_ms: int = 10
    structured_output: Any = None


class RecordingClient:
    """A ``ClaudeSDKClient`` that keeps what it was sent and answers once."""

    def __init__(self, options: Any, script: list[Any]) -> None:
        self.options = options
        self.connect_prompts: list[Any] = []
        self.queried: list[dict[str, Any]] = []
        self._script = script

    async def connect(self, prompt: Any) -> None:
        self.connect_prompts.append(prompt)

    async def query(self, prompt: Any) -> None:
        assert not isinstance(prompt, str), "an image message must not be a string"
        async for message in prompt:
            # Round-tripped through JSON, which is what the transport writes.
            self.queried.append(json.loads(json.dumps(message)))

    async def receive_response(self):
        for message in self._script:
            yield message

    async def interrupt(self) -> None:
        return None

    async def disconnect(self) -> None:
        return None


class RecordingSdk:
    def __init__(self, script: list[Any]) -> None:
        self.script = script
        self.clients: list[RecordingClient] = []
        self.options_kwargs: dict[str, Any] = {}

    def ClaudeAgentOptions(self, **kwargs: Any) -> dict[str, Any]:
        self.options_kwargs = kwargs
        return kwargs

    def ClaudeSDKClient(self, options: Any) -> RecordingClient:
        client = RecordingClient(options, self.script)
        self.clients.append(client)
        return client


def answered(text: str = "Red.", **result: Any) -> list[Any]:
    return [
        SystemMessage(subtype="init", data={"apiKeySource": "none"}),
        AssistantMessage(content=[SdkText(text)]),
        ResultMessage(
            result=text,
            usage={"input_tokens": 90, "output_tokens": 3},
            **result,
        ),
    ]


@pytest.fixture
def sub_bridge(store):
    def make(script: list[Any]) -> tuple[Bridge, RecordingSdk, OfflineAnthropicAdapter]:
        store.add(
            Connection(
                name="claude-sub",
                runtime=Runtime.ANTHROPIC_SDK,
                auth_mode=AuthMode.SUBSCRIPTION,
                credential_ref=CredentialRef.native_login(),
            )
        )
        sdk = RecordingSdk(script)
        adapter = OfflineAnthropicAdapter(sdk)  # type: ignore[arg-type]
        bridge = Bridge(
            store=store,
            registry=CapabilityRegistry(),
            adapters={Runtime.ANTHROPIC_SDK: adapter},
            env={},
        )
        return bridge, sdk, adapter

    return make


def image(media_type: str = "image/png") -> DocumentBlock:
    return DocumentBlock(data=PNG, media_type=media_type, title="board")


def terminal(events: list[Any]) -> TerminalEvent:
    terminals = [e for e in events if isinstance(e, TerminalEvent)]
    assert len(terminals) == 1, events
    return terminals[0]


# --- 1. one streaming user message carries the picture --------------------------


def test_an_image_goes_out_as_one_streaming_user_message_with_its_text_in_order(
    sub_bridge,
):
    bridge, sdk, _ = sub_bridge(answered())
    events = list(
        bridge.chat(
            connection="claude-sub",
            message=[TextBlock("Look:"), image(), TextBlock("What colour? One word.")],
        )
    )
    assert terminal(events).status is TerminalStatus.OK
    (client,) = sdk.clients
    # Connected with no prompt; the turn is the streamed message, not a string.
    assert client.connect_prompts == [None]
    (sent,) = client.queried
    assert sent["type"] == "user" and sent["parent_tool_use_id"] is None
    assert sent["message"]["role"] == "user"
    content = sent["message"]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text"]
    assert content[0] == {"type": "text", "text": "Look:"}
    assert content[1] == {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            # The PNG's own bytes, base64 standard alphabet, one line.
            "data": base64.b64encode(PNG).decode("ascii"),
        },
    }
    assert content[2] == {"type": "text", "text": "What colour? One word."}


def test_history_travels_as_one_text_block_before_the_current_blocks():
    system, prompt = split_prompt(
        (
            Message(Role.SYSTEM, "You play King's Unit."),
            Message(Role.USER, "first move?"),
            Message(Role.ASSISTANT, "e4"),
            Message(Role.USER, [image("image/jpeg"), TextBlock("and now?")]),
        )
    )
    assert system == "You play King's Unit."
    assert isinstance(prompt, list)
    assert prompt[0] == {"type": "text", "text": "Human: first move?\n\nAssistant: e4"}
    assert prompt[1]["type"] == "image"
    assert prompt[1]["source"]["media_type"] == "image/jpeg"
    assert "title" not in prompt[1] and "cache_control" not in prompt[1]
    assert prompt[2] == {"type": "text", "text": "and now?"}


def test_a_text_call_is_still_a_string_prompt(sub_bridge):
    bridge, sdk, _ = sub_bridge(answered("OK"))
    list(bridge.chat(connection="claude-sub", message="Reply with exactly OK"))
    (client,) = sdk.clients
    assert client.connect_prompts == ["Reply with exactly OK"]
    assert client.queried == []


def test_pdfs_and_text_go_out_as_document_blocks_beside_images_and_text_in_order(
    sub_bridge,
):
    pdf = DocumentBlock(data=PDF, title="rules", cache_control={"type": "ephemeral"})
    notes = DocumentBlock(data="Zoë moves first".encode(), media_type="text/plain", title="n")
    untitled = DocumentBlock(data=b"plain", media_type="text/plain")
    message = [TextBlock("Read:"), pdf, image(), notes, untitled, TextBlock("Who moves?")]
    bridge, sdk, _ = sub_bridge(answered("Zoë"))
    events = list(bridge.chat(connection="claude-sub", message=message))
    assert terminal(events).status is TerminalStatus.OK
    (client,) = sdk.clients
    assert client.connect_prompts == [None]
    (sent,) = client.queried
    content = sent["message"]["content"]
    assert [b["type"] for b in content] == [
        "text", "document", "image", "document", "document", "text",
    ]
    # cache_control is not carried on this runtime; the title is.
    assert content[1] == {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.b64encode(PDF).decode("ascii"),
        },
        "title": "rules",
    }
    assert content[3] == {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "Zoë moves first"},
        "title": "n",
    }
    assert "title" not in content[4]
    logged = bridge.run_log.path.read_text("utf-8")
    assert content[1]["source"]["data"] not in logged and "moves first" not in logged


# --- 2. only those kinds, only in the current message ---------------------------


@pytest.mark.parametrize("media_type", ["text/csv", "application/msword"])
def test_a_type_not_carried_is_refused_before_anything_is_sent(
    sub_bridge, monkeypatch, media_type
):
    bridge, sdk, adapter = sub_bridge(answered())
    preflights: list[Any] = []
    monkeypatch.setattr(adapter, "preflight", lambda request: preflights.append(request))
    with pytest.raises(CapabilityNotSupported) as excinfo:
        list(
            bridge.chat(
                connection="claude-sub",
                message=[DocumentBlock(data=b"a,b", media_type=media_type), TextBlock("q")],
            )
        )
    assert excinfo.value.capability == "document_input"
    assert excinfo.value.runtime == "anthropic-sdk"
    assert f"a {media_type} document is not carried here" in str(excinfo.value)
    for carried in ("image/*", "application/pdf", "text/plain"):
        assert carried in str(excinfo.value)
    assert "never flattened, never dropped" in str(excinfo.value)
    assert preflights == [] and sdk.clients == []
    assert not bridge.run_log.path.exists()


def test_an_image_in_history_is_refused_with_its_own_message(sub_bridge):
    bridge, sdk, _ = sub_bridge(answered())
    with pytest.raises(CapabilityNotSupported, match="an image in history"):
        bridge.ask(
            "claude-sub",
            "and now?",
            history=[Message(Role.USER, [image(), TextBlock("q1")]), Message(Role.ASSISTANT, "a1")],
        )
    assert sdk.clients == []


@pytest.mark.parametrize("media_type", ["application/pdf", "text/plain"])
def test_a_document_in_history_is_refused_and_named(sub_bridge, media_type):
    bridge, sdk, _ = sub_bridge(answered())
    earlier = DocumentBlock(data=PDF, media_type=media_type)
    with pytest.raises(CapabilityNotSupported, match=f"a {media_type} document in history"):
        bridge.ask(
            "claude-sub",
            "and now?",
            history=[Message(Role.USER, [earlier, TextBlock("q1")]), Message(Role.ASSISTANT, "a1")],
        )
    assert sdk.clients == []


def test_text_that_is_not_utf8_is_refused_before_anything_is_sent(sub_bridge, monkeypatch):
    bridge, sdk, adapter = sub_bridge(answered())
    preflights: list[Any] = []
    monkeypatch.setattr(adapter, "preflight", lambda request: preflights.append(request))
    latin = DocumentBlock(data="Zoë".encode("latin-1"), media_type="text/plain")
    with pytest.raises(CapabilityNotSupported, match="must be UTF-8"):
        list(bridge.chat(connection="claude-sub", message=[latin, TextBlock("q")]))
    assert preflights == [] and sdk.clients == []


def test_the_adapter_refuses_a_type_it_does_not_carry_when_handed_it_directly():
    """The second lock, for a door other than the bridge."""
    csv = DocumentBlock(data=b"a,b", media_type="text/csv")
    with pytest.raises(CapabilityNotSupported, match="text/csv"):
        split_prompt((Message(Role.USER, [csv, TextBlock("q")]),))


# --- 3. everything else is any call's --------------------------------------------


@pytest.mark.parametrize("kind", ["image", "document"])
def test_a_schema_with_a_file_goes_out_as_output_format(sub_bridge, kind):
    attached = image() if kind == "image" else DocumentBlock(data=PDF)
    schema = {
        "type": "object",
        "properties": {"colour": {"type": "string"}},
        "required": ["colour"],
        "additionalProperties": False,
    }
    bridge, sdk, _ = sub_bridge(
        answered('{"colour": "red"}', structured_output={"colour": "red"})
    )
    events = list(
        bridge.chat(
            connection="claude-sub",
            message=[attached, TextBlock("What colour?")],
            schema=schema,
        )
    )
    assert sdk.options_kwargs["output_format"]["type"] == "json_schema"
    assert sdk.options_kwargs["output_format"]["schema"]["required"] == ["colour"]
    assert [b["type"] for b in sdk.clients[0].queried[0]["message"]["content"]] == [
        kind,
        "text",
    ]
    structured = [e for e in events if isinstance(e, StructuredOutputEvent)]
    assert structured and structured[0].data == {"colour": "red"}
    assert terminal(events).status is TerminalStatus.OK


def test_an_image_call_lands_in_the_run_log_as_a_subscription_run(sub_bridge):
    bridge, _, _ = sub_bridge(answered())
    events = list(bridge.chat(connection="claude-sub", message=[image(), TextBlock("q")]))
    end = terminal(events)
    assert end.auth_mode is AuthMode.SUBSCRIPTION
    rows = [json.loads(line) for line in bridge.run_log.path.read_text("utf-8").splitlines()]
    assert rows and rows[-1]["connection"] == "claude-sub"
    assert rows[-1]["auth_mode"] == "subscription"
    assert PNG.hex() not in bridge.run_log.path.read_text("utf-8")


def test_an_api_key_init_still_fails_closed_with_an_image(sub_bridge):
    script = answered()
    script[0] = SystemMessage(subtype="init", data={"apiKeySource": "ANTHROPIC_API_KEY"})
    bridge, _, _ = sub_bridge(script)
    with pytest.raises(AuthModeMismatch):
        list(bridge.chat(connection="claude-sub", message=[image(), TextBlock("q")]))


def test_a_vendor_refusal_of_the_image_is_a_terminal_not_an_exception(sub_bridge):
    bridge, _, _ = sub_bridge(
        [
            ResultMessage(
                subtype="success",
                is_error=True,
                api_error_status=400,
                result="image exceeds 5 MB maximum",
            )
        ]
    )
    events = list(bridge.chat(connection="claude-sub", message=[image(), TextBlock("q")]))
    end = terminal(events)
    assert end.status is TerminalStatus.ERROR
    assert "image exceeds" in (end.reason or "")


def test_the_cell_names_the_three_kinds_it_carries():
    registry = CapabilityRegistry()
    assert registry.support(Runtime.ANTHROPIC_SDK, Capability.DOCUMENT_INPUT) is Support.SUPPORTED
    note = registry.note(Runtime.ANTHROPIC_SDK, Capability.DOCUMENT_INPUT) or ""
    assert "2026-12-20" in note and "2026-12-21" in note
    assert "image/*, application/pdf and text/plain" in note
    assert "test_pdfs_and_text_go_out_as_document_blocks" in note
    assert "test_an_image_goes_out_as_one_streaming_user_message" in note


def test_a_failover_onto_the_subscription_refuses_an_uncarried_type_before_it_runs(store):
    """The narrower channel is asked on the failover gate too, not only on chat()."""
    from dataclasses import replace

    from modelpass.connections import Guards, QuotaAction, QuotaPolicy
    from modelpass.testing import FakeAdapter

    store.add(
        Connection(
            name="api",
            runtime=Runtime.ANTHROPIC_API,
            auth_mode=AuthMode.API_KEY,
            credential_ref=CredentialRef.parse("env:MODELPASS_TEST_ANTHROPIC_KEY"),
            model="claude-opus-5",
            guards=Guards(on_quota_exhausted=QuotaPolicy(QuotaAction.FAILOVER, "claude-sub")),
        )
    )
    sub = Connection(
        name="claude-sub",
        runtime=Runtime.ANTHROPIC_SDK,
        auth_mode=AuthMode.SUBSCRIPTION,
        credential_ref=CredentialRef.native_login(),
    )
    store.add(replace(sub))
    exhausted = TerminalEvent(
        status=TerminalStatus.QUOTA_EXHAUSTED,
        connection="",
        runtime=Runtime.ANTHROPIC_API,
        auth_mode=AuthMode.API_KEY,
        reason="allowance exhausted",
    )
    sdk = RecordingSdk(answered())
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={
            Runtime.ANTHROPIC_API: FakeAdapter([exhausted], runtime=Runtime.ANTHROPIC_API),
            Runtime.ANTHROPIC_SDK: OfflineAnthropicAdapter(sdk),  # type: ignore[arg-type]
        },
        env={"MODELPASS_TEST_ANTHROPIC_KEY": "sk-ant-not-a-real-key-0123456789"},
    )
    csv = DocumentBlock(data=b"a,b", media_type="text/csv")
    events = list(bridge.chat(connection="api", message=[csv, TextBlock("q")]))
    assert sdk.clients == []
    end = terminal(events)
    assert end.status is TerminalStatus.QUOTA_EXHAUSTED
    assert "failover to 'claude-sub' could not run" in (end.reason or "")
    assert "text/csv" in (end.reason or "")
