"""Live drive of files on ``anthropic-sdk``. **Spends subscription allowance.**

Images (2026-12-20), each a 64 by 64 red square to a subscription connection on
``haiku``:

1. plain -- the model really reads the picture and names its colour;
2. with ``schema=`` -- the answer is constrained by ``output_format`` while the
   message carries the picture.

PDFs and plain text (2026-12-21), each file holding a code word no other part of
the call mentions:

3. a one-page PDF, plain, and 4. the same with ``schema=``;
5. a ``text/plain`` file;
6. a titled PDF, asked for its title, which appears nowhere in the file;
7. a PDF, a text file and a picture in one message, asked about all three.

Each run must land in the run log stamped ``subscription``, with
``expect_auth_mode`` held to it. What a fake client cannot answer is whether the
CLI accepts the streaming-input ``image`` and ``document`` blocks at all;
``tests/test_sdk_images.py`` pins everything else.

Quarantined like ``tests/test_live_anthropic.py``: marker ``live`` (deselected by
default), ``SUBPASS_LIVE_TESTS=1``, never in CI, a temp connection store and run
log, never ``~/.modelpass``. **No API key is involved**: the connection is the
machine's Claude Code login, and an init message reporting an API key fails the
run closed.

Run with::

    SUBPASS_LIVE_TESTS=1 python -m pytest -m live tests/live/test_sdk_images_live.py
"""

from __future__ import annotations

import json
import os
import struct
import zlib

import pytest

from modelpass.bridge import Bridge
from modelpass.connections import Connection, CredentialRef
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import (
    AuthMode,
    DocumentBlock,
    StructuredOutputEvent,
    TerminalEvent,
    TerminalStatus,
    TextBlock,
    TextDeltaEvent,
)

pytestmark = pytest.mark.live

_CI_MARKERS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD")


def _gate() -> None:
    present = [name for name in _CI_MARKERS if os.environ.get(name)]
    if present:
        pytest.skip(f"live tests never run in CI (found {', '.join(present)})")
    if os.environ.get("SUBPASS_LIVE_TESTS") != "1":
        pytest.skip("live tests are opt-in: set SUBPASS_LIVE_TESTS=1 to run them")


def red_square(size: int = 64) -> bytes:
    """A solid red PNG, built with the standard library."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + b"\xff\x00\x00" * size
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def live_bridge(tmp_path):
    _gate()
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(
        Connection(
            name="claude-sub",
            runtime=Runtime.ANTHROPIC_SDK,
            auth_mode=AuthMode.SUBSCRIPTION,
            credential_ref=CredentialRef.native_login(),
            description="live image drive",
        )
    )
    bridge = Bridge(store=store)
    receipt = bridge.preflight("claude-sub")
    if not receipt.ok:
        pytest.skip(f"no usable Claude Code login on this machine: {receipt.problem}")
    return bridge


def _message() -> list:
    return [
        DocumentBlock(data=red_square(), media_type="image/png"),
        TextBlock("What colour fills the picture? One word."),
    ]


def _ledger_row(bridge: Bridge) -> dict:
    rows = bridge.run_log.path.read_text("utf-8").splitlines()
    return json.loads(rows[-1])


def test_a_picture_is_answered_on_the_subscription(live_bridge):
    events = list(
        live_bridge.chat(
            connection="claude-sub",
            model="haiku",
            message=_message(),
            expect_auth_mode=AuthMode.SUBSCRIPTION,
        )
    )
    text = "".join(e.text for e in events if isinstance(e, TextDeltaEvent))
    (terminal,) = [e for e in events if isinstance(e, TerminalEvent)]
    print("\nANSWER:", text, "| usage:", terminal.usage)
    assert terminal.status is TerminalStatus.OK, terminal.reason
    assert terminal.auth_mode is AuthMode.SUBSCRIPTION
    assert "red" in text.lower()
    row = _ledger_row(live_bridge)
    print("LEDGER:", {k: row.get(k) for k in ("connection", "auth_mode", "status", "model")})
    assert row["connection"] == "claude-sub" and row["auth_mode"] == "subscription"
    assert row["input_tokens"] + row.get("cached_input_tokens", 0) > 0


def test_a_picture_with_a_schema_is_answered_on_the_subscription(live_bridge):
    schema = {
        "type": "object",
        "properties": {"colour": {"type": "string"}},
        "required": ["colour"],
        "additionalProperties": False,
    }
    events = list(
        live_bridge.chat(
            connection="claude-sub",
            model="haiku",
            message=_message(),
            schema=schema,
            expect_auth_mode=AuthMode.SUBSCRIPTION,
        )
    )
    (terminal,) = [e for e in events if isinstance(e, TerminalEvent)]
    structured = [e for e in events if isinstance(e, StructuredOutputEvent)]
    print("\nSTRUCTURED:", [e.data for e in structured], "| usage:", terminal.usage)
    assert terminal.status is TerminalStatus.OK, terminal.reason
    assert structured and "red" in str(structured[-1].data["colour"]).lower()
    row = _ledger_row(live_bridge)
    print("LEDGER:", {k: row.get(k) for k in ("connection", "auth_mode", "status", "model")})
    assert row["connection"] == "claude-sub" and row["auth_mode"] == "subscription"


# --- PDFs and plain text (2026-12-21) -----------------------------------------------


def pdf_saying(text: str) -> bytes:
    """A one-page PDF showing ``text``, built with the standard library."""
    stream = f"BT /F1 24 Tf 40 100 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref
    return bytes(out)


def _drive(bridge: Bridge, message: list, **kwargs) -> tuple[str, list]:
    """One call: assert it ran on the subscription and is logged; give the answer."""
    events = list(
        bridge.chat(
            connection="claude-sub",
            model="haiku",
            message=message,
            expect_auth_mode=AuthMode.SUBSCRIPTION,
            **kwargs,
        )
    )
    text = "".join(e.text for e in events if isinstance(e, TextDeltaEvent))
    structured = [e.data for e in events if isinstance(e, StructuredOutputEvent)]
    (terminal,) = [e for e in events if isinstance(e, TerminalEvent)]
    row = _ledger_row(bridge)
    print("\nANSWER:", text, structured, "| usage:", terminal.usage)
    print("LEDGER:", {k: row.get(k) for k in ("connection", "auth_mode", "status", "model")})
    assert terminal.status is TerminalStatus.OK, terminal.reason
    assert terminal.auth_mode is AuthMode.SUBSCRIPTION
    assert row["connection"] == "claude-sub" and row["auth_mode"] == "subscription"
    return text, structured


_ASK_WORD = TextBlock("What is the code word in the document? One word.")


def test_a_pdf_is_read_on_the_subscription(live_bridge):
    pdf = DocumentBlock(data=pdf_saying("The code word is WALNUT"))
    text, _ = _drive(live_bridge, [pdf, _ASK_WORD])
    assert "walnut" in text.lower()


def test_a_pdf_with_a_schema_is_read_on_the_subscription(live_bridge):
    schema = {
        "type": "object",
        "properties": {"code_word": {"type": "string"}},
        "required": ["code_word"],
        "additionalProperties": False,
    }
    pdf = DocumentBlock(data=pdf_saying("The code word is WALNUT"))
    _, structured = _drive(live_bridge, [pdf, _ASK_WORD], schema=schema)
    assert structured and "walnut" in structured[-1]["code_word"].lower()


def test_a_text_document_is_read_on_the_subscription(live_bridge):
    notes = DocumentBlock(data=b"The code word is PELICAN.", media_type="text/plain")
    text, _ = _drive(live_bridge, [notes, _ASK_WORD])
    assert "pelican" in text.lower()


def test_a_title_reaches_the_model(live_bridge):
    pdf = DocumentBlock(data=pdf_saying("The code word is WALNUT"), title="Marigold Handbook")
    text, _ = _drive(live_bridge, [pdf, TextBlock("What is this document's title?")])
    assert "marigold" in text.lower()


def test_two_documents_and_a_picture_in_one_message(live_bridge):
    message = [
        DocumentBlock(data=pdf_saying("The first code word is WALNUT")),
        DocumentBlock(data=b"The second code word is PELICAN.", media_type="text/plain"),
        DocumentBlock(data=red_square(), media_type="image/png"),
        TextBlock("Give both code words and the colour of the picture. Three words only."),
    ]
    text, _ = _drive(live_bridge, message)
    assert all(word in text.lower() for word in ("walnut", "pelican", "red"))
