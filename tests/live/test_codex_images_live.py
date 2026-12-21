"""Live drive of images on ``openai-sdk`` (2026-12-21). **Spends subscription allowance.**

Two calls, each a 64 by 64 red square to a connection on the machine's ChatGPT
login, on Codex's own default model:

1. plain -- the model really reads the picture and names its colour;
2. with ``schema=`` -- the answer is constrained by ``outputSchema`` while the
   turn carries the picture.

Each run must land in the run log stamped ``subscription``, with
``expect_auth_mode`` held to it. What a scripted app-server cannot answer is
whether Codex reads the ``localImage`` file at all; ``tests/test_codex_images.py``
pins everything else.

Quarantined like ``tests/live/test_sdk_images_live.py``: marker ``live``
(deselected by default), ``SUBPASS_LIVE_TESTS=1``, never in CI, a temp connection
store and run log, never ``~/.modelpass``. **No API key is involved**: the
fixture removes the key variables from the environment, and the connection is the
machine's Codex login.

Run with::

    SUBPASS_LIVE_TESTS=1 python -m pytest -m live tests/live/test_codex_images_live.py
"""

from __future__ import annotations

import json
import os
import struct
import zlib

import pytest

from modelpass import programs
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

#: The real lookup of the Codex desktop app's program, taken before the suite's
#: autouse fixture hides it (tests/conftest.py). Without it this drive falls back
#: to whatever ``codex`` is on PATH, which is not the program a user's call runs:
#: on 2026-12-21 that was an npm 0.151.0, refused the configured model.
_REAL_REGISTRY_PACKAGES = programs._registry_packages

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
def live_bridge(tmp_path, monkeypatch):
    _gate()
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(programs, "_registry_packages", _REAL_REGISTRY_PACKAGES)
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(
        Connection(
            name="openai-sub",
            runtime=Runtime.OPENAI_SDK,
            auth_mode=AuthMode.SUBSCRIPTION,
            credential_ref=CredentialRef.native_login(),
            description="live image drive",
        )
    )
    bridge = Bridge(store=store)
    receipt = bridge.preflight("openai-sub")
    if not receipt.ok:
        pytest.skip(f"no usable ChatGPT login on this machine: {receipt.problem}")
    print("\nPROGRAM:", receipt.binary, "| model:", receipt.model)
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
            connection="openai-sub",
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
    assert row["connection"] == "openai-sub" and row["auth_mode"] == "subscription"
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
            connection="openai-sub",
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
    assert row["connection"] == "openai-sub" and row["auth_mode"] == "subscription"
