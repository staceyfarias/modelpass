"""Which vendor program a subscription connection runs, and why (2026-11-30).

The owner reversed D2's "PATH only" for the two subscription runtimes: by
default a connection runs the program the vendor's desktop app installs and
keeps updated -- the Codex desktop app's ``codex.exe`` on ``openai-sdk``,
Claude Desktop's own Claude Code on ``anthropic-sdk``. The one override is
``program`` on the modelpass connection; a client app never passes a path.

What this file holds, all offline (no registry, no real app, no subprocess):

* the lookup inside :mod:`modelpass.programs` -- newest package or version
  first, OpenAI's publisher id only, a vanished package skipped, a Claude Code
  copy used only once Claude Desktop has verified it;
* the order in each adapter -- connection ``program``, then the desktop app,
  then the old fallback -- and the receipt line naming which program and why;
* the refusals -- a ``program`` that does not exist, and the retired
  ``codex_bin`` / ``cli_path`` request options;
* the ``program`` setting itself: validated, stored and read back.

The real machine's lookup was measured on 2026-11-30 and is recorded in
:mod:`modelpass.programs`; the conftest switches it off for every other test.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import modelpass.adapters.openai as openai_module
import modelpass.programs as programs
from modelpass.adapters.base import RunRequest
from modelpass.adapters.openai import OpenAIAdapter
from modelpass.connections import Connection, CredentialRef
from modelpass.errors import CapabilityNotSupported, InvalidConnection
from modelpass.preflight import plan_launch
from modelpass.programs import (
    SOURCE_DESKTOP_APP,
    claude_desktop_program,
    codex_desktop_program,
)
from modelpass.runtimes import Runtime
from modelpass.store import ConnectionStore
from modelpass.types import AuthMode, Message, Role

PUBLISHER = "2p2nqsd0c76g0"


def _package(tmp_path: Path, version: str, *, with_program: bool = True) -> tuple[str, str]:
    """A fake Codex app package: (package full name, install folder)."""
    folder = tmp_path / f"OpenAI.Codex_{version}_x64__{PUBLISHER}"
    resources = folder / "app" / "resources"
    resources.mkdir(parents=True)
    if with_program:
        (resources / "codex.exe").write_bytes(b"")
    return folder.name, str(folder)


def _claude_build(root: Path, version: str, build: str = "abc123", *, verified: bool = True):
    folder = root / version / build
    folder.mkdir(parents=True)
    (folder / "claude.exe").write_bytes(b"")
    if verified:
        (folder / ".verified").write_text("hash", encoding="utf-8")
    return folder / "claude.exe"


# --- the Codex desktop app --------------------------------------------------------


def test_the_newest_codex_app_package_wins(tmp_path):
    old = _package(tmp_path, "26.1110.100.0")
    new = _package(tmp_path, "26.1120.6357.0")
    found = codex_desktop_program(lambda: [old, new])
    assert found is not None
    assert found.path == str(Path(new[1]) / "app" / "resources" / "codex.exe")
    assert found.source == SOURCE_DESKTOP_APP
    assert found.why == "Codex desktop app (OpenAI.Codex 26.1120.6357.0)"


def test_versions_compare_as_numbers_not_text(tmp_path):
    nine = _package(tmp_path, "26.900.1.0")
    eleven = _package(tmp_path, "26.1100.1.0")
    found = codex_desktop_program(lambda: [eleven, nine])
    assert found is not None and "26.1100.1.0" in found.why


def test_a_package_whose_files_are_gone_falls_to_the_next_newest(tmp_path):
    """Mid-update, the registry can name a folder that no longer holds codex.exe."""
    old = _package(tmp_path, "26.1110.100.0")
    gone = _package(tmp_path, "26.1120.6357.0", with_program=False)
    found = codex_desktop_program(lambda: [gone, old])
    assert found is not None and "26.1110.100.0" in found.why


def test_only_openais_signed_package_counts(tmp_path):
    folder = tmp_path / "impostor"
    (folder / "app" / "resources").mkdir(parents=True)
    (folder / "app" / "resources" / "codex.exe").write_bytes(b"")
    packages = [
        ("OpenAI.Codex_99.0.0.0_x64__someoneelse", str(folder)),
        ("OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt",
         str(folder)),
    ]
    assert codex_desktop_program(lambda: packages) is None


def test_no_codex_app_is_none():
    assert codex_desktop_program(lambda: ()) is None


# --- Claude Desktop's Claude Code -------------------------------------------------


def test_the_newest_verified_claude_code_wins(tmp_path):
    _claude_build(tmp_path, "2.1.99")
    newest = _claude_build(tmp_path, "2.1.330")
    found = claude_desktop_program(tmp_path)
    assert found is not None
    assert found.path == str(newest)
    assert found.source == SOURCE_DESKTOP_APP
    assert found.why == "Claude Desktop's Claude Code (2.1.330)"


def test_an_unverified_download_is_not_run(tmp_path):
    """Claude Desktop writes .verified once it has checked the file; before
    that, the copy may be half-written."""
    older = _claude_build(tmp_path, "2.1.325")
    _claude_build(tmp_path, "2.1.330", verified=False)
    found = claude_desktop_program(tmp_path)
    assert found is not None and found.path == str(older)


def test_folders_that_are_not_versions_are_ignored(tmp_path):
    (tmp_path / "staging").mkdir()
    (tmp_path / "staging" / "claude.exe").write_bytes(b"")
    assert claude_desktop_program(tmp_path) is None


def test_no_claude_desktop_is_none(tmp_path):
    assert claude_desktop_program(tmp_path / "absent") is None


# --- the Codex adapter's order and receipt ----------------------------------------


def _codex_connection(**changes) -> Connection:
    connection = Connection(
        name="openai-sub",
        runtime=Runtime.OPENAI_SDK,
        auth_mode=AuthMode.SUBSCRIPTION,
        credential_ref=CredentialRef.native_login(),
    )
    return replace(connection, **changes) if changes else connection


def _codex_receipt(connection, tmp_path, *, options=None, adapter=None):
    home = tmp_path / "codex-home"
    home.mkdir(exist_ok=True)
    adapter = adapter or OpenAIAdapter(
        login_status=lambda b, e: "Logged in using ChatGPT\n",
        codex_version=lambda b, e: "codex-cli 0.171.0",
        codex_home=home,
    )
    request = RunRequest(
        connection=connection,
        messages=(Message(role=Role.USER, content="hi"),),
        plan=plan_launch(connection, {"PATH": "/usr/bin"}),
        options=options or {"transport": "exec"},
    )
    return adapter.preflight(request)


def _binary_line(receipt) -> str:
    (line,) = [note for note in receipt.notes if note.startswith("codex binary:")]
    return line


@pytest.fixture
def codex_app(tmp_path, monkeypatch):
    """A Codex desktop app 'installed' on this fake machine, and PATH's npm one."""
    package = _package(tmp_path / "WindowsApps", "26.1120.6357.0")
    monkeypatch.setattr(programs, "_registry_packages", lambda: [package])
    monkeypatch.setattr(openai_module, "_which_codex", lambda: "C:/npm/codex.cmd")
    return str(Path(package[1]) / "app" / "resources" / "codex.exe")


def test_the_codex_app_outranks_path(tmp_path, codex_app):
    line = _binary_line(_codex_receipt(_codex_connection(), tmp_path))
    assert line == (
        f"codex binary: {codex_app} (codex-cli 0.171.0) -- "
        "Codex desktop app (OpenAI.Codex 26.1120.6357.0)"
    )


def test_path_is_the_fallback_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(openai_module, "_which_codex", lambda: "C:/npm/codex.cmd")
    line = _binary_line(_codex_receipt(_codex_connection(), tmp_path))
    assert line.startswith("codex binary: C:/npm/codex.cmd")
    assert line.endswith("found on PATH; the Codex desktop app was not found")


def test_the_connections_program_outranks_the_app(tmp_path, codex_app):
    locked = tmp_path / "pinned" / "codex.exe"
    locked.parent.mkdir()
    locked.write_bytes(b"")
    receipt = _codex_receipt(_codex_connection(program=str(locked)), tmp_path)
    assert receipt.ok, receipt.problem
    line = _binary_line(receipt)
    assert line.startswith(f"codex binary: {locked}")
    assert "set on this connection (program)" in line
    assert codex_app not in line


def test_a_program_that_does_not_exist_refuses_rather_than_falls_back(tmp_path, codex_app):
    missing = tmp_path / "gone" / "codex.exe"
    receipt = _codex_receipt(_codex_connection(program=str(missing)), tmp_path)
    assert not receipt.ok
    assert f"the program set on this connection does not exist: {missing}" in receipt.problem


def test_nothing_found_names_the_desktop_app_and_the_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(openai_module, "_which_codex", lambda: None)
    receipt = _codex_receipt(_codex_connection(), tmp_path)
    assert not receipt.ok and not receipt.runtime_available
    assert "install the Codex desktop app" in receipt.problem
    assert "set 'program' on this connection" in receipt.problem


def test_a_codex_bin_option_is_refused_at_preflight_and_at_run(tmp_path, codex_app):
    """A client app does not choose the program; the old lever must not
    quietly run something, and must not quietly be ignored either."""
    options = {"transport": "exec", "codex_bin": "C:/elsewhere/codex.exe"}
    receipt = _codex_receipt(_codex_connection(), tmp_path, options=options)
    assert not receipt.ok
    assert "options['codex_bin'] is no longer read" in receipt.problem
    adapter = OpenAIAdapter()
    connection = _codex_connection()
    request = RunRequest(
        connection=connection,
        messages=(Message(role=Role.USER, content="hi"),),
        plan=plan_launch(connection, {}),
        options=options,
    )
    with pytest.raises(CapabilityNotSupported):
        adapter._resolve_binary(request)


# --- the Claude Code adapter's order ----------------------------------------------


@pytest.fixture
def claude_adapter(monkeypatch):
    from modelpass.adapters import anthropic as module

    adapter = module.AnthropicAdapter(
        claude_version=lambda binary, env: "2.1.330 (Claude Code)",
        auth_status=lambda binary, env: {
            "loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
        },
    )
    monkeypatch.setattr(module.AnthropicAdapter, "is_available", classmethod(lambda cls: True))
    monkeypatch.setattr(module.AnthropicAdapter, "_sdk", staticmethod(lambda: object()))
    monkeypatch.setattr(
        module.AnthropicAdapter, "_cli_status",
        staticmethod(lambda _sdk: ("C:/sdk/_bundled/claude.exe", None)),
    )
    return adapter


def _claude_receipt(adapter, connection):
    request = RunRequest(
        connection=connection,
        messages=(Message(Role.USER, "hi"),),
        plan=plan_launch(connection, {}),
    )
    return adapter.preflight(request)


def _claude_line(receipt) -> str:
    (line,) = [note for note in receipt.notes if note.startswith("claude binary:")]
    return line


def test_claude_desktops_claude_code_outranks_the_sdks_bundled_one(
    tmp_path, monkeypatch, claude_adapter, subscription_connection
):
    desktop = _claude_build(tmp_path, "2.1.330")
    monkeypatch.setattr(programs, "_claude_desktop_root", lambda: tmp_path)
    line = _claude_line(_claude_receipt(claude_adapter, subscription_connection))
    assert line == (
        f"claude binary: {desktop} (2.1.330 (Claude Code)) -- "
        "Claude Desktop's Claude Code (2.1.330)"
    )


def test_the_sdks_choice_is_the_fallback_and_says_so(claude_adapter, subscription_connection):
    line = _claude_line(_claude_receipt(claude_adapter, subscription_connection))
    assert line.startswith("claude binary: C:/sdk/_bundled/claude.exe")
    assert "Claude Desktop's Claude Code was not found" in line


def test_the_connections_program_outranks_claude_desktop(
    tmp_path, monkeypatch, claude_adapter, subscription_connection
):
    _claude_build(tmp_path / "desktop", "2.1.330")
    monkeypatch.setattr(programs, "_claude_desktop_root", lambda: tmp_path / "desktop")
    locked = tmp_path / "pinned" / "claude.exe"
    locked.parent.mkdir()
    locked.write_bytes(b"")
    receipt = _claude_receipt(
        claude_adapter, replace(subscription_connection, program=str(locked))
    )
    assert receipt.ok, receipt.problem
    line = _claude_line(receipt)
    assert line.startswith(f"claude binary: {locked}")
    assert "set on this connection (program)" in line


def test_a_missing_claude_program_refuses(tmp_path, claude_adapter, subscription_connection):
    missing = tmp_path / "gone" / "claude.exe"
    receipt = _claude_receipt(
        claude_adapter, replace(subscription_connection, program=str(missing))
    )
    assert not receipt.ok
    assert "the program set on this connection does not exist" in receipt.problem


# --- the setting -----------------------------------------------------------------


def test_program_must_be_absolute(tmp_path):
    with pytest.raises(InvalidConnection, match="absolute"):
        _codex_connection(program="codex.exe")


def test_program_is_only_for_the_runtimes_that_drive_a_vendor_program(tmp_path):
    with pytest.raises(InvalidConnection, match="anthropic-sdk and openai-sdk"):
        Connection(
            name="api",
            runtime=Runtime.ANTHROPIC_API,
            auth_mode=AuthMode.API_KEY,
            credential_ref=CredentialRef.parse("env:ANTHROPIC_API_KEY"),
            program=str(tmp_path / "claude.exe"),
        )


def test_program_round_trips_through_the_config_file(tmp_path):
    store = ConnectionStore(tmp_path / "home")
    locked = str(tmp_path / "pinned" / "codex.exe")
    store.add(_codex_connection(program=locked))
    assert store.get("openai-sub").program == locked
    assert "program = " in store.path.read_text(encoding="utf-8")
    store.add(_codex_connection(), overwrite=True)
    assert store.get("openai-sub").program is None
