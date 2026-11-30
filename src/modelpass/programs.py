"""Which vendor program a subscription connection runs, and why.

The two subscription runtimes drive a vendor program: ``openai-sdk`` drives the
Codex CLI, ``anthropic-sdk`` drives Claude Code. A machine often has several
copies of each -- the one a desktop app installs and keeps updated, an npm or
standalone install someone added once and forgot, the copy bundled inside a
Python package -- and they do not accept the same models. A 0.151 Codex from
npm is refused a model that the Codex app's 0.171 lists in the very catalogue
modelpass offers (``model_not_in_accessible_catalog``, live, 2026-11-30).

**Owner decision, 2026-11-30 (reverses D2's "PATH only" for these programs):**
by default a subscription connection runs the program the vendor's desktop app
installs and keeps updated. The desktop apps manage updates better than a
separately installed CLI, and most users have them. Choosing the program
belongs inside modelpass and is hidden from client apps: a client never passes
a binary path. The one override is a setting on the modelpass connection
(``program``, config key ``program``), for someone who wants to lock a
connection to another install.

The lookup order, per runtime, resolved at every preflight (it is a registry
read or a directory listing, and an app update moves the program, so nothing is
remembered across calls):

1. **The connection's own ``program``.** Used as set; a path that does not exist
   is a refusal, never a quiet fallback, because a locked connection that runs
   something else is the surprise the lock exists to prevent.
2. **The desktop app's program.**

   * Codex: the Codex desktop app is an MSIX package (``OpenAI.Codex``). Its
     install folder is read from the per-user package repository in the
     registry (``PackageRootFolder``, the same answer as
     ``Get-AppxPackage OpenAI.Codex``) and the program is
     ``app\\resources\\codex.exe`` inside it. The folder itself cannot be
     listed, but the file can be tested and run.
   * Claude Code: Claude Desktop keeps its own copy at
     ``%APPDATA%\\Claude\\claude-code\\<version>\\<hash>\\claude.exe`` and writes a
     ``.verified`` file beside it once it has checked the download. Only a
     verified copy is used.

   Both are Windows lookups, measured on a real machine on 2026-11-30. On
   macOS and Linux this step is skipped until the paths are checked there.
3. **The runtime's previous behaviour**, with the receipt saying the desktop
   app was not found: ``PATH`` for Codex; the SDK's bundled program, then
   ``PATH``, for Claude Code.

Deliberately **not** used: ``%LOCALAPPDATA%\\OpenAI\\Codex\\bin\\<hash>\\codex.exe``,
which an earlier Codex app build left behind and the current app no longer
points at (0.167 there, 0.171 in the package, 2026-11-30); and
``CODEX_CLI_PATH`` in ``~/.codex/config.toml``, which names one version-specific
package folder and goes stale at the next app update.

The receipt names the program and the reason it was chosen
(:attr:`Program.why`), so "which Codex ran" is a line read, not a question.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "SOURCE_CONNECTION",
    "SOURCE_DESKTOP_APP",
    "SOURCE_FALLBACK",
    "Program",
    "claude_desktop_program",
    "codex_desktop_program",
    "connection_program",
]

#: :attr:`Program.source` values. Short, stable strings a test or a log can
#: match on; the sentence a person reads is :attr:`Program.why`.
SOURCE_CONNECTION = "connection"
SOURCE_DESKTOP_APP = "desktop-app"
SOURCE_FALLBACK = "fallback"

#: The per-user MSIX package repository. One subkey per installed package
#: version, named by its package full name, each with a ``PackageRootFolder``.
_PACKAGE_REPOSITORY = (
    r"Software\Classes\Local Settings\Software\Microsoft\Windows"
    r"\CurrentVersion\AppModel\Repository\Packages"
)

#: The Codex desktop app's package full name: name, version, architecture,
#: (empty) resource id, publisher id. The publisher id is OpenAI's signing
#: identity, so a package that merely calls itself "OpenAI.Codex" does not match.
_CODEX_PACKAGE = re.compile(
    r"^OpenAI\.Codex_(?P<version>\d+(?:\.\d+)*)_[A-Za-z0-9]+__2p2nqsd0c76g0$"
)

#: Where the program sits inside the Codex app package.
_CODEX_IN_PACKAGE = ("app", "resources", "codex.exe")

#: The marker Claude Desktop writes beside a Claude Code download it has checked.
_CLAUDE_VERIFIED = ".verified"


@dataclass(frozen=True)
class Program:
    """A vendor program chosen for a run, and why it was chosen."""

    path: str
    #: One of :data:`SOURCE_CONNECTION`, :data:`SOURCE_DESKTOP_APP`,
    #: :data:`SOURCE_FALLBACK`.
    source: str
    #: The receipt's reason, e.g. ``"Codex desktop app (OpenAI.Codex 26.1120.6357.0)"``.
    why: str


def _version_key(text: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in text.split("."))
    except ValueError:
        return None


def connection_program(path: str | None, vendor_program: str) -> Program | None:
    """The connection's ``program`` setting as a :class:`Program`, or ``None``."""
    if not path:
        return None
    return Program(
        path=str(path),
        source=SOURCE_CONNECTION,
        why=f"set on this connection (program); the {vendor_program} desktop app's "
        "copy is not used",
    )


def _registry_packages() -> Iterable[tuple[str, str]]:
    """``(package full name, PackageRootFolder)`` for every per-user package.

    Empty off Windows, and empty when the registry cannot be read: not finding
    the desktop app is a normal outcome that falls through to the next step.
    """
    if sys.platform != "win32":
        return ()
    try:
        import winreg
    except ImportError:  # pragma: no cover - winreg ships with CPython on Windows
        return ()
    found: list[tuple[str, str]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PACKAGE_REPOSITORY) as root:
            index = 0
            while True:
                try:
                    name = winreg.EnumKey(root, index)
                except OSError:
                    break
                index += 1
                if not name.startswith("OpenAI.Codex_"):
                    continue
                try:
                    with winreg.OpenKey(root, name) as package:
                        folder, _ = winreg.QueryValueEx(package, "PackageRootFolder")
                except OSError:
                    continue
                if isinstance(folder, str) and folder:
                    found.append((name, folder))
    except OSError:
        return ()
    return found


def codex_desktop_program(
    packages: Callable[[], Iterable[tuple[str, str]]] | None = None,
    is_file: Callable[[str], bool] = os.path.isfile,
) -> Program | None:
    """The Codex desktop app's ``codex.exe``, newest installed package first.

    A package entry can outlive its files for a moment during an app update,
    so each candidate is tested and the next-newest is tried if it is gone.
    """
    candidates: list[tuple[tuple[int, ...], str, str]] = []
    # Looked up at call time, not bound as a default, so the offline suite can
    # switch the registry off for every test in one place.
    for name, folder in (packages or _registry_packages)():
        match = _CODEX_PACKAGE.match(name)
        if not match:
            continue
        key = _version_key(match.group("version"))
        if key is None:
            continue
        candidates.append((key, match.group("version"), folder))
    for _, version, folder in sorted(candidates, reverse=True):
        path = os.path.join(folder, *_CODEX_IN_PACKAGE)
        if is_file(path):
            return Program(
                path=path,
                source=SOURCE_DESKTOP_APP,
                why=f"Codex desktop app (OpenAI.Codex {version})",
            )
    return None


def _claude_desktop_root() -> Path | None:
    """``%APPDATA%\\Claude\\claude-code`` on Windows, else ``None``."""
    if sys.platform != "win32":
        return None
    appdata = os.environ.get("APPDATA")
    return Path(appdata) / "Claude" / "claude-code" if appdata else None


def claude_desktop_program(root: Path | None = None) -> Program | None:
    """Claude Desktop's own verified Claude Code, newest version first.

    ``root`` defaults to Claude Desktop's folder on Windows; elsewhere there is
    no default and the answer is ``None``.
    """
    root = root if root is not None else _claude_desktop_root()
    if root is None:
        return None
    try:
        versions = [entry for entry in root.iterdir() if entry.is_dir()]
    except OSError:
        return None
    keyed = [(key, entry) for entry in versions if (key := _version_key(entry.name))]
    for _, version_dir in sorted(keyed, reverse=True):
        try:
            builds = [entry for entry in version_dir.iterdir() if entry.is_dir()]
        except OSError:
            continue
        verified: list[tuple[float, Path]] = []
        for build in builds:
            program = build / "claude.exe"
            try:
                if program.is_file() and (build / _CLAUDE_VERIFIED).is_file():
                    verified.append((program.stat().st_mtime, program))
            except OSError:
                continue
        if verified:
            _, program = max(verified)
            return Program(
                path=str(program),
                source=SOURCE_DESKTOP_APP,
                why=f"Claude Desktop's Claude Code ({version_dir.name})",
            )
    return None
