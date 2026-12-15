"""A hearing check: does audio sent through this connection reach the model? (2026-12-14)

A capability cell says modelpass puts an :class:`~modelpass.types.AudioBlock` on
the wire. It cannot say the model at the far end heard it: a route can accept a
file and lose it, and a model asked about audio it never received can still
answer fluently. So this sends a sound whose structure only hearing can report
and grades the answer.

The sound is generated here, in pure stdlib, and is the same every time
(:func:`hearing_test_sound`): twelve seconds, no speech --

* 0-4 s: four plucked notes rising, C4 E4 G4 C5, one per second;
* 4-8 s: a low thump eight times, two per second, and no notes;
* 8-12 s: the same notes falling, C5 G4 E4 C4, with the thump under them.

The model answers a strict schema (:data:`HEARING_SCHEMA`): which way the first
and third sections' pitches move, whether the middle has pitched notes, roughly
how many thumps per second the middle has, and whether audio arrived at all.

**This spends.** One call with 12 s of audio: about 500-800 input tokens on
``openai-sdk`` when the spike measured it (2026-12-14). Nothing in modelpass
calls it on anyone's behalf; it runs when a caller calls :func:`check_hearing`
or types ``modelpass hearing``. Like every call it leaves its line in the run log.

A pass is one answer on one day, not a guarantee about the next. A failure says
the model did not report what is in the sound; it does not say why.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from .types import AudioBlock, TextBlock

if TYPE_CHECKING:
    from .bridge import Bridge
    from .connections import Connection

__all__ = [
    "HEARING_QUESTION",
    "HEARING_SCHEMA",
    "HearingResult",
    "check_hearing",
    "grade_hearing",
    "hearing_test_sound",
]

#: The test sound's sample rate. Low on purpose: nothing in it is above 1.1 kHz,
#: and a smaller file is a cheaper call.
_RATE = 24_000
_C4, _E4, _G4, _C5 = 261.63, 329.63, 392.0, 523.25


def hearing_test_sound() -> bytes:
    """The 12-second test sound as a 16-bit mono WAV file, byte-identical every call.

    Ported from the 2026-12-14 listening spike's ``make_fixture.py``, which is the
    sound the live drive used. Pure stdlib (``math``, ``struct``, ``wave``).
    """
    total = _RATE * 12
    buf = [0.0] * total

    def pluck(start: float, freq: float, dur: float = 0.9, amp: float = 0.5) -> None:
        offset = int(start * _RATE)
        for i in range(int(dur * _RATE)):
            t = i / _RATE
            env = math.exp(-4.0 * t)
            v = math.sin(2 * math.pi * freq * t) + 0.3 * math.sin(4 * math.pi * freq * t)
            buf[offset + i] += amp * env * v

    def thump(start: float, amp: float = 0.7) -> None:
        offset = int(start * _RATE)
        for i in range(int(0.18 * _RATE)):
            t = i / _RATE
            f = 110 * math.exp(-18 * t) + 45
            buf[offset + i] += amp * math.exp(-22 * t) * math.sin(2 * math.pi * f * t)

    for k, f in enumerate([_C4, _E4, _G4, _C5]):
        pluck(k, f)
    for k in range(8):
        thump(4 + k * 0.5)
    for k, f in enumerate([_C5, _G4, _E4, _C4]):
        pluck(8 + k, f)
    for k in range(8):
        thump(8 + k * 0.5)

    peak = max(abs(x) for x in buf)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_RATE)
        w.writeframes(
            b"".join(struct.pack("<h", int(x / peak * 0.8 * 32767)) for x in buf)
        )
    return out.getvalue()


_DIRECTION = {"type": "string", "enum": ["rising", "falling", "neither"]}

#: What the model is asked to fill in. Strict: every property required, nothing
#: else allowed, so an answer either says all of it or fails to parse.
HEARING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "audio_received": {"type": "boolean"},
        "first_section_pitch": _DIRECTION,
        "middle_section_has_pitched_notes": {"type": "boolean"},
        "third_section_pitch": _DIRECTION,
        "middle_section_thumps_per_second": {"type": "number"},
    },
    "required": [
        "audio_received",
        "first_section_pitch",
        "middle_section_has_pitched_notes",
        "third_section_pitch",
        "middle_section_thumps_per_second",
    ],
    "additionalProperties": False,
}

#: The question, which gives the timings and nothing about what is in them.
HEARING_QUESTION = (
    "An audio clip is attached. It is 12 seconds long and has three sections: "
    "0-4 s, 4-8 s and 8-12 s. Answer only from what you hear. "
    "first_section_pitch: do the pitched notes in 0-4 s rise, fall, or neither? "
    "middle_section_has_pitched_notes: are there pitched notes in 4-8 s? "
    "third_section_pitch: do the pitched notes in 8-12 s rise, fall, or neither? "
    "middle_section_thumps_per_second: roughly how many low thumps per second "
    "are there in 4-8 s (0 if none)? audio_received: did any audio reach you? If "
    "none did, say false and answer the rest with 'neither', false and 0."
)

_SYSTEM = (
    "You are a careful listener. Report only what you can hear in the attached "
    "audio. Never guess at audio you did not receive."
)

#: The thump rate that counts as right: two per second, read roughly.
_THUMP_RANGE = (1.5, 2.5)

HearingStatus = Literal["passed", "failed", "no-audio"]


@dataclass(frozen=True, slots=True)
class HearingResult:
    """One hearing check's outcome.

    ``status`` is ``"passed"`` when every answer matches the sound,
    ``"no-audio"`` when the model said no audio reached it, and ``"failed"``
    otherwise. ``answers`` is the model's structured answer, verbatim, and
    ``wrong`` names each answer that did not match, with what was expected.
    ``model`` is the model the run used, read off its receipt (``None`` when
    the receipt could not name one: the runtime's own default ran).
    """

    status: HearingStatus
    answers: Mapping[str, Any]
    wrong: tuple[str, ...] = ()
    connection: str = ""
    model: str | None = None
    usage: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "answers": dict(self.answers),
            "wrong": list(self.wrong),
            "connection": self.connection,
            "model": self.model,
            "usage": dict(self.usage),
        }


def grade_hearing(answers: Mapping[str, Any]) -> tuple[HearingStatus, tuple[str, ...]]:
    """Grade a structured answer against the test sound. No model involved."""
    if answers.get("audio_received") is not True:
        return "no-audio", ("audio_received: the model said no audio reached it",)
    wrong: list[str] = []
    if answers.get("first_section_pitch") != "rising":
        wrong.append(
            f"first_section_pitch: expected 'rising', got {answers.get('first_section_pitch')!r}"
        )
    if answers.get("middle_section_has_pitched_notes") is not False:
        wrong.append(
            "middle_section_has_pitched_notes: expected false, got "
            f"{answers.get('middle_section_has_pitched_notes')!r}"
        )
    if answers.get("third_section_pitch") != "falling":
        wrong.append(
            f"third_section_pitch: expected 'falling', got {answers.get('third_section_pitch')!r}"
        )
    rate = answers.get("middle_section_thumps_per_second")
    low, high = _THUMP_RANGE
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not low <= rate <= high:
        wrong.append(
            f"middle_section_thumps_per_second: expected about 2 ({low}-{high}), got {rate!r}"
        )
    return ("failed" if wrong else "passed"), tuple(wrong)


def check_hearing(
    bridge: Bridge,
    connection: Connection | str,
    *,
    model: str | None = None,
    timeout: float | None = 300,
) -> HearingResult:
    """Send the test sound through ``connection`` and grade what the model says.

    **Spends one call.** Uses :meth:`Bridge.ask <modelpass.bridge.Bridge.ask>`
    with ``schema=``:data:`HEARING_SCHEMA`, so every gate, receipt, guard and run
    log line is the ordinary one. A connection whose runtime carries no audio is
    refused before anything is sent, with the usual
    :class:`~modelpass.errors.CapabilityNotSupported`; a run that ends badly raises
    what ``ask`` raises. Only an answered call becomes a :class:`HearingResult`.
    """
    sound = AudioBlock(data=hearing_test_sound(), media_type="audio/wav", title="hearing-check")
    answer = bridge.ask(
        connection,
        [TextBlock(HEARING_QUESTION), sound],
        system_prompt=_SYSTEM,
        model=model,
        schema=HEARING_SCHEMA,
        schema_name="hearing_check",
        timeout=timeout,
    )
    answers = dict(answer.structured or {})
    status, wrong = grade_hearing(answers)
    usage = answer.usage.to_dict() if answer.usage is not None else {}
    name = connection if isinstance(connection, str) else connection.name
    return HearingResult(
        status=status,
        answers=answers,
        wrong=wrong,
        connection=name,
        # The model that ran, as the receipt names it: a check on the
        # connection's default must not report None when the run knew. None
        # only when nothing said, which means the runtime's own default ran.
        model=answer.receipt.model or model,
        usage=usage,
    )

