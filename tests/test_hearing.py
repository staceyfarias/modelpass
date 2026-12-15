"""The hearing check: did the audio reach the model? (2026-12-14)

``audio_input`` says modelpass puts the file on the wire. It cannot say the model
heard it, so :mod:`modelpass.hearing` sends a sound whose structure only hearing
can report and grades the answer. What is held here, offline:

1. **The sound is the spike's sound**, generated in pure stdlib, byte-identical
   to the file the 2026-12-14 live drive used, and the same on every call.
2. **The question is strict**: a schema every answer must fill completely, which
   passes modelpass's own OpenAI strict-subset check (the ``openai-sdk`` route
   sends it as ``outputSchema``).
3. **The grade is the sound's structure**: rising, no pitched notes, falling,
   about two thumps a second -- and ``no-audio`` when the model says nothing
   arrived, which is a different finding from a wrong answer.
4. **It travels as an ordinary call** through ``Bridge.ask`` with an AudioBlock,
   so every gate applies: a runtime with no audio channel is refused before
   anything is sent.
5. **It never runs implicitly.** Only ``check_hearing`` and ``modelpass hearing``
   send it; ``check`` and ``verify`` do not.

The real drive is ``tests/live/test_hearing_live.py``, under the ``live`` marker.
"""

from __future__ import annotations

import hashlib
import io
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from modelpass import HearingResult as ExportedHearingResult
from modelpass import check_hearing as exported_check_hearing
from modelpass.bridge import Bridge
from modelpass.capabilities import CapabilityRegistry
from modelpass.cli import EXIT_FAILED, EXIT_OK, main
from modelpass.errors import CapabilityNotSupported
from modelpass.hearing import (
    HEARING_QUESTION,
    HEARING_SCHEMA,
    HearingResult,
    check_hearing,
    grade_hearing,
    hearing_test_sound,
)
from modelpass.runtimes import Runtime
from modelpass.schema import openai_strict_issues
from modelpass.store import ConnectionStore
from modelpass.testing import FakeAdapter, usage
from modelpass.types import AudioBlock, TextBlock
from test_document_blocks import ENV, _api_connection, _connection_for

#: SHA-256 of ``prototypes/listening-spike/make_fixture.py``'s output, the file
#: the 2026-12-14 live drive sent. The port must not drift from it.
SPIKE_SOUND_SHA256 = "260b693a68ac76047a5ff243ee68d92b61c1e8628ade65c8a7d32d5bf382559e"

RIGHT = {
    "audio_received": True,
    "first_section_pitch": "rising",
    "middle_section_has_pitched_notes": False,
    "third_section_pitch": "falling",
    "middle_section_thumps_per_second": 2,
}


def _bridge(tmp_path: Path, conn, structured_output) -> tuple[Bridge, FakeAdapter]:
    store = ConnectionStore(tmp_path / "modelpass-home")
    store.add(conn)
    fake = FakeAdapter(
        [usage(input_tokens=700, output_tokens=40)],
        runtime=conn.runtime,
        structured_output=structured_output,
    )
    bridge = Bridge(
        store=store,
        registry=CapabilityRegistry(),
        adapters={conn.runtime: fake},
        env=dict(ENV),
    )
    return bridge, fake


# --- 1. the sound ------------------------------------------------------------------


def test_the_sound_is_the_spikes_sound_and_the_same_every_time():
    sound = hearing_test_sound()
    assert hashlib.sha256(sound).hexdigest() == SPIKE_SOUND_SHA256
    assert hearing_test_sound() == sound
    with wave.open(io.BytesIO(sound)) as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24_000
        assert w.getnframes() == 24_000 * 12


# --- 2. the question -----------------------------------------------------------------


def test_the_schema_is_strict_and_asks_for_the_five_answers():
    assert set(HEARING_SCHEMA["required"]) == set(HEARING_SCHEMA["properties"]) == set(RIGHT)
    assert HEARING_SCHEMA["additionalProperties"] is False
    assert openai_strict_issues(HEARING_SCHEMA) == ()
    # The question gives the timings and none of the answers.
    for giveaway in ("rising", "falling", "thump"):
        assert f"are {giveaway}" not in HEARING_QUESTION
    assert "0-4 s" in HEARING_QUESTION and "8-12 s" in HEARING_QUESTION


# --- 3. the grade ----------------------------------------------------------------------


def test_the_right_answers_pass():
    assert grade_hearing(RIGHT) == ("passed", ())
    for rate in (1.5, 2.0, 2.5):
        assert grade_hearing({**RIGHT, "middle_section_thumps_per_second": rate})[0] == "passed"


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"first_section_pitch": "falling"}, "first_section_pitch"),
        ({"middle_section_has_pitched_notes": True}, "middle_section_has_pitched_notes"),
        ({"third_section_pitch": "neither"}, "third_section_pitch"),
        ({"middle_section_thumps_per_second": 4}, "middle_section_thumps_per_second"),
        ({"middle_section_thumps_per_second": True}, "middle_section_thumps_per_second"),
        ({"middle_section_thumps_per_second": "2"}, "middle_section_thumps_per_second"),
    ],
)
def test_each_wrong_answer_fails_and_is_named(change, named):
    status, wrong = grade_hearing({**RIGHT, **change})
    assert status == "failed"
    assert len(wrong) == 1 and wrong[0].startswith(named)


def test_no_audio_is_its_own_finding():
    status, wrong = grade_hearing({**RIGHT, "audio_received": False})
    assert status == "no-audio"
    assert "no audio" in wrong[0]
    assert grade_hearing({})[0] == "no-audio"


# --- 4. an ordinary call ------------------------------------------------------------------


def test_the_check_sends_the_sound_as_audio_with_the_schema_and_grades_the_answer(tmp_path):
    assert exported_check_hearing is check_hearing
    assert ExportedHearingResult is HearingResult
    bridge, fake = _bridge(tmp_path, _connection_for(Runtime.OPENAI_SDK), RIGHT)
    result = check_hearing(bridge, "api", model="gpt-6.3-astra")

    assert result.passed and result.status == "passed"
    assert result.answers == RIGHT and result.wrong == ()
    assert result.connection == "api" and result.model == "gpt-6.3-astra"
    assert result.usage["input_tokens"] == 700
    assert result.to_dict()["status"] == "passed"
    request = fake.requests[0]
    (sent,) = request.audio
    assert sent == AudioBlock(
        data=hearing_test_sound(), media_type="audio/wav", title="hearing-check"
    )
    (question,) = [m for m in request.messages if m.role.value == "user"]
    assert question.blocks[0] == TextBlock(HEARING_QUESTION)
    assert request.schema == HEARING_SCHEMA
    assert request.model == "gpt-6.3-astra"
    # One ordinary call: it is in the run log like any other.
    assert bridge.run_log.path.exists()


def test_the_result_names_the_model_that_ran_not_only_the_one_asked_for(tmp_path):
    """A check on the connection's default reports that default, off the receipt."""
    conn = replace(_connection_for(Runtime.OPENAI_SDK), model="gpt-6.3-astra")
    bridge, fake = _bridge(tmp_path, conn, RIGHT)
    result = check_hearing(bridge, "api")
    assert fake.requests[0].model == "gpt-6.3-astra"
    assert result.model == "gpt-6.3-astra"
    # Nothing named anywhere: the runtime's own default ran, and None says so.
    bridge, _ = _bridge(tmp_path / "b", _connection_for(Runtime.OPENAI_SDK), RIGHT)
    assert check_hearing(bridge, "api").model is None


def test_a_wrong_answer_and_a_no_audio_answer_come_back_as_results(tmp_path):
    bridge, _ = _bridge(
        tmp_path, _connection_for(Runtime.OPENAI_SDK), {**RIGHT, "third_section_pitch": "rising"}
    )
    result = check_hearing(bridge, "api")
    assert result.status == "failed" and not result.passed
    assert result.wrong[0].startswith("third_section_pitch")

    bridge, _ = _bridge(
        tmp_path / "b", _connection_for(Runtime.OPENAI_SDK), {**RIGHT, "audio_received": False}
    )
    assert check_hearing(bridge, "api").status == "no-audio"


def test_a_runtime_with_no_audio_channel_is_refused_before_anything_is_sent(tmp_path):
    bridge, fake = _bridge(tmp_path, _api_connection(), RIGHT)
    with pytest.raises(CapabilityNotSupported, match="audio_input"):
        check_hearing(bridge, "api")
    assert fake.preflights == [] and fake.requests == []


# --- 5. opt-in only: the command line -------------------------------------------------------


def test_modelpass_hearing_prints_the_grade_and_exits_zero_only_on_a_pass(tmp_path):
    bridge, fake = _bridge(tmp_path, _connection_for(Runtime.OPENAI_SDK), RIGHT)
    out, err = io.StringIO(), io.StringIO()
    code = main(["hearing", "api", "--model", "gpt-6.3-astra"], bridge=bridge, out=out, err=err)
    text = out.getvalue()
    assert code == EXIT_OK
    assert "This spends" in text
    assert "status       passed" in text
    assert "first_section_pitch" in text
    assert fake.requests[0].model == "gpt-6.3-astra"

    bridge, _ = _bridge(
        tmp_path / "b", _connection_for(Runtime.OPENAI_SDK), {**RIGHT, "audio_received": False}
    )
    out = io.StringIO()
    assert main(["hearing", "api"], bridge=bridge, out=out, err=io.StringIO()) == EXIT_FAILED
    assert "status       no-audio" in out.getvalue()


def test_modelpass_hearing_on_a_runtime_without_audio_says_so_and_sends_nothing(tmp_path):
    bridge, fake = _bridge(tmp_path, _api_connection(), RIGHT)
    err = io.StringIO()
    assert main(["hearing", "api"], bridge=bridge, out=io.StringIO(), err=err) == EXIT_FAILED
    assert "audio_input" in err.getvalue()
    assert fake.requests == []


def test_check_and_verify_never_send_the_sound(tmp_path):
    bridge, fake = _bridge(tmp_path, _connection_for(Runtime.OPENAI_SDK), RIGHT)
    main(["check", "api"], bridge=bridge, out=io.StringIO(), err=io.StringIO())
    main(["verify", "api"], bridge=bridge, out=io.StringIO(), err=io.StringIO())
    assert fake.requests == []
