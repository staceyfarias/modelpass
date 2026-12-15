"""The hearing check, driven for real. **Spends allowance; the owner runs it.**

The offline half (tests/test_hearing.py) proves modelpass sends the test sound as
audio and grades an answer. Whether a real model on a real route *hears* it is
the one thing no fake can answer, and it is what the ``audio_input`` cell on
``openai-sdk`` rests on (driven by hand on 2026-12-14 through a monkeypatch;
this is the same drive through the shipped code).

One call, 12 s of audio, about 500-800 input tokens on ``openai-sdk``. Gated on
``MODELPASS_LIVE_HEARING=1`` as well as the ``live`` marker, so having a
subscription logged in is never enough on its own to start spending.

Set:

* ``MODELPASS_LIVE_HEARING=1`` -- the opt-in.
* ``MODELPASS_LIVE_HEARING_CONNECTION`` -- a configured connection whose runtime
  carries audio (default ``openai-sub``).
* ``MODELPASS_LIVE_HEARING_MODEL`` -- default ``gpt-6.3-astra``.
"""

from __future__ import annotations

import os

import pytest

from modelpass import Bridge
from modelpass.hearing import check_hearing

pytestmark = pytest.mark.live


@pytest.mark.skipif(
    os.environ.get("MODELPASS_LIVE_HEARING") != "1",
    reason="set MODELPASS_LIVE_HEARING=1 to spend one call on the hearing check",
)
def test_the_model_hears_the_test_sound():
    connection = os.environ.get("MODELPASS_LIVE_HEARING_CONNECTION", "openai-sub")
    model = os.environ.get("MODELPASS_LIVE_HEARING_MODEL", "gpt-6.3-astra")
    result = check_hearing(Bridge(), connection, model=model)
    print(result.to_dict())
    assert result.status == "passed", result.to_dict()
