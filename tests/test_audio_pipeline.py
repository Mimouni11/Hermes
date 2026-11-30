"""Audio gates and routing without external backends."""

from pathlib import Path

import pytest

from hermes import pipeline
from hermes.config import get_settings
from hermes.listen.stt import Transcript
from hermes.speak.tts import Speech
from hermes.state import Action


def test_accepted_audio_reaches_safety_and_tts(sine_wav: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline.stt, "transcribe_samples", lambda *args: Transcript(
        "C'est une urgence !", "fr", 2, (), 1.0, "test",
    ))
    monkeypatch.setattr(pipeline.tts, "synthesise", lambda text: Speech(
        sine_wav, text, 1.0, 16000, "test", False,
    ))
    result = pipeline.run_turn(sine_wav, pipeline.start_call())
    assert result.action is Action.ESCALATE
    assert result.transcript is not None and result.reply_audio is not None
    assert result.reply_audio.text == result.reply_text
    assert {"audio_quality", "stt", "safety", "tts"} <= result.timings_ms.keys()


def test_two_audio_rejections_stop_call_before_stt(noisy_wav: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline.stt, "transcribe_samples",
                        lambda *args: pytest.fail("rejected audio must not reach STT"))
    turns = pipeline.run_call([noisy_wav] * 3, speak=False)
    assert [turn.action for turn in turns] == [Action.ASK, Action.ESCALATE]
    assert all(turn.transcript is None for turn in turns)


def test_low_confidence_does_not_route_an_affirmative(
    sine_wav: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline.stt, "transcribe_samples", lambda *args: Transcript(
        "oui", "fr", 2, (), get_settings().min_confidence - 0.01, "test",
    ))
    monkeypatch.setattr(pipeline, "run_text_turn",
                        lambda *args, **kwargs: pytest.fail("low confidence must not reach booking"))
    state = pipeline.start_call()
    result = pipeline.run_turn(sine_wav, state, speak=False)
    assert result.action is Action.ASK and not result.end_call
    assert result.transcript is not None and state.audio_retries == 1
