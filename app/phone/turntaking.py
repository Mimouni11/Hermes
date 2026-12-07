"""Deciding when the caller has finished talking, on 8 kHz phone frames.

Half-duplex: Hermès either speaks or listens, never both. No barge-in, which
means a caller who interrupts is ignored until the agent finishes its
sentence. That is a real limitation and it is the honest starting point — a
barge-in design has to decide what to do with the half-spoken reply, and that
is a dialogue question, not an audio one.

Two detectors, chosen at import:

- **webrtcvad**, if installed. It is what the spec asks for: trained on
  telephone-band speech, which is exactly this signal.
- **An energy gate**, otherwise, so this module runs on a machine where
  webrtcvad is not installed. It is genuinely worse — it cannot tell speech
  from a slammed door, and a noisy line raises its floor until quiet speech
  stops registering. `detector_name()` says which one is live, and the server
  logs it on startup, because every turn-taking number measured with the
  fallback has to be re-measured after webrtcvad is installed.

To install it (free, no model download):

    uv pip install webrtcvad

and add `webrtcvad` to `requirements.txt` and `pyproject.toml`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

try:  # pragma: no cover - depends on the machine
    import webrtcvad

    _HAVE_WEBRTCVAD = True
except ImportError:  # pragma: no cover - depends on the machine
    webrtcvad = None  # type: ignore[assignment]
    _HAVE_WEBRTCVAD = False


def detector_name() -> str:
    """Which detector is live, for the startup log and the report."""
    return "webrtcvad" if _HAVE_WEBRTCVAD else "energy-fallback"


#: Frames of noise used to set the energy gate's floor before it will call
#: anything speech. At 20 ms a frame that is half a second of listening.
_FLOOR_FRAMES = 25

#: How far above the measured noise floor a frame has to sit. 3x in amplitude
#: is about 9.5 dB, which separates speech from line hiss without needing
#: speech to be loud.
_FLOOR_MULTIPLE = 3.0

#: Below this the line is silent rather than quiet, and a floor measured from
#: it would make every breath speech.
_ABSOLUTE_FLOOR = 120.0


class EnergyVad:
    """A speech/not-speech gate from frame RMS and a rolling noise floor.

    Deliberately simple and deliberately labelled. It exists so the phone
    path is runnable without `webrtcvad`, not because it is good enough: it
    has no notion of speech structure, so a cough, a door or a DTMF tone all
    read as a turn.
    """

    def __init__(self) -> None:
        self._quiet: deque[float] = deque(maxlen=_FLOOR_FRAMES)
        self._floor = _ABSOLUTE_FLOOR

    def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
        samples = np.frombuffer(pcm, dtype="<i2")
        if samples.size == 0:
            return False
        level = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        speaking = level > max(self._floor * _FLOOR_MULTIPLE, _ABSOLUTE_FLOOR)
        if not speaking:
            # Only quiet frames update the floor, or a long utterance would
            # raise the bar until the caller's own voice fell under it.
            self._quiet.append(level)
            if self._quiet:
                self._floor = max(float(np.median(self._quiet)), _ABSOLUTE_FLOOR)
        return speaking


class WebrtcVad:
    """webrtcvad, which wants exactly 10, 20 or 30 ms of 8/16/32/48 kHz audio."""

    def __init__(self, aggressiveness: int) -> None:
        self._vad = webrtcvad.Vad(max(0, min(3, aggressiveness)))

    def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
        try:
            return bool(self._vad.is_speech(pcm, sample_rate))
        except Exception:
            # A frame of the wrong length raises. One malformed frame is not
            # worth ending a call over, so it counts as silence.
            return False


def make_vad(aggressiveness: int) -> WebrtcVad | EnergyVad:
    """Return the best detector available on this machine."""
    if _HAVE_WEBRTCVAD:
        return WebrtcVad(aggressiveness)
    return EnergyVad()


@dataclass
class Utterance:
    """One caller turn, as the collector saw it."""

    pcm: bytes
    #: Whether any speech was detected at all. False means a silent turn,
    #: which the pipeline's reject path owns rather than this module.
    had_speech: bool
    #: Why collecting stopped: "silence", "max_length", "no_speech" or
    #: "hangup". Logged per turn, because "max_length" repeating means the
    #: end-of-turn threshold is wrong rather than that callers are talkative.
    reason: str
    frames: int


class UtteranceCollector:
    """Feeds frames in, says when the caller has finished.

    Hysteresis in both directions, which is the whole job: a turn starts only
    after sustained voiced audio, so a click is not a turn, and ends only
    after sustained silence, so a mid-sentence pause is not the end of one.
    """

    def __init__(
        self,
        *,
        sample_rate: int,
        frame_ms: int,
        aggressiveness: int,
        speech_start_ms: int,
        silence_end_ms: int,
        max_utterance_s: float,
        no_speech_s: float,
    ) -> None:
        self._vad = make_vad(aggressiveness)
        self._rate = sample_rate
        self._frame_ms = max(1, frame_ms)
        self._start_frames = max(1, speech_start_ms // self._frame_ms)
        self._end_frames = max(1, silence_end_ms // self._frame_ms)
        self._max_frames = max(1, int(max_utterance_s * 1000 // self._frame_ms))
        self._idle_frames = max(1, int(no_speech_s * 1000 // self._frame_ms))
        self.reset()

    def reset(self) -> None:
        self._chunks: list[bytes] = []
        self._voiced_run = 0
        self._silent_run = 0
        self._idle = 0
        self._started = False
        # A short pre-roll kept while waiting, so the syllable that tripped
        # the start threshold is in the audio the STT gets rather than
        # clipped off the front of it.
        self._preroll: deque[bytes] = deque(maxlen=self._start_frames + 2)

    def feed(self, pcm: bytes) -> Utterance | None:
        """Add one frame. Returns the utterance once the turn is over."""
        speech = self._vad.is_speech(pcm, self._rate)

        if not self._started:
            self._preroll.append(pcm)
            if speech:
                self._voiced_run += 1
                self._idle = 0
                if self._voiced_run >= self._start_frames:
                    self._started = True
                    self._chunks = list(self._preroll)
                    self._silent_run = 0
                return None
            self._voiced_run = 0
            self._idle += 1
            if self._idle >= self._idle_frames:
                return Utterance(b"", had_speech=False, reason="no_speech", frames=0)
            return None

        self._chunks.append(pcm)
        self._silent_run = 0 if speech else self._silent_run + 1
        if self._silent_run >= self._end_frames:
            return self._finish("silence")
        if len(self._chunks) >= self._max_frames:
            return self._finish("max_length")
        return None

    def flush(self, reason: str = "hangup") -> Utterance | None:
        """Close off whatever was being collected, on hangup."""
        if not self._started or not self._chunks:
            return None
        return self._finish(reason)

    def _finish(self, reason: str) -> Utterance:
        pcm = b"".join(self._chunks)
        frames = len(self._chunks)
        self.reset()
        return Utterance(pcm=pcm, had_speech=True, reason=reason, frames=frames)
