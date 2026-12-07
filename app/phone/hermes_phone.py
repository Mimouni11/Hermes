"""Hermès over the phone: AudioSocket in, the real pipeline, speech back out.

Same transport as `audiosocket_echo.py`, which stays as it is for debugging
the link on its own. This one puts a call through `pipeline.run_turn`.

    uv run python app/phone/hermes_phone.py

**It reuses the pipeline rather than reimplementing it.** Each utterance is
resampled to 16 kHz, written to a temporary WAV, and handed to
`pipeline.run_turn` — the same entry point the Gradio bench uses. That buys
the audio gate, the SNR reject, the STT confidence floor, the retry counter,
the escalation guard and the booking rules exactly as they were measured, and
it means this file holds no opinion of its own about what a turn means. The
temp WAV is the price, and it is a few tens of kilobytes per turn.

**Two rates, and neither is negotiable.** AudioSocket is 8 kHz; the pipeline
and every STT number in this project are 16 kHz. Each utterance is resampled
up on the way in and each reply down on the way out. Whether Whisper still
reads telephone-band audio can only be answered from the transcripts of real
calls, which is why the caller audio is kept.

**Asterisk's UUID is not an identifier.** Ubuntu's Asterisk build ships
without `func_uuid`, so the UUID message is the same value on every call. It
is logged for the record and otherwise ignored; the call id is ours, from
`logging_utils.new_call_id`.

Half-finished on purpose:

- **No barge-in.** While Hermès speaks, incoming audio is counted and
  dropped. A caller who interrupts is not heard until the sentence ends.
- **Turn-taking runs on an energy gate unless `webrtcvad` is installed.** The
  startup line says which one is live. See `turntaking.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
import uuid
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audiosocket_echo import (  # noqa: E402
    TYPE_AUDIO,
    TYPE_ERROR,
    TYPE_HANGUP,
    TYPE_UUID,
    CallRecorder,
    frame,
    read_message,
)
from turntaking import UtteranceCollector, Utterance, detector_name  # noqa: E402

from hermes import pipeline  # noqa: E402
from hermes.config import get_settings  # noqa: E402
from hermes.infra import logging_utils  # noqa: E402
from hermes.infra.logging_utils import get_logger  # noqa: E402
from hermes.speak import tts  # noqa: E402
from hermes.state import DialogueState  # noqa: E402

LOG = get_logger("hermes.phone")

#: The pipeline's rate. Everything measured in WP2 was measured here.
PIPELINE_SR = 16_000


# --------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------

def pcm_to_float(pcm: bytes) -> np.ndarray:
    """Signed 16-bit little-endian bytes to float32 in [-1, 1]."""
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm(samples: np.ndarray) -> bytes:
    """Float back to signed 16-bit, clipped.

    Clipped rather than normalised: Piper's output already sits near full
    scale, and normalising per reply would make the agent's volume wander
    between turns.
    """
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def resample(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples
    return np.asarray(soxr.resample(samples, source_sr, target_sr), dtype=np.float32)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV as float32 mono."""
    with wave.open(str(path), "rb") as handle:
        rate, channels, width = (
            handle.getframerate(), handle.getnchannels(), handle.getsampwidth(),
        )
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit audio, got {width * 8}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    """Write float32 mono as a 16-bit WAV."""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(float_to_pcm(samples))


def into_frames(pcm: bytes, size: int) -> list[bytes]:
    """Split to fixed-size frames, padding the last with silence.

    Asterisk expects whole frames. A short final frame is the kind of thing
    that works on one build and clicks on another, so it is padded here.
    """
    chunks = [pcm[at:at + size] for at in range(0, len(pcm), size)]
    if chunks and len(chunks[-1]) < size:
        chunks[-1] = chunks[-1] + b"\x00" * (size - len(chunks[-1]))
    return chunks


# --------------------------------------------------------------------------
# One call
# --------------------------------------------------------------------------

@dataclass
class TurnTiming:
    """Stage latencies for one turn, in milliseconds.

    Measured from the end of the caller's speech, because that is when the
    caller starts waiting. Timing from the start of their turn flatters the
    system by however long they talked.
    """

    turn_index: int
    stt_ms: float = 0.0
    step_ms: float = 0.0
    tts_ms: float = 0.0
    first_frame_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class PhoneCall:
    """One call: its dialogue state, its transcript file, and its timings."""

    call_id: str
    state: DialogueState
    peer: str
    recorder: CallRecorder
    transcript_path: Path
    asterisk_uuid: str | None = None
    timings: list[TurnTiming] = field(default_factory=list)
    speaking: bool = False
    dropped_while_speaking: int = 0
    turn_index: int = 0


def _known_names(state: DialogueState) -> tuple[str, ...]:
    return (state.patient_name,) if state.patient_name else ()


def append_transcript(call: PhoneCall, record: dict[str, object]) -> None:
    """Append one anonymised line to this call's transcript.

    Scrubbed with the same functions the JSONL call log uses: the caller's
    side fully, the agent's for names only. A phone transcript is the most
    identifying artefact this project produces, so it gets the same treatment
    as the log rather than a looser one.
    """
    try:
        call.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        with open(call.transcript_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        LOG.warning("call %s: could not write the transcript: %s", call.call_id, exc)


async def send_audio(
    writer: asyncio.StreamWriter, samples: np.ndarray, source_sr: int,
) -> float:
    """Send audio down the line in real time. Returns ms to the first frame.

    Paced deliberately. Asterisk's jitter buffer drops audio that arrives
    faster than it plays, so a reply written in one burst is heard with holes
    in it. Each frame's deadline is computed from the start of the send rather
    than from the previous frame, so the error does not accumulate over a long
    reply.
    """
    settings = get_settings()
    rate, frame_ms = settings.audiosocket_sample_rate, settings.audiosocket_frame_ms
    frame_bytes = rate * 2 * frame_ms // 1000
    frame_s = frame_ms / 1000.0

    pcm = float_to_pcm(resample(samples, source_sr, rate))
    chunks = into_frames(pcm, frame_bytes)
    started = time.perf_counter()
    first_frame_ms = 0.0

    for index, chunk in enumerate(chunks):
        writer.write(frame(TYPE_AUDIO, chunk))
        await writer.drain()
        if index == 0:
            first_frame_ms = (time.perf_counter() - started) * 1000
        delay = started + (index + 1) * frame_s - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    return first_frame_ms


async def speak(
    call: PhoneCall, writer: asyncio.StreamWriter, text: str,
    speech_path: Path | None = None,
) -> tuple[float, float]:
    """Say one line. Returns (tts_ms, first_frame_ms).

    `speech_path` is the WAV `run_turn` already synthesised; without one the
    text is synthesised here, which is how the greeting is spoken.
    """
    loop = asyncio.get_running_loop()
    tts_ms = 0.0
    if speech_path is None:
        started = time.perf_counter()
        try:
            speech = await loop.run_in_executor(None, tts.synthesise, text)
        except (OSError, RuntimeError) as exc:
            LOG.error("call %s: TTS failed, nothing to play: %s", call.call_id, exc)
            return 0.0, 0.0
        tts_ms = (time.perf_counter() - started) * 1000
        speech_path = speech.path

    try:
        samples, rate = await loop.run_in_executor(None, read_wav, Path(speech_path))
    except (OSError, ValueError, wave.Error) as exc:
        LOG.error("call %s: could not read the reply audio: %s", call.call_id, exc)
        return tts_ms, 0.0

    call.speaking = True
    try:
        first_frame_ms = await send_audio(writer, samples, rate)
    finally:
        call.speaking = False
    return tts_ms, first_frame_ms


async def run_caller_turn(
    call: PhoneCall, writer: asyncio.StreamWriter, utterance: Utterance,
    workdir: Path,
) -> bool:
    """Put one utterance through the pipeline and speak the reply.

    Returns whether the call should end.

    The pipeline is blocking — STT, one model call, Piper — so it runs in a
    thread. Without that, one caller's model call would stall every other
    call on the server.
    """
    settings = get_settings()
    loop = asyncio.get_running_loop()
    call.turn_index += 1
    timing = TurnTiming(turn_index=call.turn_index)
    started = time.perf_counter()

    heard = resample(pcm_to_float(utterance.pcm), settings.audiosocket_sample_rate,
                     PIPELINE_SR)
    turn_wav = workdir / f"{call.call_id}-{call.turn_index}.wav"
    await loop.run_in_executor(None, write_wav, turn_wav, heard, PIPELINE_SR)

    try:
        result = await loop.run_in_executor(
            None, lambda: pipeline.run_turn(turn_wav, call.state, speak=True),
        )
    except Exception as exc:  # noqa: BLE001 - a turn must not kill the call
        LOG.exception("call %s: the turn failed: %s", call.call_id, exc)
        await speak(call, writer, "J'ai un problème technique. Je vous passe un collègue.")
        return True
    finally:
        with contextlib.suppress(OSError):
            turn_wav.unlink()

    timing.stt_ms = result.timings_ms.get("stt", 0.0)
    timing.step_ms = sum(
        ms for stage, ms in result.timings_ms.items()
        if stage not in ("stt", "audio_quality", "tts")
    )
    reply_path = Path(result.reply_audio.path) if result.reply_audio else None
    tts_ms, timing.first_frame_ms = await speak(
        call, writer, result.reply_text, reply_path,
    )
    timing.tts_ms = result.timings_ms.get("tts", tts_ms)
    timing.total_ms = (time.perf_counter() - started) * 1000
    call.timings.append(timing)

    known = _known_names(call.state)
    caller_text = result.transcript.text if result.transcript else ""
    append_transcript(call, {
        "call_id": call.call_id,
        "turn": call.turn_index,
        "caller": logging_utils.scrub(caller_text, known_names=known),
        "reply": logging_utils.scrub_reply(result.reply_text, known_names=known),
        "action": result.action.value if result.action else None,
        "intent": result.intent.intent.value if result.intent else None,
        "routing": result.intent.reason if result.intent else None,
        "frustration": result.frustration.level if result.frustration else None,
        "escalation": (
            result.escalation.reason.value
            if result.escalation and result.escalation.reason else None
        ),
        "stt_confidence": result.transcript.confidence if result.transcript else None,
        "snr_db": result.audio_report.snr_db if result.audio_report else None,
        "vad_reason": utterance.reason,
        "timing_ms": asdict(timing),
    })

    LOG.info(
        "call %s turn %d [%s] %r -> %r | intent=%s route=%s frustration=%s | "
        "stt=%.0f step=%.0f tts=%.0f first_frame=%.0f total=%.0fms",
        call.call_id, call.turn_index, utterance.reason,
        logging_utils.scrub(caller_text, known_names=known),
        logging_utils.scrub_reply(result.reply_text, known_names=known),
        result.intent.intent.value if result.intent else None,
        result.intent.reason if result.intent else None,
        result.frustration.level if result.frustration else None,
        timing.stt_ms, timing.step_ms, timing.tts_ms,
        timing.first_frame_ms, timing.total_ms,
    )
    return bool(result.end_call)


async def handle_call(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, workdir: Path,
) -> None:
    """Serve one call from greeting to hangup."""
    settings = get_settings()
    info = writer.get_extra_info("peername")
    call_id = logging_utils.new_call_id()
    state = pipeline.start_call()
    # Our id, not Asterisk's, and not the uuid `start_call` generated either —
    # one id for the audio, the transcript and the call log.
    state.call_id = call_id

    call = PhoneCall(
        call_id=call_id,
        state=state,
        peer=f"{info[0]}:{info[1]}" if info else "?",
        recorder=CallRecorder(call_id),
        transcript_path=settings.paths.phone_audio / f"{call_id}.jsonl",
    )
    collector = UtteranceCollector(
        sample_rate=settings.audiosocket_sample_rate,
        frame_ms=settings.audiosocket_frame_ms,
        aggressiveness=settings.vad_aggressiveness,
        speech_start_ms=settings.vad_speech_start_ms,
        silence_end_ms=settings.vad_silence_end_ms,
        max_utterance_s=settings.vad_max_utterance_s,
        no_speech_s=settings.vad_no_speech_s,
    )
    LOG.info("call %s connected from %s", call_id, call.peer)
    reason = "eof"

    try:
        await speak(call, writer, pipeline.greeting())

        while True:
            message = await read_message(reader)
            if message is None:
                break
            kind, payload = message

            if kind == TYPE_UUID:
                with contextlib.suppress(ValueError, TypeError):
                    call.asterisk_uuid = str(uuid.UUID(bytes=payload))
                LOG.info("call %s: Asterisk uuid %s (not used as an id)",
                         call_id, call.asterisk_uuid)

            elif kind == TYPE_AUDIO:
                call.recorder.write(payload)
                if call.speaking:
                    # Half-duplex: no barge-in. Counted so the log says how
                    # much the caller tried to say over the agent.
                    call.dropped_while_speaking += 1
                    continue
                utterance = collector.feed(payload)
                if utterance is None:
                    continue
                if not utterance.had_speech:
                    LOG.info("call %s: %.0fs with no speech", call_id,
                             settings.vad_no_speech_s)
                    collector.reset()
                    if await run_caller_turn(call, writer, utterance, workdir):
                        reason = "ended"
                        break
                    continue
                if await run_caller_turn(call, writer, utterance, workdir):
                    reason = "ended"
                    break

            elif kind == TYPE_HANGUP:
                reason = "hangup"
                break

            elif kind == TYPE_ERROR:
                LOG.warning("call %s: Asterisk error 0x%02x", call_id,
                            payload[0] if payload else -1)

        if reason == "ended":
            writer.write(frame(TYPE_HANGUP))
            await writer.drain()

    except (ConnectionResetError, BrokenPipeError):
        reason = "reset"
    except asyncio.CancelledError:
        reason = "cancelled"
        raise
    finally:
        collector.flush()
        call.recorder.close()
        with contextlib.suppress(Exception):
            pipeline.end_call(call.state, outcome=f"phone_{reason}")
            pipeline.flush_call_log(call.state)
        LOG.info(
            "call %s %s: %d turns, %d frames dropped while speaking, wav=%s",
            call_id, reason, call.turn_index, call.dropped_while_speaking,
            call.recorder.path or "none",
        )
        writer.close()
        with contextlib.suppress(ConnectionResetError, BrokenPipeError, OSError):
            await writer.wait_closed()


# --------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------

async def serve(workdir: Path) -> None:
    settings = get_settings()
    host, port = settings.audiosocket_host, settings.audiosocket_port

    LOG.info("loading the models once, before the first call")
    loaded = await asyncio.get_running_loop().run_in_executor(None, pipeline.warm_up)
    LOG.info("warm: %s", loaded)

    async def connected(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> None:
        await handle_call(reader, writer, workdir)

    server = await asyncio.start_server(connected, host, port)
    LOG.info(
        "Hermès on %s:%d — %d Hz mono s16le, %d ms frames, turn-taking via %s",
        host, port, settings.audiosocket_sample_rate,
        settings.audiosocket_frame_ms, detector_name(),
    )
    LOG.info("audio and transcripts in %s", settings.paths.phone_audio)
    if detector_name() != "webrtcvad":
        LOG.warning(
            "webrtcvad is not installed, so turn-taking is the energy "
            "fallback: `uv pip install webrtcvad`, and re-measure afterwards",
        )
    async with server:
        await server.serve_forever()


def main() -> int:
    with TemporaryDirectory(prefix="hermes-phone-") as workdir:
        try:
            asyncio.run(serve(Path(workdir)))
        except KeyboardInterrupt:
            LOG.info("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
