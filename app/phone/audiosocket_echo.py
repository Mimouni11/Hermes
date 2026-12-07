"""Asterisk AudioSocket echo server — the phone link, with no Hermès in it.

The point is to prove the transport before any dialogue runs over it. It
accepts a call, sends every audio frame straight back, and writes what it
received to a WAV, so three questions can be answered separately from anything
the agent does:

- does Asterisk connect, and does the framing survive a real call;
- does audio flow both ways, at the rate and frame size the protocol claims;
- what will the STT actually be fed.

**8 kHz is not a choice.** AudioSocket is fixed at 8 kHz signed 16-bit mono,
and the rest of this project runs at 16 kHz — `conftest.AUDIO_SR`, the test
clips, and `stt`. So the WAVs this writes are *half* the rate the pipeline has
ever been measured on, and the first thing to look at is whether Whisper still
reads them. That is the whole reason this saves the audio instead of only
counting it.

Run it:

    uv run python app/phone/audiosocket_echo.py

Protocol. Every message is a 1-byte type, a 2-byte big-endian length, and
that many bytes of payload:

    0x01  the call's UUID, 16 raw bytes
    0x10  audio, normally 320 bytes = 20 ms at 8 kHz
    0x00  hangup, no payload
    0xff  an error from Asterisk, one status byte

The protocol has no authentication of any kind. Anything that can reach the
port is a call, which is why `audiosocket_host` is loopback by default.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hermes.config import get_settings  # noqa: E402
from hermes.infra.logging_utils import get_logger  # noqa: E402

#: Message types, from the AudioSocket specification.
TYPE_HANGUP = 0x00
TYPE_UUID = 0x01
TYPE_ERROR = 0xFF
TYPE_AUDIO = 0x10

#: The fixed header: type, then a big-endian 16-bit payload length.
HEADER_BYTES = 3

#: A 16-bit length field cannot describe more than this, so a frame claiming
#: more means the stream is out of sync rather than that the call is loud.
MAX_PAYLOAD = 0xFFFF

LOG = get_logger("hermes.phone")


@dataclass
class CallStats:
    """What one connection did, for the line logged when it ends."""

    peer: str
    call_id: str = "unknown"
    frames: int = 0
    audio_bytes: int = 0
    echoed: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def seconds(self) -> float:
        """Audio duration, from the byte count rather than the wall clock.

        Deliberately not elapsed time: the difference between the two is the
        interesting number. Wall clock includes silence Asterisk never sent,
        so a call whose `seconds` is well under its elapsed time means frames
        were dropped somewhere.
        """
        rate = get_settings().audiosocket_sample_rate
        return self.audio_bytes / (rate * 2)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started


def frame(kind: int, payload: bytes = b"") -> bytes:
    """Build one AudioSocket message."""
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload too long for a 16-bit length: {len(payload)}")
    return bytes([kind]) + len(payload).to_bytes(2, "big") + payload


class CallRecorder:
    """Writes one call's received audio to a WAV, opened on the first frame.

    Lazily, and incrementally. Lazily because the name comes from the UUID
    message, which arrives before any audio but is not guaranteed to;
    incrementally because a long call should not be held in memory to be
    written once at the end.
    """

    def __init__(self, call_id: str) -> None:
        settings = get_settings()
        self._directory = settings.paths.phone_audio
        self._rate = settings.audiosocket_sample_rate
        self._call_id = call_id
        self._handle: wave.Wave_write | None = None
        self.path: Path | None = None

    def write(self, payload: bytes) -> None:
        if self._handle is None:
            self._directory.mkdir(parents=True, exist_ok=True)
            self.path = self._directory / f"{self._call_id}.wav"
            self._handle = wave.open(str(self.path), "wb")
            self._handle.setnchannels(1)
            self._handle.setsampwidth(2)
            self._handle.setframerate(self._rate)
        self._handle.writeframes(payload)

    def close(self) -> None:
        """Close the file, patching the WAV header with the real length.

        A WAV's header carries its own length, so a file whose writer was
        never closed is truncated-looking even though the samples are there.
        Hence the `finally` at the call site.
        """
        if self._handle is not None:
            with contextlib.suppress(OSError):
                self._handle.close()
            self._handle = None


async def read_message(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    """Read one whole message, or None at end of stream.

    `readexactly` rather than `read`, because a TCP read returns whatever has
    arrived: a 320-byte frame can turn up as two reads, and treating the first
    as a whole message desynchronises every frame after it. That is the bug
    this function exists to not have.
    """
    try:
        header = await reader.readexactly(HEADER_BYTES)
    except asyncio.IncompleteReadError:
        return None
    kind = header[0]
    length = int.from_bytes(header[1:3], "big")
    if length == 0:
        return kind, b""
    try:
        return kind, await reader.readexactly(length)
    except asyncio.IncompleteReadError:
        return None


def call_id_from(payload: bytes) -> str:
    """Format the UUID message as a string that is safe to put in a path.

    Never the raw bytes: they come off the network and are about to become a
    filename. `uuid.UUID` both validates the length and renders hex, so a
    malformed or hostile payload cannot escape the directory — it falls back
    to a generated id instead.
    """
    try:
        return str(uuid.UUID(bytes=payload))
    except (ValueError, TypeError):
        LOG.warning("unusable UUID payload of %d bytes; generating one", len(payload))
        return f"unknown-{uuid.uuid4()}"


async def handle_call(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Serve one call: echo its audio, record it, log what happened.

    `asyncio.start_server` runs this as its own task per connection, which is
    all "handle several calls concurrently" needs — there is no shared state
    between calls to protect.
    """
    info = writer.get_extra_info("peername")
    stats = CallStats(peer=f"{info[0]}:{info[1]}" if info else "?")
    recorder: CallRecorder | None = None
    reason = "eof"
    LOG.info("call connected from %s", stats.peer)

    try:
        while True:
            message = await read_message(reader)
            if message is None:
                break
            kind, payload = message

            if kind == TYPE_UUID:
                stats.call_id = call_id_from(payload)
                recorder = CallRecorder(stats.call_id)
                LOG.info("call %s from %s", stats.call_id, stats.peer)

            elif kind == TYPE_AUDIO:
                stats.frames += 1
                stats.audio_bytes += len(payload)
                if recorder is None:
                    # Audio before the UUID. Allowed by nothing, but a
                    # recorder that refuses to start loses the whole call.
                    LOG.warning("audio before the UUID message; recording anyway")
                    recorder = CallRecorder(stats.call_id)
                recorder.write(payload)
                writer.write(frame(TYPE_AUDIO, payload))
                await writer.drain()
                stats.echoed += 1

            elif kind == TYPE_HANGUP:
                reason = "hangup"
                break

            elif kind == TYPE_ERROR:
                code = payload[0] if payload else -1
                LOG.warning("call %s: Asterisk reported error 0x%02x",
                            stats.call_id, code)

            else:
                LOG.warning("call %s: unknown message type 0x%02x, %d bytes",
                            stats.call_id, kind, len(payload))

    except (ConnectionResetError, BrokenPipeError):
        reason = "reset"
    except asyncio.CancelledError:
        reason = "cancelled"
        raise
    finally:
        if recorder is not None:
            recorder.close()
        LOG.info(
            "call %s %s: %d frames, %d echoed, %.2fs audio in %.2fs wall, wav=%s",
            stats.call_id, reason, stats.frames, stats.echoed,
            stats.seconds, stats.elapsed,
            recorder.path if recorder and recorder.path else "none",
        )
        writer.close()
        with contextlib.suppress(ConnectionResetError, BrokenPipeError, OSError):
            await writer.wait_closed()


async def serve() -> None:
    """Listen until interrupted."""
    settings = get_settings()
    host, port = settings.audiosocket_host, settings.audiosocket_port
    server = await asyncio.start_server(handle_call, host, port)
    expected = settings.audiosocket_sample_rate * 2 * settings.audiosocket_frame_ms // 1000
    LOG.info(
        "AudioSocket echo on %s:%d — %d Hz mono s16le, %d ms frames (%d bytes)",
        host, port, settings.audiosocket_sample_rate,
        settings.audiosocket_frame_ms, expected,
    )
    LOG.info("recording calls to %s", settings.paths.phone_audio)
    async with server:
        await server.serve_forever()


def main() -> int:
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        LOG.info("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
