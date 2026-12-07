# WP8 — The phone link

**Status:** built, not yet proven. Three scripts exist, compile, and have never
carried a real call.

Beyond the original plan, which `docs/README.md` describes as seven packages.
WP1–WP7 deliver an agent you reach through the Gradio bench; this one is about
reaching it by dialling. Nothing in WP1–WP7 assumed a telephone, and two of its
assumptions turn out not to survive one — see Decisions 3 and 4.

**Done when:** a caller dials in, books an appointment, asks a practical
question and raises a medical one, and the per-turn latency and the 8 kHz
transcripts are written down.

## Scope

An Asterisk **AudioSocket** front-end. Asterisk owns the SIP leg, the codecs
and the network; this project owns one TCP connection carrying raw audio.

What that buys: no SIP stack here, no RTP, no jitter buffer, no NAT. What it
costs: AudioSocket is 8 kHz and gives no control over it, which is Decision 4.

Out of scope: dialplan and Asterisk configuration, any PSTN or trunk
arrangement, and barge-in (Decision 3).

## What is built

Three scripts in `app/phone/`, and **none of them is covered by the test
suite** — the 672 tests are unchanged by this package. See Risks.

| File | What it is |
|---|---|
| `audiosocket_echo.py` | Transport only, no Hermès. Echoes every frame back and writes the received audio to `logs/phone/<uuid>.wav`. |
| `turntaking.py` | VAD and utterance segmentation on 8 kHz frames. |
| `hermes_phone.py` | The bridge: greeting, then a turn per utterance. |

The echo server stays as it is. When a call goes wrong, the first question is
whether the link or the dialogue broke, and that is only cheap to answer if
something with no dialogue in it can still take a call.

### The protocol, in three lines

Every message is a 1-byte type, a 2-byte big-endian length, and that many
bytes of payload. `0x01` the call UUID (16 bytes), `0x10` audio (320 bytes =
20 ms of 8 kHz signed 16-bit mono), `0x00` hangup, `0xff` an error from
Asterisk.

Frames are read with `readexactly`, never `read`. A TCP read returns whatever
has arrived, so a 320-byte frame can turn up as two reads, and treating the
first as a whole message desynchronises every frame after it. That is the bug
the framing function exists to not have.

There is **no authentication of any kind** in AudioSocket. Anything that can
reach the port is a call, which is why `audiosocket_host` defaults to
loopback.

## Decision 1 — reuse `pipeline.run_turn`, at the cost of a temp WAV

The brief this was built from referred to `orchestrator.step`. There is no such
function: the entry points are `pipeline.run_turn` (audio) and
`run_text_turn` (text).

`run_turn` takes a **path**, and a phone turn is PCM in memory. Two ways out:
add an in-memory entry point, or write the utterance to a temporary WAV.

**Chosen: the temp WAV.** `run_turn`'s body is `load_audio → check_samples →
transcribe_samples → run_text_turn`, so going through it buys the audio
quality gate, the SNR reject, the STT confidence floor, the retry counter, the
escalation guard and every booking rule *exactly as they were measured in
WP2–WP7*. An in-memory path would have been a second route into the pipeline
with its own opinion about what a turn is, and the first time the two
disagreed the phone would behave differently from the bench for reasons nobody
could reproduce.

The cost is a few tens of kilobytes written and deleted per turn. That is the
cheaper mistake.

## Decision 2 — Asterisk's UUID is not an identifier

Ubuntu's Asterisk package is built without `func_uuid`, so the `0x01` message
carries the same value on every call. Using it as a key would silently merge
every call in the logs into one.

It is logged for the record and otherwise ignored. The call id comes from
`logging_utils.new_call_id()` and is written onto `state.call_id`, so the
caller audio, the per-call transcript and WP7's call log all key on one id.

The UUID payload is also 16 bytes off the network that are about to become a
filename, so it goes through `uuid.UUID(bytes=...)` first — which validates
the length and renders hex, so a malformed or hostile payload cannot escape
`logs/phone/`.

## Decision 3 — half-duplex, and barge-in is a dialogue problem

While Hermès speaks, incoming audio is counted and dropped. A caller who
interrupts is not heard until the sentence finishes.

This is a real limitation and it is the honest starting point, because
barge-in is not an audio feature. Cutting the reply off mid-sentence raises a
question this project has no answer for yet: **what did the caller hear?** The
agent's turn is already in `state.turns` and already in the next prompt's
history, so a reply that was interrupted after four words is recorded as
though it was spoken in full — and the model then reasons about an offer the
caller never received. Three slots read out, cut off after the first, and the
caller says "le deuxième": the deterministic reader resolves it against three
offers the caller only partly heard.

So barge-in needs the dialogue state to track *delivered* rather than *spoken*
text, which is a WP6 change, not a WP8 one. The count of frames dropped while
speaking is logged per call, so the first question — how often callers actually
interrupt — has an answer before the feature is designed.

## Decision 4 — 8 kHz, and every STT number in this project is at 16 kHz

AudioSocket is fixed at 8 kHz signed 16-bit mono. The pipeline, the test
clips, `conftest.AUDIO_SR` and every WER measurement in WP2 are at 16 kHz.

Each utterance is resampled up to 16 kHz on the way in and each reply down to
8 kHz on the way out, with `soxr`. **Resampling does not restore the band the
phone network removed.** Upsampling 8 kHz audio gives Whisper the sample rate
it expects and none of the information above 4 kHz that it was trained on, and
French fricatives — /s/, /ʃ/, /f/ — live largely up there. So "droite" and
"trois" are plausibly harder on a phone than on the bench, and the exam
gazetteer's fuzzy matching is downstream of whatever that does to the
transcript.

**This is unmeasured and must not be assumed either way.** It is the single
largest open question in the package, and it is why the caller audio is
written to disk rather than only counted: the answer is in the transcripts of
real calls, read against what was actually said.

## Decision 5 — webrtcvad, with a labelled fallback

Turn-taking needs to know when the caller stopped talking. `webrtcvad` is the
right tool — it is trained on telephone-band speech, which is precisely this
signal — and it is now installed as `webrtcvad-wheels`, the same library with
prebuilt wheels, which imports as `webrtcvad` so nothing in the code names the
fork.

An energy gate stands in when it is absent, so the scripts run on a machine
without it. It is genuinely worse: it has no notion of speech structure, so a
cough, a door or a DTMF tone all read as a turn, and a noisy line raises its
floor until quiet speech stops registering.

`turntaking.detector_name()` reports which is live and the server logs it on
startup, with a warning when it is the fallback. **Any turn-taking threshold
measured on the fallback has to be re-measured on `webrtcvad`.** The point of
labelling it is that a number measured with the wrong detector is worse than
no number.

Hysteresis in both directions is the actual work. A turn starts only after
~200 ms of voiced frames, so a line click is not a turn; it ends only after
~700 ms of silence, so a mid-sentence pause is not the end of one. A short
pre-roll is kept while waiting, so the syllable that *tripped* the start
threshold is in the audio the STT gets rather than clipped off the front of
it — without it, every utterance loses its first consonant, which is the one
the gazetteer needs most.

Thresholds, per Rule 4, are in `config.py`: `vad_aggressiveness` (2),
`vad_speech_start_ms` (200), `vad_silence_end_ms` (700),
`vad_max_utterance_s` (15), `vad_no_speech_s` (8). None of them is measured
yet. The `vad_reason` field logged per turn is how they get calibrated:
`max_length` recurring means the end-of-turn threshold is too long, and
`no_speech` on a turn the caller clearly spoke means the aggressiveness is too
strict for the line.

## Decision 6 — pace the reply, do not stream it

Reply audio is sent one 320-byte frame per 20 ms. Asterisk's jitter buffer
drops audio that arrives faster than it plays, so a reply written to the
socket in one burst is heard with holes in it.

Each frame's deadline is computed from the start of the send rather than from
the previous frame, so scheduling error does not accumulate — over a
twelve-second reply, per-frame drift of a millisecond is otherwise most of a
frame by the end.

## Decision 7 — the blocking pipeline runs in a thread

STT, the one model call per turn and Piper are all blocking, and a server that
ran them on the event loop would stall every other call for the duration of
one. Each turn's `pipeline.run_turn` goes to the default executor.

The models are process-wide singletons (`stt.load_model`, `embeddings`,
`frustration`), which is what makes one load serve every call — and also what
makes concurrency an open question rather than a settled one. See Risks.

## Decision 8 — `warm_up()` had to be written before any of this worked

`pipeline.warm_up()` existed as a `...` stub. Lazily, Whisper, the sentence
embedder and the frustration ensemble load inside the *first turn*. On the
Gradio bench that is a slow first click; on a call it is **13.5 seconds of
silence while a caller waits**, measured.

It is now implemented, best effort: each component loads in its own `try`, so
a missing frustration model or an unreachable Qdrant delays nothing and stops
nothing, and the returned dict says what actually loaded rather than claiming
success. The phone server calls it before it accepts a connection and logs the
result.

Measured on this machine, cold: **13.5 s** — `stt` faster-whisper, 173 exams,
the embedder, the frustration ensemble and Piper.

## Logging

Per turn, to `logs/phone/<call_id>.jsonl`: the caller text, the reply, action,
intent, routing reason, frustration level, STT confidence, SNR, the
`vad_reason`, and `timing_ms` with `stt_ms`, `step_ms`, `tts_ms`,
`first_frame_ms` and `total_ms`.

**Latency is measured from the end of the caller's speech**, not from the
start of their turn. Timing from the start flatters the system by however long
they talked, and the caller starts waiting when they stop speaking.

Per call: the received audio as `logs/phone/<call_id>.wav` at 8 kHz, plus
WP7's own call summary in `data/processed/calls.jsonl`.

Transcripts go through WP7's scrubbers — `scrub` on the caller's side,
`scrub_reply` on the agent's. A phone transcript is the most identifying
artefact this project produces, so it gets the call log's treatment rather
than a looser one. `logs/` is gitignored, which Rule 3 requires and which was
already true before this package.

## Plan of work

- [x] The transport, on its own, with the audio saved
- [x] Turn-taking, with the detector labelled
- [x] The bridge: greeting, a turn per utterance, paced reply, hangup
- [x] `warm_up()`, so the model load does not land on the first caller
- [x] `webrtcvad-wheels` and `soxr` declared in both dependency files
- [ ] **One call end to end.** Nothing has driven the protocol for real.
- [ ] Three calls from Linphone: a booking, an FAQ question, and a medical
      question that must transfer
- [ ] Per-turn latency p50/p90 from the `timing_ms` fields
- [ ] The 8 kHz transcripts, read against what was actually said — Decision 4
- [ ] Calibrate the five VAD thresholds from `vad_reason`
- [ ] Tests for `app/phone/`, or a stated decision not to have them

## Acceptance criteria

- A call connects, is greeted, and completes a booking that appears in the
  agenda under the caller's name.
- A medical question transfers, with the emergency script's number intact.
- The reply is heard without holes, which is Decision 6 working.
- Latency from end-of-speech to first audio frame is written down, p50 and
  p90, over at least three calls.
- The 8 kHz transcripts are in the report next to what was said, whatever they
  show.
- `logs/phone/*.jsonl` contains no name, number, address or date of birth.

## Open questions

1. **Does Whisper read telephone-band French?** Decision 4. Everything else
   here is plumbing by comparison: if the WER on 8 kHz is bad enough, the exam
   gazetteer and the intent gate are both working from a transcript that is
   worse than anything they were tuned on, and the fix is upstream of this
   package.
2. **How many concurrent calls before the shared models are the bottleneck?**
   One Whisper instance serves every call through a thread pool. Unknown, and
   untested beyond one connection.
3. **Is `faster-whisper` safe to call from several threads at once?** Decision
   7 assumes so. Not verified. If it is not, the fix is a lock around the
   decode, which serialises STT across calls and changes the latency story.
4. **Should the greeting be pre-synthesised?** It is identical on every call
   and currently goes through Piper each time. `tts_cache` already exists for
   exactly this.
5. **Where does the call id come from when a real PBX is in front?** WP7's
   `caller_ref` wants a caller identifier and AudioSocket does not carry one.
   The dialplan knows the caller; passing it down this link is unsolved.

## Risks

**No test coverage.** `app/phone/` is outside the suite, and the suite's 672
tests pass with or without it. That is a deliberate consequence of Decision 1
— the dialogue logic is all tested on the other side of `run_turn` — but it
means the protocol handling, the resampling, the pacing and the VAD
thresholds have no regression net at all. The decision to be made is whether
a fake-Asterisk fixture driving the framing is worth writing, or whether this
layer is to be verified by calling it and nothing else.

**8 kHz is the quiet risk.** Nothing will fail loudly. Transcripts will simply
be a bit worse, the gazetteer will mis-rank a bit more often, and the symptom
will look like the exam matcher regressing rather than like an audio problem.
The only defence is reading the transcripts, which is why they are kept.

**Port 9092 does not bind on the development machine.** `netsh int ipv4 show
excludedportrange protocol=tcp` shows 9023–9122 reserved by WinNAT, which
takes the range when Docker starts. `AUDIOSOCKET_PORT` overrides it and has to
match the dialplan. Worth knowing before an hour is lost to a
`PermissionError` that reads like a code fault.

**A dropped connection mid-reply leaves a short WAV.** The recorder patches
the header on close, so a process killed mid-call leaves a file whose header
understates its length. The samples are there; a player may disagree about how
many.
