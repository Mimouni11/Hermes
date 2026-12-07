"""One turn of the call, start to finish: audio in, audio out.

The order is fixed, and each stage can short-circuit the ones after it:

1. :mod:`hermes.listen.audio_quality`  too noisy? ask the caller to repeat, stop here
2. :mod:`hermes.listen.stt`            transcribe
3. :mod:`hermes.guard.escalation`     emergency words? read the script, transfer, stop
4. :mod:`hermes.understand.intent_gate`    route, or refuse as out of scope
5. :mod:`hermes.understand.frustration`    score frustration and apply the transfer policy
6. :mod:`hermes.understand.faq_rag` / :mod:`hermes.understand.exam_bot`  gather grounding for the intent
7. :mod:`hermes.agent`          one LLM call, JSON decision
8. :mod:`hermes.guard.escalation`     re-check the rules against the decision
9. :mod:`hermes.book.agenda`         carry out a booking, reschedule or cancellation
10. :mod:`hermes.speak.tts`           speak the reply
11. :mod:`hermes.infra.logging_utils` log the turn, anonymised

:func:`run_turn` is what the Gradio demo and the tests call; :func:`run_call`
loops it over several clips for the end-to-end evaluation.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from qdrant_client.http.exceptions import ApiException, ResponseHandlingException, UnexpectedResponse

from hermes import agent
from hermes.agent import AgentDecision
from hermes.book import agenda, booking
from hermes.book.dates import DatePreferenceError, parse_preference
from hermes.book.proposals import ProposalError, ValidatedProposal, validate_proposal
from hermes.config import get_settings
from hermes.guard import escalation
from hermes.guard.escalation import Escalation
from hermes.infra import logging_utils
from hermes.listen import audio_quality, lexicon, stt
from hermes.listen.audio_quality import AudioReport
from hermes.listen.stt import Transcript
from hermes.speak import tts
from hermes.speak.tts import Speech
from hermes.state import Action, DialogueState, OutstandingQuestion, Turn
from hermes.understand import exam_bot, faq_rag, intent_gate
from hermes.understand.frustration import FrustrationScore
from hermes.understand.intent_gate import IntentDecision

_CALL_EXIT = re.compile(r"\b(?:au revoir|je rappellerai|tromp[ée] de num[ée]ro)\b[.!]?$", re.IGNORECASE)
_EXAM_CORRECTION = re.compile(r"\b(?:en fait c est|je me suis trompe d examen)\b")

#: The question to put back to the caller for each pending booking step. Used
#: both when the turn could not be read at all and when it was a digression
#: the agent answered — after an answer the booking has to be picked back up,
#: or the caller is left holding a reply with no next step.
PENDING_QUESTIONS: dict[OutstandingQuestion, str] = {
    OutstandingQuestion.CONFIRMATION: "Vous confirmez ce qui vient d'être lu, oui ou non ?",
    OutstandingQuestion.SLOT_CHOICE: "Quel numéro de créneau choisissez-vous ?",
    OutstandingQuestion.LATERALITY: exam_bot.SIDE_QUESTION,
    OutstandingQuestion.DATE_PREFERENCE: "Quel jour et quel moment vous conviendraient ?",
    OutstandingQuestion.REFERENCE: "Quelle est la référence de votre rendez-vous ?",
    OutstandingQuestion.PATIENT_NAME: "C'est à quel nom ?",
}

@dataclass
class TurnResult:
    """Everything one turn produced, for the UI, the logs and the tests."""

    call_id: str
    turn_index: int
    audio_report: AudioReport | None
    transcript: Transcript | None
    intent: IntentDecision | None
    frustration: FrustrationScore | None
    decision: AgentDecision | None
    escalation: Escalation | None
    reply_text: str
    reply_audio: Speech | None
    appointment_id: str | None
    end_call: bool
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    action: Action | None = None
    exam_id: str | None = None
    trace: dict[str, Any] | None = None


def score_frustration(
    text: str, lang: str = "fr", *, contextual_reply: bool = False,
) -> FrustrationScore:
    """Score the caller's frustration without mutating dialogue state."""
    from hermes.understand import frustration

    return frustration.detect(text, lang=lang, contextual_reply=contextual_reply)


def start_call(caller_id: str | None = None) -> DialogueState:
    """Open a call with a new ID and a greeting in its dialogue history.

    `caller_id` was accepted and discarded until WP7 step 4. It is kept in
    memory for the length of the call and never written: `log_call` records
    `caller_ref()` of it, a salted hash.
    """
    return DialogueState(
        call_id=logging_utils.new_call_id(),
        turns=[Turn("agent", greeting())],
        caller_id=caller_id,
        started_at=datetime.now().isoformat(timespec="seconds"),
    )


def greeting() -> str:
    """Return the line the agent opens the call with."""
    return "Bonjour, vous êtes bien au centre d'imagerie. Comment puis-je vous aider ?"


@contextmanager
def _timed(result: TurnResult, stage: str) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        result.timings_ms[stage] = (perf_counter() - started) * 1000


def _booking_snapshot(state: DialogueState) -> dict[str, Any]:
    return {
        "outstanding_question": state.outstanding_question,
        "pending_action": state.pending_action,
        "known_slots": {key: state.slots[key] for key in ("exam_id", "day", "period", "reference")
                        if key in state.slots},
        "offers": [asdict(offer) for offer in state.live_offers],
        "confirmation": asdict(state.confirmation) if state.confirmation else None,
        "retry_counts": {"audio": state.audio_retries, "other": state.failed_matches,
                         "soft_frustration": state.consecutive_soft_hits},
    }


def corrected_side(state: DialogueState, text: str) -> str | None:
    """The sibling exam when the caller changes their mind about the side.

    Measured failure. The caller said "droit", three right-knee slots were
    offered, then: "attendez non, c'est marqué gauche sur l'ordonnance,
    pardon". Nothing re-identified the exam — the turn routed through
    `llm_context` rather than `laterality_reply`, so `exam_text` stayed None —
    and the model returned the established `EX034` unchanged while its own
    reply said "genou gauche". The call went on to read back "IRM du genou
    droit" for confirmation.

    Resolved with WP4's own structure rather than by re-running
    identification: a lateral pair shares one base, so an established exam
    plus a new side is a lookup, not a search. Re-identifying from
    "c'est marqué gauche sur l'ordonnance" could drift to another exam
    entirely, because the sentence names no body part.

    Returns None unless the caller named a side, an exam is established, that
    exam has a sibling, and the side actually differs — so an incidental
    "à droite de l'entrée" cannot move a booking.
    """
    exam_id = state.slots.get("exam_id")
    if not exam_id:
        return None
    side = exam_bot.laterality_in(text)
    if side is None:
        return None

    index = exam_bot.get_index()
    exam = index.exams.get(exam_id)
    if exam is None or exam.laterality == side:
        return None
    base = index.base_for(exam_id)
    if base is None or not base.needs_side:
        return None

    swapped, _reason = exam_bot.resolve(base, side, exam.contrast, index)
    return swapped if swapped and swapped != exam_id else None


def _record(result: TurnResult, stage: str, **data: Any) -> None:
    if result.trace is not None:
        result.trace[stage] = data


def _turn_result(state: DialogueState, *, trace_enabled: bool = False) -> TurnResult:
    return TurnResult(
        call_id=state.call_id, turn_index=1 + sum(turn.role == "caller" for turn in state.turns),
        audio_report=None, transcript=None, intent=None, frustration=None, decision=None,
        escalation=None, reply_text="", reply_audio=None, appointment_id=None,
        end_call=state.escalated or state.closed, exam_id=state.slots.get("exam_id"),
        trace={"booking_before": _booking_snapshot(state)} if trace_enabled else None,
    )


def _finish_turn(
    result: TurnResult, state: DialogueState, text: str, reply: str, speak: bool,
) -> TurnResult:
    result.reply_text = reply
    label = result.intent.intent.value if result.intent else None
    state.turns.append(Turn("caller", text, intent=label))
    if reply:
        state.turns.append(Turn("agent", reply, action=result.action.value if result.action else None))
        if speak:
            try:
                with _timed(result, "tts"):
                    result.reply_audio = tts.synthesise(reply)
            except (OSError, RuntimeError) as exc:
                result.error = type(exc).__name__
    if result.trace is not None:
        _record(result, "result", action=result.action, reply=reply, reference=result.appointment_id,
                end_call=result.end_call, error=result.error,
                escalation=asdict(result.escalation) if result.escalation else None,
                tts_backend=result.reply_audio.backend if result.reply_audio else None)
        result.trace["booking_after"] = _booking_snapshot(state)
    _log_turn(result, state, text, reply)
    flush_call_log(state)
    return result


def _log_turn(result: TurnResult, state: DialogueState, text: str, reply: str) -> None:
    """Write the anonymised record for this turn.

    Here rather than at the return sites, for the same reason the safety gate
    is in `finish`: every turn funnels through `_finish_turn`, so "every turn
    is logged" is one call and cannot be forgotten by a new branch.

    Scrubbed on the way in as well as inside `log_turn`. The duplication is
    deliberate — this is the one rule in the project that must not be able to
    fail quietly, and the scrubbers are idempotent.
    """
    if not get_settings().log_calls:
        return
    logging_utils.log_turn(logging_utils.TurnRecord(
        call_id=state.call_id,
        turn_index=result.turn_index,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        transcript=logging_utils.scrub(text, known_names=_known_names(state)),
        reply=logging_utils.scrub_reply(reply, known_names=_known_names(state)),
        intent=result.intent.intent.value if result.intent else None,
        intent_score=result.intent.probability if result.intent else None,
        frustration_score=result.frustration.prob if result.frustration else None,
        action=result.action.value if result.action else None,
        escalated=result.escalation is not None,
        escalation_reason=(
            result.escalation.reason.value
            if result.escalation and result.escalation.reason else None
        ),
        snr_db=result.audio_report.snr_db if result.audio_report else None,
        stage_timings_ms=dict(result.timings_ms),
        backend=result.reply_audio.backend if result.reply_audio else None,
    ))


def _known_names(state: DialogueState) -> tuple[str, ...]:
    """The names this call holds, so they can be removed by exact match."""
    return (state.patient_name,) if state.patient_name else ()


def _retry_audio(result: TurnResult, state: DialogueState, reply: str, speak: bool) -> TurnResult:
    state.record_frustration(None)
    result.action = Action.ASK
    if state.record_retry(audio=True):
        result.escalation = escalation.escalate_for(escalation.Reason.AUDIO_QUALITY)
        reply = result.escalation.script
        result.action = Action.ESCALATE
        result.end_call = True
        try:
            end_call(state, outcome="transferred")
        except (sqlite3.Error, OSError, agenda.AgendaError) as exc:
            result.error = type(exc).__name__
        state.escalated = True
    return _finish_turn(result, state, "[audio incompris]", reply, speak)


def run_turn(
    audio_path: str | Path,
    state: DialogueState,
    speak: bool = True,
    *,
    use_llm: bool = True,
    trace_enabled: bool = False,
) -> TurnResult:
    """Check and transcribe audio, then use the same turn pipeline as typed text."""
    result = _turn_result(state, trace_enabled=trace_enabled)
    if result.end_call:
        return result
    retry = "Je n'ai pas bien entendu. Pouvez-vous répéter, s'il vous plaît ?"
    try:
        with _timed(result, "audio_quality"):
            samples, rate = audio_quality.load_audio(audio_path)
            result.audio_report = audio_quality.check_samples(samples, rate)
        if result.trace is not None:
            _record(result, "audio_quality", **asdict(result.audio_report))
        if not result.audio_report.is_acceptable:
            return _retry_audio(result, state, audio_quality.retry_prompt(result.audio_report), speak)
        with _timed(result, "stt"):
            result.transcript = stt.transcribe_samples(samples, rate)
        _record(result, "stt", text=result.transcript.text, confidence=result.transcript.confidence,
                backend=result.transcript.backend, minimum_confidence=get_settings().min_confidence)
    except (OSError, RuntimeError, ValueError) as exc:
        result.error = type(exc).__name__
        return _retry_audio(result, state, retry, speak)
    transcript = result.transcript
    if (stt.is_empty(transcript) or not math.isfinite(transcript.confidence)
            or transcript.confidence < get_settings().min_confidence):
        return _retry_audio(result, state, retry, speak)
    routed = run_text_turn(transcript.text, state, speak=speak, use_llm=use_llm,
                           trace_enabled=trace_enabled)
    routed.audio_report = result.audio_report
    routed.transcript = transcript
    routed.timings_ms = {**result.timings_ms, **routed.timings_ms}
    if result.trace is not None and routed.trace is not None:
        routed.trace = {**result.trace, **routed.trace}
    return routed


def run_text_turn(
    text: str,
    state: DialogueState,
    speak: bool = False,
    *,
    today: date | None = None,
    use_llm: bool = True,
    trace_enabled: bool = False,
) -> TurnResult:
    """Route a typed turn and apply guarded appointment operations."""
    result = _turn_result(state, trace_enabled=trace_enabled)
    if result.end_call:
        return result

    def finish(reply: str = "") -> TurnResult:
        # The post-LLM safety gate, on every turn that reached the model.
        #
        # Placed here rather than at the twelve escalation sites because every
        # return path goes through `finish`, so "after the model, before the
        # reply is spoken" is exactly this line and nowhere else. The guard on
        # `result.escalation` is what stops `transfer()` — which calls
        # `finish` itself — from recursing.
        #
        # This does not replace the pre-write check in the booking branch.
        # That one runs before `apply_action` and its job is to stop an
        # appointment being written; this one runs before a reply is spoken.
        # Different jobs, and the booking case needs both.
        if result.escalation is None and result.decision is not None:
            with _timed(result, "post_llm_safety"):
                verdict = escalation.check(
                    routed_text, state, result.decision, result.intent, result.frustration,
                )
            _record(result, "post_llm_safety",
                    rule=verdict.reason.value if verdict.reason else None,
                    mentions=list(result.decision.safety_mentions))
            if verdict.escalate and verdict.reason is not None:
                return transfer(verdict.reason)
        result.exam_id = result.exam_id or state.slots.get("exam_id")
        if result.intent and result.trace is not None:
            _record(result, "final_routing", **asdict(result.intent))
        if reply and result.frustration and result.frustration.level == "soft" and not result.end_call:
            reply = "Je suis désolé pour l'attente. " + reply
        return _finish_turn(result, state, text, reply, speak)

    def transfer(reason: escalation.Reason, reply: str | None = None) -> TurnResult:
        """Hand the call to a person.

        The words, the priority and the queue all come from the reason, so no
        caller of this builds a handover sentence. `reply` is for the one case
        that legitimately overrides: the exam bot's own question, which is
        more specific than any script keyed by reason could be.
        """
        decided = escalation.escalate_for(reason)
        if reply:
            decided = replace(decided, script=reply)
        try:
            end_call(state, outcome="transferred")
        except (agenda.AgendaError, sqlite3.Error, OSError) as exc:
            result.error = type(exc).__name__
        state.escalated = True
        result.end_call = True
        result.action = Action.ESCALATE
        result.escalation = decided
        return finish(decided.script)

    def finish_booking(reply: booking.BookingReply) -> TurnResult:
        result.action = reply.action
        result.appointment_id = reply.reference
        result.end_call = state.closed
        result.exam_id = state.slots.get("exam_id") or result.exam_id
        state.reset_retries()
        return finish(reply.text)

    def clarify_uncertainty() -> TurnResult:
        if state.record_retry():
            return transfer(escalation.Reason.REPEATED_FAILURE)
        result.action = Action.ASK
        return finish(PENDING_QUESTIONS.get(
            state.outstanding_question, "Pouvez-vous préciser ce que vous souhaitez faire ?",
        ))

    def refresh_booking() -> TurnResult:
        exam_id = state.slots.get("exam_id")
        if not exam_id:
            return transfer(escalation.Reason.SYSTEM_ERROR)
        try:
            with _timed(result, "agenda_refresh"):
                refreshed = booking.refresh_offers(state, exam_id)
            _record(result, "agenda_refresh", exam_id=exam_id, action=refreshed.action)
            return finish_booking(refreshed)
        except (agenda.AgendaError, sqlite3.Error, OSError) as exc:
            result.error = type(exc).__name__
            return transfer(escalation.Reason.SYSTEM_ERROR)

    def apply_caller_boundary() -> TurnResult | None:
        if caller_exit:
            end_call(state, outcome="caller_left")
            result.action, result.end_call = Action.END, True
            return finish("D'accord. Au revoir.")

        pending = state.confirmation
        if pending and state.resolve_confirmation(routed_text) is False:
            with _timed(result, "agenda"):
                booking.release_confirmation(state)
            if pending.action is Action.CANCEL:
                end_call(state, outcome="kept")
                return finish_booking(booking.BookingReply(
                    "D'accord, votre rendez-vous est maintenu.", Action.END,
                ))
            if pending.action is Action.RESCHEDULE:
                state.pending_action = Action.RESCHEDULE
            state.outstanding_question = OutstandingQuestion.DATE_PREFERENCE
            return finish_booking(booking.BookingReply(
                "D'accord. Quel autre jour ou moment vous conviendrait ?", Action.ASK,
            ))
        return None

    routed_text = text
    try:
        with _timed(result, "safety"):
            rule = escalation.check_transcript(text)
        _record(result, "safety", source="original", rule=rule)
        if rule is None:
            with _timed(result, "repair"):
                repaired = lexicon.repair(text)
            with _timed(result, "repaired_safety"):
                rule = escalation.check_transcript(repaired.repaired, safety_flags=repaired.safety_flags)
            _record(result, "safety", source="repaired", rule=rule)
            if result.trace is not None:
                _record(result, "repair", **asdict(repaired))
            routed_text = repaired.repaired
        if rule:
            state.record_frustration(None)
            if rule == "urgency":
                return transfer(escalation.Reason.MEDICAL_URGENCY)
            return transfer(escalation.Reason.MEDICAL_ADVICE)

        caller_exit = bool(_CALL_EXIT.search(routed_text.strip()))
        usable = routed_text.casefold().strip(" .?!") not in ("", "hmm", "euh", "allô", "allo")
        active_context = use_llm and state.outstanding_question is not None and usable
        context_hint = None
        with _timed(result, "intent"):
            if active_context:
                context_hint = intent_gate.booking_reply(routed_text, state)
                intent = intent_gate.IntentDecision(
                    intent_gate.Intent.UNKNOWN, intent_gate.Action.CLARIFY, 0, 0, 0,
                    None, True, "active_booking", {}, {}, (),
                )
            else:
                boundary = apply_caller_boundary()
                if boundary is not None:
                    return boundary
                intent = intent_gate.classify(routed_text, lang="fr", state=state)
            result.intent = intent
        if result.trace is not None:
            _record(result, "intent_gate", classifier_bypassed=active_context,
                    verdict=asdict(intent),
                    contextual_fallback=asdict(context_hint) if context_hint else None)
        folded = exam_bot.fold(routed_text)
        mentions_exam = bool(exam_bot.modalities_in(folded))
        pending_choice = state.outstanding_question in (
            OutstandingQuestion.SLOT_CHOICE, OutstandingQuestion.CONFIRMATION,
        )
        if (pending_choice and intent.intent is intent_gate.Intent.NEW_APPOINTMENT
                and intent.action is intent_gate.Action.ROUTE and intent.reason == "routed"
                and not mentions_exam and not _EXAM_CORRECTION.search(folded)):
            intent = result.intent = replace(
                intent, action=intent_gate.Action.CLARIFY, reason="pending_booking_reply",
            )
        if intent.action is intent_gate.Action.TRANSFER:
            state.record_frustration(None)
            reason = (escalation.Reason.MEDICAL_ADVICE if intent.intent is intent_gate.Intent.MEDICAL_QUESTION
                      else escalation.Reason.CALLER_REQUEST)
            return transfer(reason)
        with _timed(result, "frustration"):
            # A recognised answer to the agent's own question is not scored.
            #
            # "euh... le droit je crois" and "bon, alors le deuxième créneau"
            # carry hesitation and resignation that the model reads as mild
            # annoyance, and three of those in a call transferred callers who
            # were cooperating. The gate is deliberately `context_hint`, not
            # "a question is outstanding": a non-None hint means
            # `booking_reply` recognised this turn as the answer. An
            # unprompted complaint never produces a hint, so it is still
            # scored normally.
            result.frustration = score_frustration(
                routed_text, contextual_reply=context_hint is not None,
            )
        if result.trace is not None:
            _record(result, "frustration", **asdict(result.frustration))
        if state.record_frustration(result.frustration.level):
            return transfer(escalation.Reason.FRUSTRATION)
        if intent.action is intent_gate.Action.DECLINE:
            state.reset_retries()
            result.action = Action.REFUSE
            return finish(intent_gate.reply_for(intent))
        # The name is read here, before the provider is called.
        #
        # A name needs no interpreting, so this turn costs no LLM call and
        # the name itself is never sent as a field: it lives on
        # `state.patient_name`, not in `slots`, so it stays out of
        # `known_slots` on every later turn.
        #
        # It is not secret from the provider, and claiming otherwise would
        # be false. The caller speaks it, so it is in that turn's `caller`
        # string, and the read-back repeats it, so it stays in `history` for
        # the rest of the call. What this buys is that it is sent as part of
        # what was *said*, once, rather than carried as a structured field
        # on every turn — and that it never reaches the transcript on disk,
        # which the scrubber handles.
        #
        # The safety rules above have already run on this text, and
        # frustration has already been scored and acted on, so an emergency
        # or a fed-up caller never reaches here.
        if state.outstanding_question is OutstandingQuestion.PATIENT_NAME and not caller_exit:
            given = state.resolve_patient_name(routed_text)
            if given is not None:
                try:
                    with _timed(result, "agenda"):
                        read = booking.read_back(state, given)
                except (agenda.AgendaError, sqlite3.Error, OSError) as exc:
                    result.error = type(exc).__name__
                    return transfer(escalation.Reason.SYSTEM_ERROR)
                _record(result, "patient_name", recorded=True)
                return finish_booking(read)
            if state.record_retry():
                return transfer(escalation.Reason.REPEATED_FAILURE)
            result.action = Action.ASK
            return finish(PENDING_QUESTIONS[OutstandingQuestion.PATIENT_NAME])
        review_intent = (
            use_llm and intent.action in (intent_gate.Action.CLARIFY, intent_gate.Action.REPHRASE)
            and intent.reason not in ("empty", "slot_choice_out_of_range")
            and (intent.reason != "too_short" or (
                state.outstanding_question is not None
                and routed_text.casefold().strip(" .?!") not in ("", "hmm", "euh", "allô", "allo")
            ))
        )
        if intent.action is not intent_gate.Action.ROUTE and not review_intent:
            if intent.reason == "pending_booking_reply":
                return clarify_uncertainty()
            if intent.action is intent_gate.Action.REPHRASE and state.record_retry():
                return transfer(escalation.Reason.REPEATED_FAILURE)
            result.action = Action.ASK
            return finish(intent_gate.reply_for(intent))

        faq_hits = None
        exam_result = None
        explicit_exam = mentions_exam or bool(_EXAM_CORRECTION.search(folded))
        needs_faq = (
            context_hint is None and not caller_exit and not explicit_exam if active_context
            else intent.intent is intent_gate.Intent.INFO or (review_intent and (
                intent.runner_up is intent_gate.Intent.INFO
                or intent.intent in (intent_gate.Intent.UNKNOWN, intent_gate.Intent.OUT_OF_SCOPE)
            ))
        )
        if needs_faq:
            lookup_error = None
            with _timed(result, "faq"):
                try:
                    faq_hits = faq_rag.search(routed_text)
                except (ApiException, OSError, RuntimeError) as exc:
                    lookup_error = type(exc).__name__
                    if not active_context:
                        raise
            if result.trace is not None:
                _record(result, "faq", query=routed_text, hits=[asdict(hit) for hit in (faq_hits or [])],
                        threshold=get_settings().faq_accept_threshold, error=lookup_error)
            if faq_hits and faq_hits[0].score < get_settings().faq_accept_threshold:
                faq_hits = []
        exam_text = None
        if intent.reason == "laterality_reply" or (context_hint and context_hint.reason == "laterality_reply"):
            if state.exam_request:
                exam_text = f"{state.exam_request}. {routed_text}"
        elif (intent.intent is intent_gate.Intent.NEW_APPOINTMENT and intent.reason == "routed"
              or review_intent and explicit_exam and not caller_exit):
            exam_text = routed_text
        if exam_text is None:
            # A side correction on a turn that reached neither branch above.
            # The stale offers and any held slot belong to the old exam, so
            # they go with it — otherwise "le deuxième" would pick a
            # right-knee slot after the caller had switched to the left.
            swapped = corrected_side(state, routed_text)
            if swapped:
                previous = state.slots.get("exam_id")
                booking.release_confirmation(state)
                state.live_offers = ()
                state.slots["exam_id"] = swapped
                result.exam_id = swapped
                if result.trace is not None:
                    _record(result, "exam_correction", was=previous,
                            now=swapped, side=exam_bot.laterality_in(routed_text))
        if exam_text is not None:
            with _timed(result, "exam"):
                exam_result = exam_bot.identify(exam_text, repair=False, use_llm=False)
            if result.trace is not None:
                _record(result, "exam", query=exam_text, match=asdict(exam_result), use_llm=False)
            if exam_result.exam_id:
                result.exam_id = exam_result.exam_id
            if exam_result.needs_human:
                result.exam_id = exam_result.exam_id
                return transfer(escalation.Reason.MEDICAL_ADVICE, exam_result.question or None)
    except ResponseHandlingException:
        result.error = "qdrant_unavailable"
        return transfer(escalation.Reason.SYSTEM_ERROR)
    except UnexpectedResponse as exc:
        result.error = "qdrant_collection_missing" if exc.status_code == 404 else "qdrant_error"
        return transfer(escalation.Reason.SYSTEM_ERROR)
    except (ApiException, OSError, RuntimeError, sqlite3.Error) as exc:
        result.error = type(exc).__name__
        return transfer(escalation.Reason.SYSTEM_ERROR)

    model_trace: dict[str, Any] | None = None
    if result.trace is not None:
        model_trace = result.trace["model"] = {}
    with _timed(result, "agent"):
        result.decision = agent.decide(
            routed_text, state, intent=intent, faq_hits=faq_hits, exam_result=exam_result,
            frustration=result.frustration, today=today or agenda.current_time().date(), use_llm=use_llm,
            trace=model_trace,
        )
    decision = result.decision
    _record(result, "proposal", action=decision.action, slots=decision.slots, reply=decision.reply,
            proposed_intent=decision.raw.get("proposed_intent"), answerable=decision.answerable,
            used_faq_ids=decision.used_faq_ids, fallback=decision.fallback_reason)
    if active_context:
        try:
            boundary = apply_caller_boundary()
        except (agenda.AgendaError, OSError, sqlite3.Error) as exc:
            result.error = type(exc).__name__
            return transfer(escalation.Reason.SYSTEM_ERROR)
        if boundary is not None:
            return boundary
        if context_hint and context_hint.action is intent_gate.Action.CLARIFY:
            result.intent = context_hint
            result.action = Action.ASK
            return finish(intent_gate.reply_for(context_hint))
        if context_hint and (decision.fallback_reason or decision.action is Action.ASK):
            intent = result.intent = context_hint
            review_intent = False
    if review_intent:
        proposed_intent = intent_gate.Intent.from_label(decision.raw.get("proposed_intent", ""))
        if proposed_intent in intent_gate.ALWAYS_TRANSFER:
            reason = (escalation.Reason.MEDICAL_ADVICE
                      if proposed_intent is intent_gate.Intent.MEDICAL_QUESTION
                      else escalation.Reason.CALLER_REQUEST)
            return transfer(reason)
        if decision.fallback_reason or decision.action is Action.ESCALATE:
            return clarify_uncertainty()
        # `ask` is an answer from the model, not a failure to answer.
        #
        # Measured failure. Turn 1: "bonjour, j'appelle pour prendre un
        # rendez-vous s'il vous plaît" — the classifier split
        # human_request 0.362 / new_appointment 0.326 and clarified. The model
        # read it correctly, proposed `new_appointment`, and proposed `ask`
        # because it still needed the exam. Both were discarded, so the turn
        # went into the history as `human_request`, `booking_under_way` stayed
        # false, and on turn 2 the 0.25 medical floor transferred a caller for
        # saying "mon médecin m'a fait une ordonnance pour le genou". Sending
        # the same two sentences in one turn worked, which is what gave the
        # bug away: nothing was wrong with the words, only with the turn
        # boundary.
        #
        # Both booking intents are let through; the rest lead to code that
        # expects a decided action, and `ask` is not one.
        #
        # `existing_appointment` was added after a measured reschedule.
        # The caller withdrew a held slot with "oui enfin non, attendez",
        # which correctly released the hold — and `hold` had already cleared
        # `live_offers`, so when they said "finalement le premier" there was
        # nothing for the ordinal to refer to. The model still had the three
        # jeudi offers in its history and asked the right question,
        # "souhaitez-vous le premier créneau de jeudi ?", which this gate
        # discarded for the generic "Quel jour et quel moment ?" and charged
        # a retry for. Letting it through reaches `waiting_to_search`, which
        # re-runs the search the caller is already talking about.
        if (decision.action is Action.ASK and proposed_intent not in (
                intent_gate.Intent.NEW_APPOINTMENT,
                intent_gate.Intent.EXISTING_APPOINTMENT)):
            return clarify_uncertainty()
        if (proposed_intent is intent_gate.Intent.UNKNOWN
                and decision.action in (Action.HOLD, Action.BOOK, Action.OFFER_SLOTS,
                                        Action.RESCHEDULE, Action.CANCEL)
                and state.outstanding_question is not None):
            proposed_intent = (
                intent_gate.Intent.EXISTING_APPOINTMENT
                if state.pending_action in (Action.RESCHEDULE, Action.CANCEL)
                else intent_gate.Intent.NEW_APPOINTMENT
            )
        if proposed_intent not in intent_gate.HANDLED:
            return clarify_uncertainty()
        if proposed_intent is intent_gate.Intent.INFO and not decision.answerable:
            return clarify_uncertainty()
        intent = result.intent = replace(
            intent, intent=proposed_intent, action=intent_gate.Action.ROUTE,
            reason="llm_context", in_scope=True,
        )
    # A grounded answer is grounded whatever the intent ended up as.
    #
    # Measured failure. Mid-booking, slots already offered: "est-ce que je
    # dois être à jeun pour ça ?". The FAQ returned `jeun` at 0.883, the model
    # answered from it and kept the booking by proposing `new_appointment` —
    # which is correct, a digression does not end the appointment. But the
    # answer was only readable under `intent is INFO`, so the turn fell past
    # it, burned a retry and replied "Quel numéro de créneau choisissez-vous ?"
    # The caller's question was answered by the system and then thrown away.
    #
    # The grounding check is unchanged and still does the work: the reply is
    # built from the centre's own FAQ text, and `used_faq_ids` must be a
    # subset of what the search actually returned this turn. The model
    # chooses which entry applies; it never supplies the words.
    grounded_answer: str | None = None
    if (not decision.fallback_reason and decision.action is Action.ANSWER
            and decision.answerable and decision.used_faq_ids):
        grounded = {hit.faq_id: hit.entry.answer for hit in (faq_hits or [])}
        if set(decision.used_faq_ids) <= grounded.keys():
            answers = dict.fromkeys(grounded[key] for key in decision.used_faq_ids)
            grounded_answer = " ".join(answers)
    if grounded_answer is not None:
        state.reset_retries()
        result.action = Action.ANSWER
        # Hand the booking back. Without this the caller gets the answer and
        # silence, having been asked nothing, with offers still live.
        pending = PENDING_QUESTIONS.get(state.outstanding_question)
        return finish(f"{grounded_answer} {pending}" if pending else grounded_answer)

    if intent.intent is intent_gate.Intent.INFO and not decision.fallback_reason:
        # The model gets a say before the call is given up on.
        #
        # Measured. "Échographie abdominale", a bare exam name and nothing
        # else, classified INFO at 0.632: its nearest labelled neighbour is
        # the FAQ question "Je dois être à jeun pour l'échographie
        # abdominale ?", so naming an exam looks like asking about one. No
        # FAQ entry answered it, and this branch transferred the caller.
        #
        # The model had read it correctly — `new_appointment`, with the reply
        # "Souhaitez-vous prendre un rendez-vous pour cette échographie
        # abdominale ?" — and was never consulted, because a confident
        # classifier verdict skips `review_intent` entirely. Transferring
        # someone who is trying to book is the worst outcome on that turn,
        # and it ends the call.
        #
        # Only the two booking intents are honoured, and only to continue the
        # call. `medical_question` and `human_request` still transfer through
        # `ALWAYS_TRANSFER` above, which runs before any of this.
        rescued = intent_gate.Intent.from_label(decision.raw.get("proposed_intent", ""))
        if rescued in (intent_gate.Intent.NEW_APPOINTMENT,
                       intent_gate.Intent.EXISTING_APPOINTMENT):
            intent = result.intent = replace(
                intent, intent=rescued, action=intent_gate.Action.ROUTE,
                reason="llm_rescue", in_scope=True,
            )
        elif review_intent:
            return clarify_uncertainty()
        else:
            return transfer(escalation.Reason.OUT_OF_SCOPE)
    existing = intent.intent is intent_gate.Intent.EXISTING_APPOINTMENT
    if existing:
        try:
            with _timed(result, "appointment_lookup"):
                setup = booking.prepare_existing(state, text, decision.action)
            # Not `result=`: that is `_record`'s own first parameter, and the
            # collision raised TypeError on every reschedule and cancel that
            # reached a lookup — trace enabled or not, since the arguments are
            # bound before the `trace is None` check inside.
            _record(result, "appointment_lookup", reference=state.slots.get("reference"),
                    matched=state.existing_appointment is not None,
                    lookup=setup.action if setup else None)
        except (agenda.AgendaError, sqlite3.Error, OSError) as exc:
            result.error = type(exc).__name__
            return transfer(escalation.Reason.SYSTEM_ERROR)
        if setup is not None:
            return finish_booking(setup)

    if existing or intent.intent is intent_gate.Intent.NEW_APPOINTMENT:
        proposed = _booking_proposal(
            decision, routed_text, state, intent, exam_result, today=today or agenda.current_time().date(),
        )
        if existing:
            allowed = ((Action.CANCEL,) if state.pending_action is Action.CANCEL
                       else (Action.OFFER_SLOTS, Action.HOLD, Action.RESCHEDULE))
        else:
            allowed = (Action.OFFER_SLOTS, Action.HOLD, Action.BOOK)
        if proposed.action in allowed:
            with _timed(result, "proposal_safety"):
                rule = escalation.check_transcript(text, repaired=routed_text)
            _record(result, "proposal_safety", rule=rule)
            if rule:
                return transfer(escalation.Reason.MEDICAL_URGENCY if rule == "urgency"
                                else escalation.Reason.MEDICAL_ADVICE)
            try:
                with _timed(result, "agenda"):
                    now = agenda.current_time()
                    if today is not None:
                        now = datetime.combine(today, now.time())
                    last_day = agenda.last_bookable_day() or now.date()
                    checked = validate_proposal(proposed, routed_text, state, exam_bot.get_index(),
                                                now=now, last_day=last_day, exam_match=exam_result)
                    if checked is not None:
                        if result.trace is not None:
                            _record(result, "agenda", validated=asdict(checked))
                        outcome = apply_action(checked, state, existing=existing)
                        if result.trace is not None:
                            result.trace["agenda"]["applied"] = asdict(outcome)
                        return finish_booking(outcome)
            except ProposalError as exc:
                _record(result, "agenda_rejection", reason=exc.reason)
                if exc.reason == "exam_requires_transfer":
                    return transfer(escalation.Reason.MEDICAL_ADVICE)
                if exc.reason in ("expired_hold", "stale_offer"):
                    return refresh_booking()
                if exc.reason == "invalid_slot_choice":
                    result.action = Action.ASK
                    return finish("Quel créneau parmi ceux proposés souhaitez-vous ?")
            except DatePreferenceError:
                _record(result, "agenda_rejection", reason="date_preference")
                result.action = Action.ASK
                return finish("Quel jour et quel moment vous conviendraient ?")
            except (agenda.SlotUnavailable, agenda.SlotNotFound):
                _record(result, "agenda_rejection", reason="slot_unavailable")
                return refresh_booking()
            except (agenda.AppointmentChanged, agenda.UnknownRefCode):
                operation = state.pending_action
                try:
                    booking.reset_existing(state)
                except (agenda.AgendaError, sqlite3.Error, OSError) as exc:
                    result.error = type(exc).__name__
                    return transfer(escalation.Reason.SYSTEM_ERROR)
                state.pending_action = operation
                state.outstanding_question = OutstandingQuestion.REFERENCE
                result.action = Action.ASK
                return finish("Ce rendez-vous a changé. Pouvez-vous redonner sa référence ?")
            except (agenda.AgendaError, sqlite3.Error, OSError, RuntimeError) as exc:
                result.error = type(exc).__name__
                return transfer(escalation.Reason.SYSTEM_ERROR)
            if not (exam_result and exam_result.question):
                if review_intent:
                    return clarify_uncertainty()
                result.action = Action.ASK
                return finish("Pouvez-vous préciser le rendez-vous que vous souhaitez ?")
        if exam_result and exam_result.question:
            if exam_result.reason is exam_bot.Reason.MISSING_SIDE:
                state.exam_request = exam_text
                state.outstanding_question = OutstandingQuestion.LATERALITY
            result.action = Action.ASK
            return finish(exam_result.question)
        if existing and state.confirmation:
            result.action = Action.ASK
            return finish("Pouvez-vous confirmer si vous souhaitez effectuer ce changement ?")

    if decision.fallback_reason:
        if decision.action is Action.ANSWER:
            state.reset_retries()
        elif state.record_retry():
            return transfer(escalation.Reason.REPEATED_FAILURE)
        result.action = decision.action
        return finish(decision.reply)

    if intent.intent is intent_gate.Intent.NEW_APPOINTMENT and decision.action is Action.ASK:
        result.action = Action.ASK
        # A question already on the table outranks any new one.
        #
        # Measured regression, mine. Three offers live at `slot_choice`, the
        # caller said "c'est bon, allez-y", and the model asked exactly the
        # right thing — "Lequel de ces créneaux préférez-vous ?" — while the
        # branch below overwrote `slot_choice` with `date_preference` and
        # asked for a day the caller had already given. Moving a call
        # backwards is worse than repeating a question, because the offers
        # stay live while the state says they are not being chosen from.
        pending = PENDING_QUESTIONS.get(state.outstanding_question)
        # Never ask it if it cannot be answered. "Quel numéro de créneau
        # choisissez-vous ?" against an empty offer list is not a question.
        if state.outstanding_question is OutstandingQuestion.SLOT_CHOICE and not state.live_offers:
            pending = None
        if pending is not None:
            return finish(pending)
        if exam_result and exam_result.status is exam_bot.Status.MATCHED and not state.confirmation:
            state.slots["exam_id"] = exam_result.exam_id
            state.outstanding_question = OutstandingQuestion.DATE_PREFERENCE
            return finish("Quel jour et quel moment vous conviendraient ?")
        # No exam established, so a date is the wrong question. Asking it
        # anyway sets no pending question and leaves the caller to guess what
        # the agent still needs.
        if state.slots.get("exam_id"):
            state.outstanding_question = OutstandingQuestion.DATE_PREFERENCE
            return finish("Quel jour et quel moment vous conviendraient ?")
        return finish(exam_bot.EXAM_QUESTION)
    if review_intent:
        return clarify_uncertainty()
    result.action = Action.ASK
    return finish("Pouvez-vous préciser votre demande, s'il vous plaît ?")


def _booking_proposal(
    decision: AgentDecision, text: str, state: DialogueState, intent: IntentDecision,
    exam_result: exam_bot.ExamMatch | None,
    *, today: date,
) -> AgentDecision:
    """Recover deterministic booking moves from clear caller input."""
    if ((state.resolve_ordinal(text) or state.resolve_offer_period(text)) is not None
            and decision.action is not Action.HOLD):
        return replace(decision, action=Action.HOLD, slots={})
    pending = state.confirmation
    if pending and state.resolve_confirmation(text) is True and decision.action is not pending.action:
        return replace(decision, action=pending.action, slots={})
    waiting_to_search = (
        intent.intent is intent_gate.Intent.EXISTING_APPOINTMENT
        and state.pending_action is Action.RESCHEDULE and state.existing_appointment is not None
        and not state.live_offers and pending is None
    )
    # A slot choice is pending and there is nothing to choose from.
    #
    # `corrected_side` invalidates the offers when the caller changes the
    # exam under them — they were found for the old one — but the pending
    # question survives, so the state says "pick an option" with no options
    # in it. Measured: the caller corrected the side after three right-knee
    # slots were read out and was asked "Quel numéro de créneau
    # choisissez-vous ?" against an empty list.
    #
    # Searching again is the only sensible move: the caller has not changed
    # their mind about wanting an appointment, only about which exam.
    stale_choice = bool(
        state.outstanding_question is OutstandingQuestion.SLOT_CHOICE
        and not state.live_offers
        and state.slots.get("exam_id")
        and pending is None
    )
    can_search_locally = bool(
        decision.fallback_reason and exam_result and exam_result.status is exam_bot.Status.MATCHED
    ) or intent.reason == "date_reply" or waiting_to_search or stale_choice
    if (decision.action is Action.ASK and exam_result and exam_result.status is exam_bot.Status.MATCHED):
        try:
            stated_preference = parse_preference(text, today=today)
        except DatePreferenceError:
            stated_preference = None
        if stated_preference and stated_preference.start is not None:
            can_search_locally = True
    if can_search_locally and decision.action is not Action.OFFER_SLOTS:
        return replace(decision, action=Action.OFFER_SLOTS, slots={})
    return _model_slot_fallback(decision, text, state)


def _model_slot_fallback(
    decision: AgentDecision, text: str, state: DialogueState,
) -> AgentDecision:
    """LLM en secours: take the model's slot when the readers found nothing.

    The brief asks for "règles et recherche floue d'abord, LLM en secours".
    The first half was built and the second was not: when
    `exam_bot.laterality_in` missed a phrasing there was no second chance, so
    the agent asked the same question again and the retry counter transferred
    the call. The model had understood — its reply said "genou gauche" — but
    the schema had no field for it to say so, and nothing consulted it.

    Deliberately last. Every deterministic branch above has already returned
    by the time this runs, so the rules keep their priority exactly as the
    brief specifies; this only ever fires where they produced nothing.
    """
    if state.outstanding_question is not OutstandingQuestion.LATERALITY:
        return decision
    if exam_bot.laterality_in(text) is not None:
        return decision  # the reader managed it; nothing to rescue

    side = decision.slots.get("laterality")
    if side not in ("droite", "gauche", "bilatéral") or not state.exam_request:
        return decision

    # Resolve through the catalogue rather than trusting the model's
    # `exam_id`: it has already returned `irm_genou` and a stale `EX034`
    # after a correction, so the side is taken and the identifier is not.
    spoken = {"droite": "droit", "gauche": "gauche", "bilatéral": "des deux"}[side]
    resolved = exam_bot.identify(
        f"{state.exam_request}. {spoken}", repair=False, use_llm=False,
    )
    if resolved.status is not exam_bot.Status.MATCHED or not resolved.exam_id:
        return decision

    state.slots["exam_id"] = resolved.exam_id
    state.outstanding_question = None
    return replace(decision, action=Action.OFFER_SLOTS, slots={})


def run_call(
    audio_paths: list[str | Path],
    caller_id: str | None = None,
    *,
    speak: bool = True,
) -> list[TurnResult]:
    """Run a whole scripted call, one clip per turn."""
    state = start_call(caller_id)
    results = []
    try:
        for path in audio_paths:
            turn = run_turn(path, state, speak=speak)
            results.append(turn)
            if turn.end_call:
                break
    finally:
        end_call(state, outcome="finished")
        flush_call_log(state)
    return results


def apply_action(
    proposal: ValidatedProposal, state: DialogueState, *, existing: bool = False,
) -> booking.BookingReply:
    """Apply a booking proposal after validation."""
    return booking.apply(proposal, state, existing=existing)


def end_call(state: DialogueState, outcome: str) -> None:
    """Close the call, release its outstanding hold, and write its summary."""
    booking.release_confirmation(state)
    state.set_offers(())
    state.outstanding_question = None
    state.existing_appointment = None
    state.pending_action = None
    state.closed = True
    # Recorded, not written. `_finish_turn` flushes it once the last turn has
    # been appended; see `DialogueState.outcome`.
    state.outcome = state.outcome or outcome


def flush_call_log(state: DialogueState) -> None:
    """Write the one-per-call summary, if a turn has not already written it.

    `_finish_turn` is the normal flusher, because a closing turn is almost
    always spoken after `end_call` releases the call's hold. This is for the
    paths that close a call without speaking again — `run_call`'s `finally`,
    and a UI that hangs up.
    """
    if state.summary_logged or not state.closed:
        return
    state.summary_logged = True
    _log_call(state, state.outcome or "finished")


def _log_call(state: DialogueState, outcome: str) -> None:
    """Write the call summary, with the caller as a salted hash or not at all."""
    if not get_settings().log_calls:
        return
    logging_utils.log_call(logging_utils.CallRecord(
        call_id=state.call_id,
        caller_ref=_caller_ref(state),
        started_at=state.started_at,
        ended_at=datetime.now().isoformat(timespec="seconds"),
        turns=sum(turn.role == "caller" for turn in state.turns),
        outcome=outcome,
        escalated=state.escalated,
        escalation_reason=None,
        appointment_id=state.slots.get("reference"),
    ))


def _caller_ref(state: DialogueState) -> str:
    """The salted hash of whoever called, or an empty column.

    An empty column is the documented degradation when `LOG_SALT` is unset —
    see `config.Settings.log_salt`. The alternative, hashing with a default
    salt, produces a log that *looks* anonymised over an eight-digit number
    space, and only one of those two outcomes misleads the person reading it.
    """
    if not state.caller_id:
        return ""
    try:
        return logging_utils.caller_ref(state.caller_id)
    except ValueError:
        logging_utils.get_logger().warning(
            "LOG_SALT is not set, so the call log's caller column is empty",
        )
        return ""


def warm_up() -> dict[str, Any]:
    """Preload the models and indexes so the first real turn is not slow.

    Written for the phone link, where the cost of not doing this lands on a
    real caller: Whisper, the sentence embedder and the frustration ensemble
    together take tens of seconds to load, and lazily they load inside the
    first turn. On the Gradio bench that is a slow first click; on a call it
    is silence while someone waits.

    Best effort, by design. Each component is loaded in its own `try`, so a
    missing frustration model or an unreachable Qdrant delays nothing and
    stops nothing — the pipeline already degrades for each of those on its
    own, and a warm-up that refuses to finish would be worse than one that
    reports what it managed. The returned dict says what actually loaded, and
    the caller is expected to log it rather than trust it.
    """
    from hermes.infra import embeddings
    from hermes.understand import frustration

    loaded: dict[str, Any] = {}
    steps: tuple[tuple[str, Any], ...] = (
        ("stt", lambda: stt.load_model().backend),
        ("lexicon", lambda: len(lexicon.load_lexicon().domain)),
        ("exam_index", lambda: len(exam_bot.get_index().exams)),
        ("embeddings", lambda: get_settings().embedding_model
         if embeddings.load_model() is not None else None),
        ("frustration", lambda: frustration.load_model() is not None),
        ("tts", lambda: tts.synthesise(greeting()).backend),
    )
    for name, step in steps:
        try:
            loaded[name] = step()
        except Exception as exc:  # noqa: BLE001 - a warm-up never blocks a call
            loaded[name] = f"unavailable: {type(exc).__name__}"
    return loaded

