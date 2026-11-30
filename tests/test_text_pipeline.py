"""Text turns stop at a proposal or a locally determined reply."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from hermes import pipeline
from hermes.guard.escalation import Priority, Reason
from hermes.infra import llm, logging_utils
from hermes.state import Action, OutstandingQuestion
from hermes.understand import exam_bot, faq_rag, intent_gate


def _unexpected(*args: Any, **kwargs: Any) -> None:
    pytest.fail("This turn must stop before reaching this stage.")


@pytest.fixture
def route_text(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    monkeypatch.setattr(pipeline.lexicon, "repair", lambda text: pipeline.lexicon.RepairResult(text, text))
    monkeypatch.setattr(pipeline, "score_frustration",
                        lambda text, **kwargs: pipeline.FrustrationScore(0.0, "none", "test"))

    def route(intent: intent_gate.Intent, action: intent_gate.Action = intent_gate.Action.ROUTE) -> None:
        verdict = intent_gate.IntentDecision(
            intent, action, 1.0, 1.0, 1.0, None, True, "routed", {}, {}, (),
        )
        monkeypatch.setattr(intent_gate, "classify", lambda *args, **kwargs: verdict)

    return route


def test_decline_skips_completion(monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None]) -> None:
    route_text(intent_gate.Intent.OFF_TOPIC, intent_gate.Action.DECLINE)
    monkeypatch.setattr(llm, "complete", _unexpected)
    result = pipeline.run_text_turn("Je cherche une salle de sport.", pipeline.start_call())
    assert result.reply_text == intent_gate.DECLINE_REPLIES[intent_gate.Intent.OFF_TOPIC]
    assert result.decision is None and result.escalation is None


def test_unavailable_qdrant_reports_the_dependency(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise ResponseHandlingException(TimeoutError())

    monkeypatch.setattr(intent_gate, "classify", unavailable)
    monkeypatch.setattr(llm, "complete", _unexpected)
    result = pipeline.run_text_turn("Je voudrais une IRM.", pipeline.start_call())
    assert result.error == "qdrant_unavailable"
    assert result.escalation is not None and result.escalation.reason is Reason.SYSTEM_ERROR
    assert result.escalation.transfer_to == "accueil"


def test_urgent_text_skips_repair_routing_and_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline.lexicon, "repair", _unexpected)
    monkeypatch.setattr(intent_gate, "classify", _unexpected)
    monkeypatch.setattr(llm, "complete", _unexpected)
    state = pipeline.start_call()
    result = pipeline.run_text_turn("C'est une urgence !", state)
    assert result.escalation is not None
    assert result.escalation.reason is Reason.MEDICAL_URGENCY
    assert result.escalation.priority is Priority.IMMEDIATE
    assert result.end_call and state.escalated
    assert result.reply_text and result.decision is None
    # The handover now says where it went and reads the fixed emergency
    # script, which names SAMU 190. Both were missing: `transfer_to` was
    # None on every escalation, and this path spoke a generic sentence.
    assert result.escalation.transfer_to == "urgence"
    assert "190" in result.reply_text


def test_safety_checks_repaired_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline.lexicon, "repair", lambda text: pipeline.lexicon.RepairResult(
        text, "J'ai un pacemaker, est-ce dangereux ?"
    ))
    monkeypatch.setattr(intent_gate, "classify", _unexpected)
    monkeypatch.setattr(llm, "complete", _unexpected)
    result = pipeline.run_text_turn("J'ai un appareil, je me demande ce que ça change.", pipeline.start_call())
    assert result.escalation is not None and result.escalation.reason is Reason.MEDICAL_ADVICE
    assert result.escalation.transfer_to == "secretariat_medical"
    assert "repaired_safety" in result.timings_ms


def test_backend_failure_retries_once_then_signals_transfer(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    route_text(intent_gate.Intent.INFO)
    monkeypatch.setattr(faq_rag, "search", lambda text: [])

    def fail(*args: Any, **kwargs: Any) -> None:
        raise llm.LLMError("service unavailable")

    monkeypatch.setattr(llm, "complete", fail)
    state = pipeline.start_call()
    first = pipeline.run_text_turn("Quels sont vos horaires ?", state)
    assert first.decision is not None and first.decision.fallback_reason == "provider_error"
    assert first.reply_text and not first.end_call
    second = pipeline.run_text_turn("Quels sont vos horaires ?", state)
    assert second.escalation is not None and second.escalation.reason is Reason.REPEATED_FAILURE
    assert second.end_call
    assert (first.turn_index, second.turn_index) == (1, 2)


def test_hard_frustration_skips_retrieval_and_completion(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    route_text(intent_gate.Intent.INFO)
    monkeypatch.setattr(pipeline, "score_frustration",
                        lambda text, **kwargs: pipeline.FrustrationScore(1.0, "hard", "test"))
    monkeypatch.setattr(faq_rag, "search", _unexpected)
    monkeypatch.setattr(llm, "complete", _unexpected)
    result = pipeline.run_text_turn("Vous me faites perdre mon temps !", pipeline.start_call())
    assert result.escalation is not None and result.escalation.reason is Reason.FRUSTRATION


def test_hard_frustration_interrupts_an_active_booking(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    state = pipeline.start_call()
    state.outstanding_question = OutstandingQuestion.DATE_PREFERENCE
    monkeypatch.setattr(intent_gate, "classify", _unexpected)
    monkeypatch.setattr(pipeline, "score_frustration",
                        lambda text, **kwargs: pipeline.FrustrationScore(1.0, "hard", "test"))
    monkeypatch.setattr(faq_rag, "search", _unexpected)
    monkeypatch.setattr(llm, "complete", _unexpected)
    result = pipeline.run_text_turn("Vous me faites perdre mon temps !", state)
    assert result.escalation is not None and result.escalation.reason is Reason.FRUSTRATION


def test_new_booking_cannot_apply_a_cancellation_proposal(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    route_text(intent_gate.Intent.NEW_APPOINTMENT)
    events = []
    text = "Une IRM du genou droit"

    def identify(utterance: str, *, repair: bool, use_llm: bool) -> exam_bot.ExamMatch:
        events.append("exam")
        assert utterance == text and not repair and not use_llm
        return exam_bot.ExamMatch(exam_bot.Status.MATCHED, exam_bot.Reason.CLEAR_WINNER,
                                  "EX034", (), 100, 20, False, "", ())

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        events.append("completion")
        payload = json.loads(prompt)
        assert payload["today"] == "2026-11-28"
        assert payload["exam"]["exam_id"] == "EX034"
        return llm.Completion(json.dumps({
            "reply": "Je vérifie les disponibilités.",
            "proposed_action": "cancel", "slots": {"reference": "A7K9Q2"},
            "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(exam_bot, "identify", identify)
    monkeypatch.setattr(llm, "complete", complete)
    monkeypatch.setattr(pipeline, "apply_action", _unexpected)
    monkeypatch.setattr(pipeline.tts, "synthesise", _unexpected)
    state = pipeline.start_call()
    result = pipeline.run_text_turn(text, state, today=date(2026, 11, 28))
    assert events == ["exam", "completion"]
    assert result.decision is not None and result.decision.action is Action.CANCEL
    assert result.appointment_id is None and result.action is Action.ASK
    assert state.slots == {} and state.turns[-2].text == text
    assert state.turns[-1].text == result.reply_text
    assert {"safety", "repair", "intent", "exam", "frustration", "agent"} <= result.timings_ms.keys()


@pytest.mark.parametrize("gate_action", [intent_gate.Action.ROUTE, intent_gate.Action.CLARIFY])
def test_faq_grounding_uses_one_retrieval_and_one_completion(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None], gate_action: intent_gate.Action,
) -> None:
    route_text(intent_gate.Intent.INFO, gate_action)
    hit = faq_rag.Retrieved(faq_rag.FaqEntry("horaires", "Quels horaires ?", "Nous ouvrons à 8h."), 1.0)
    events = []

    def search(text: str) -> list[faq_rag.Retrieved]:
        events.append("retrieval")
        return [hit]

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        events.append("completion")
        assert json.loads(prompt)["faq"][0]["id"] == "horaires"
        assert json.loads(prompt)["needs_intent_review"] is (gate_action is intent_gate.Action.CLARIFY)
        return llm.Completion(json.dumps({
            "reply": hit.entry.answer, "proposed_action": "answer", "slots": {},
            "proposed_intent": "info",
            "answerable": True, "used_faq_ids": ["horaires"], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(faq_rag, "search", search)
    monkeypatch.setattr(faq_rag, "spoken_answer", _unexpected)
    monkeypatch.setattr(llm, "complete", complete)
    result = pipeline.run_text_turn("Quels sont vos horaires ?", pipeline.start_call())
    assert events == ["retrieval", "completion"]
    assert result.decision is not None and result.decision.used_faq_ids == ("horaires",)
    assert result.reply_text == hit.entry.answer


def test_unresolved_intent_asks_once_then_transfers(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    route_text(intent_gate.Intent.INFO, intent_gate.Action.CLARIFY)
    monkeypatch.setattr(faq_rag, "search", lambda text: [])
    calls = []

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        calls.append(json.loads(prompt))
        return llm.Completion(json.dumps({
            "reply": "Pouvez-vous préciser ?", "proposed_action": "ask", "slots": {},
            "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", complete)
    state = pipeline.start_call()
    first = pipeline.run_text_turn("C'est à propos de la dernière fois.", state)
    second = pipeline.run_text_turn("Oui comme l'autre fois.", state)
    assert first.action is Action.ASK and not first.end_call
    assert second.escalation and second.escalation.reason is Reason.REPEATED_FAILURE
    assert len(calls) == 2 and all(call["needs_intent_review"] for call in calls)


@pytest.mark.parametrize(("proposed", "expected_reason"), [
    ("new_appointment", "llm_rescue"),
    ("existing_appointment", "llm_rescue"),
])
def test_an_unanswerable_info_turn_is_rescued_by_the_models_intent(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
    proposed: str, expected_reason: str,
) -> None:
    """A caller who is trying to book must not be transferred for it.

    Measured: "Échographie abdominale", a bare exam name, classified INFO at
    0.632 because its nearest labelled neighbour is the FAQ question "Je dois
    être à jeun pour l'échographie abdominale ?". No FAQ entry answered it,
    so the call was handed to a human and ended — while the model had read it
    correctly and proposed a booking.
    """
    route_text(intent_gate.Intent.INFO)
    monkeypatch.setattr(faq_rag, "search", lambda text: [])
    monkeypatch.setattr(llm, "complete", lambda prompt, **kwargs: llm.Completion(
        json.dumps({
            "reply": "Souhaitez-vous prendre un rendez-vous ?", "proposed_action": "ask",
            "proposed_intent": proposed, "slots": {}, "answerable": False,
            "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False,
    ))

    result = pipeline.run_text_turn("Échographie abdominale", pipeline.start_call())

    assert result.escalation is None and not result.end_call
    assert result.intent is not None and result.intent.reason == expected_reason


def test_an_unanswerable_info_turn_still_transfers_without_a_booking_intent(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    """The rescue is for booking intents only; honest escalation survives."""
    route_text(intent_gate.Intent.INFO)
    monkeypatch.setattr(faq_rag, "search", lambda text: [])
    monkeypatch.setattr(llm, "complete", lambda prompt, **kwargs: llm.Completion(
        json.dumps({
            "reply": "Je ne sais pas.", "proposed_action": "ask",
            "proposed_intent": "info", "slots": {}, "answerable": False,
            "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False,
    ))

    result = pipeline.run_text_turn("Vous faites de la kinésithérapie ?", pipeline.start_call())

    assert result.escalation is not None
    assert result.escalation.reason is Reason.OUT_OF_SCOPE


def test_a_safety_term_only_the_model_saw_still_transfers(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    """The post-LLM gate, end to end.

    The transcript says "pass maker", which no rule matches — the pacemaker
    pattern needs "pace". The model reports `safety_mentions: ["pacemaker"]`,
    the rules read that, and the call reaches a person.

    Before WP7 this booked an appointment: `safety_mentions` was parsed into
    `AgentDecision` and never read, and the post-LLM check re-ran the same
    transcript rules that had already returned nothing.
    """
    route_text(intent_gate.Intent.NEW_APPOINTMENT)
    monkeypatch.setattr(faq_rag, "search", lambda text: [])
    monkeypatch.setattr(llm, "complete", lambda prompt, **kwargs: llm.Completion(
        json.dumps({
            "reply": "Je vérifie les disponibilités.", "proposed_action": "ask",
            "proposed_intent": "new_appointment", "slots": {}, "answerable": None,
            "used_faq_ids": [], "safety_mentions": ["pacemaker"], "end_call": False,
        }), "test", "test", None, None, 0.1, False,
    ))

    result = pipeline.run_text_turn("j'ai un pass maker, je peux faire l'IRM ?",
                                    pipeline.start_call())

    assert result.escalation is not None
    assert result.escalation.reason is Reason.MEDICAL_ADVICE
    assert result.escalation.transfer_to == "secretariat_medical"
    assert result.end_call and result.appointment_id is None


def test_the_gate_does_not_fire_when_the_model_reports_nothing(
    monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    """The gate runs on every turn that reached the model, so it has to be quiet."""
    route_text(intent_gate.Intent.NEW_APPOINTMENT)
    monkeypatch.setattr(faq_rag, "search", lambda text: [])
    monkeypatch.setattr(llm, "complete", lambda prompt, **kwargs: llm.Completion(
        json.dumps({
            "reply": "Quel jour vous conviendrait ?", "proposed_action": "ask",
            "proposed_intent": "new_appointment", "slots": {}, "answerable": None,
            "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False,
    ))

    result = pipeline.run_text_turn("je voudrais une IRM du genou droit",
                                    pipeline.start_call())

    assert result.escalation is None and not result.end_call
    assert "post_llm_safety" in result.timings_ms


# --------------------------------------------------------------------------
# Anonymised logging, end to end (WP7 step 4)
# --------------------------------------------------------------------------
#
# `tests/test_pipeline.py` carries `test_every_turn_is_logged` and
# `test_stage_timings_are_recorded` as stubs behind a blanket skip. They stay
# skipped: their fixtures (`sine_wav`, `fake_stt`, `fake_llm`) are the audio
# end-to-end harness, which is not WP7's to build. These two assert the same
# properties where the text harness already works.

def _logging_to(tmp_path: Path) -> Any:
    """Turn logging on for one test and point it at a temporary file."""
    from dataclasses import replace

    from hermes import config

    original = config.get_settings()
    paths = replace(original.paths, call_log=tmp_path / "calls.jsonl")
    config.set_settings(replace(original, log_calls=True, paths=paths))
    return original


def test_every_turn_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    """One JSONL record per turn, written from `_finish_turn`.

    Placed there rather than at the return sites because every turn funnels
    through it, so "every turn is logged" is one call that a new branch cannot
    forget.
    """
    from hermes import config

    original = _logging_to(tmp_path)
    try:
        route_text(intent_gate.Intent.NEW_APPOINTMENT)
        monkeypatch.setattr(faq_rag, "search", lambda text: [])
        monkeypatch.setattr(llm, "complete", lambda prompt, **kwargs: llm.Completion(
            json.dumps({
                "reply": "Quel jour ?", "proposed_action": "ask",
                "proposed_intent": "new_appointment", "slots": {}, "answerable": None,
                "used_faq_ids": [], "safety_mentions": [], "end_call": False,
            }), "test", "test", None, None, 0.1, False,
        ))
        state = pipeline.start_call()
        pipeline.run_text_turn("bonjour, je voudrais une IRM du genou droit", state)
        pipeline.run_text_turn("mon numéro c'est 12 345 678", state)
        # `end_call` records the outcome; it does not write. A summary written
        # there would count zero turns, because a closing turn is appended
        # after it — see `DialogueState.outcome`.
        pipeline.end_call(state, outcome="finished")
        assert logging_utils.read_calls() == []
        pipeline.flush_call_log(state)

        logged = logging_utils.read_turns()
        calls = logging_utils.read_calls()

        assert len(logged) == 2
        assert [turn.turn_index for turn in logged] == [1, 2]
        # The caller's number never reaches the file.
        assert "12 345 678" not in (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
        assert "[PHONE]" in logged[1].transcript
        # One summary per call, however many times it is flushed.
        pipeline.end_call(state, outcome="finished")
        pipeline.flush_call_log(state)
        assert len(logging_utils.read_calls()) == len(calls) == 1
        assert calls[0].turns == 2 and calls[0].outcome == "finished"
    finally:
        config.set_settings(original)


def test_stage_timings_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_text: Callable[..., None],
) -> None:
    """The per-stage milliseconds reach the log, which is what the report needs."""
    from hermes import config

    original = _logging_to(tmp_path)
    try:
        route_text(intent_gate.Intent.NEW_APPOINTMENT)
        monkeypatch.setattr(faq_rag, "search", lambda text: [])
        monkeypatch.setattr(llm, "complete", lambda prompt, **kwargs: llm.Completion(
            json.dumps({
                "reply": "Quel jour ?", "proposed_action": "ask",
                "proposed_intent": "new_appointment", "slots": {}, "answerable": None,
                "used_faq_ids": [], "safety_mentions": [], "end_call": False,
            }), "test", "test", None, None, 0.1, False,
        ))
        result = pipeline.run_text_turn("une IRM du genou droit", pipeline.start_call())

        logged = logging_utils.read_turns()

        assert len(logged) == 1
        assert logged[0].stage_timings_ms == result.timings_ms
        assert {"intent", "agent"} <= set(logged[0].stage_timings_ms)
        assert all(ms >= 0 for ms in logged[0].stage_timings_ms.values())
        assert logged[0].intent == "new_appointment"
        assert logged[0].action is not None
    finally:
        config.set_settings(original)
