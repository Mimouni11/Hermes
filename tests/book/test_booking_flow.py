"""Appointment operations use live offers and confirmations in a temporary agenda."""

import json
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from hermes import pipeline
from hermes.book import agenda
from hermes.infra import llm
from hermes.state import Action, DialogueState, OutstandingQuestion
from hermes.understand import exam_bot, intent_gate


@pytest.fixture
def booking_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DialogueState:
    db = tmp_path / "agenda.db"
    exams = tmp_path / "exams.csv"
    exams.write_text("id,modality,duration_min,name_fr,preparation_fr\n"
                     "EX034,IRM,50,IRM du genou droit,\n", encoding="utf-8")
    monkeypatch.setattr(agenda, "DB_PATH", db)
    monkeypatch.setattr(agenda, "EXAMS_CSV", exams)
    monkeypatch.setattr(agenda, "_EXAM_CACHE", {})
    agenda.init_db()
    day = date.today() + timedelta(days=7)
    start = datetime.combine(day, datetime.min.time()).replace(hour=9)
    with closing(agenda.connect()) as conn, agenda.transaction(conn):
        conn.execute("INSERT INTO rooms (id, modality, name) VALUES ('irm', 'irm', 'IRM')")
        conn.executemany(
            'INSERT INTO slots (id, room_id, start, "end", status) VALUES (?, \'irm\', ?, ?, \'free\')',
            [(str(i), (start + timedelta(minutes=25 * i)).strftime(agenda.DT_FORMAT),
              (start + timedelta(minutes=25 * (i + 1))).strftime(agenda.DT_FORMAT))
             for i in range(6)],
        )

    exam = exam_bot.Exam("EX034", "IRM du genou droit", "IRM", "droite", "non", "Genou",
                         50, False, "")
    index = exam_bot.ExamIndex((), {"EX034": exam})
    match = exam_bot.ExamMatch(exam_bot.Status.MATCHED, exam_bot.Reason.CLEAR_WINNER,
                             "EX034", (), 100, 20, False, "", (), laterality="droite")
    monkeypatch.setattr(exam_bot, "get_index", lambda: index)
    monkeypatch.setattr(exam_bot, "identify", lambda *args, **kwargs: match)
    monkeypatch.setattr(pipeline.lexicon, "repair", lambda text: pipeline.lexicon.RepairResult(text, text))
    monkeypatch.setattr(pipeline, "score_frustration",
                        lambda text: pipeline.FrustrationScore(0.0, "none", "test"))
    classify = intent_gate.classify

    def route(text: str, **kwargs: Any) -> intent_gate.IntentDecision:
        if text == "Une IRM du genou droit":
            intent = intent_gate.Intent.NEW_APPOINTMENT
        elif "rendez-vous" in text or "date de mon examen" in text:
            intent = intent_gate.Intent.EXISTING_APPOINTMENT
        else:
            return classify(text, **kwargs)
        return intent_gate.IntentDecision(
            intent, intent_gate.Action.ROUTE, 1, 1, 1, None, True, "routed", {}, {}, (),
        )

    def completion(prompt: str, **kwargs: Any) -> llm.Completion:
        if json.loads(prompt)["caller"] == "oui":
            raise llm.LLMTimeout("test")
        return llm.Completion(json.dumps({
            "reply": "Je vérifie les disponibilités.",
            "proposed_action": "offer_slots", "slots": {},
            "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(intent_gate, "classify", route)
    monkeypatch.setattr(llm, "complete", completion)
    return pipeline.start_call()


def _choose_last(state: DialogueState) -> agenda.Offer:
    offered = pipeline.run_text_turn("Une IRM du genou droit", state)
    assert offered.action is Action.OFFER_SLOTS
    assert len(state.live_offers) == 3 and "option 3" in offered.reply_text
    offer = state.live_offers[-1]
    held = pipeline.run_text_turn("le dernier", state)
    assert held.action is Action.CONFIRM and held.appointment_id is None
    assert "Vous confirmez" in held.reply_text
    assert agenda.counts_by_status().get("booked", 0) == 0
    assert all(agenda.get_slot(slot_id).call_id == state.call_id for slot_id in offer.slot_ids)
    return offer


def test_booking_confirms_the_held_window_even_on_timeout(booking_call: DialogueState) -> None:
    offer = _choose_last(booking_call)
    result = pipeline.run_text_turn("oui", booking_call)
    assert result.action is Action.BOOK and result.appointment_id
    appointment = agenda.get_appointment(result.appointment_id)
    assert (appointment.exam_id, appointment.slot_ids) == ("EX034", offer.slot_ids)
    assert appointment.ref_code in result.reply_text and result.end_call
    duplicate = pipeline.run_text_turn("oui", booking_call)
    assert duplicate.end_call and duplicate.appointment_id is None


def test_released_hold_cannot_be_confirmed_even_with_unchanged_dialogue(
    booking_call: DialogueState,
) -> None:
    offer = _choose_last(booking_call)
    agenda.release_hold(offer.slot_id, call_id=booking_call.call_id)
    result = pipeline.run_text_turn("oui", booking_call)
    assert result.action is Action.OFFER_SLOTS and result.appointment_id is None
    assert "n'est plus réservé" in result.reply_text
    assert booking_call.confirmation is None and booking_call.live_offers
    assert agenda.counts_by_status().get("booked", 0) == 0


def test_declining_confirmation_releases_the_hold(booking_call: DialogueState) -> None:
    offer = _choose_last(booking_call)
    result = pipeline.run_text_turn("non merci", booking_call)
    assert result.action is Action.ASK
    assert booking_call.outstanding_question is OutstandingQuestion.DATE_PREFERENCE
    assert all(agenda.get_slot(slot_id).status == "free" for slot_id in offer.slot_ids)


def test_reschedule_accepts_reference_on_next_turn_and_keeps_it(
    booking_call: DialogueState,
) -> None:
    reference = agenda.confirm_booking("0", "EX034", "patient")
    request = pipeline.run_text_turn("Je dois changer la date de mon examen", booking_call)
    assert request.action is Action.ASK
    assert booking_call.outstanding_question is OutstandingQuestion.REFERENCE

    offers = pipeline.run_text_turn(f"c'est {reference}", booking_call)
    assert offers.action is Action.OFFER_SLOTS
    replacement = booking_call.live_offers[1]
    confirmation = pipeline.run_text_turn("le deuxième", booking_call)
    assert confirmation.action is Action.CONFIRM
    assert "déplacement" in confirmation.reply_text
    assert agenda.get_appointment(reference).slot_id == "0"

    result = pipeline.run_text_turn("oui", booking_call)
    assert result.action is Action.RESCHEDULE and result.appointment_id == reference
    updated = agenda.get_appointment(reference)
    assert updated.slot_ids == replacement.slot_ids
    assert agenda.get_slot("0").status == "free"
    assert result.end_call


def test_lost_replacement_hold_does_not_move_original(booking_call: DialogueState) -> None:
    reference = agenda.confirm_booking("0", "EX034", "patient")
    offered = pipeline.run_text_turn(f"Je veux déplacer mon rendez-vous, référence {reference}", booking_call)
    assert offered.action is Action.OFFER_SLOTS
    offer = booking_call.live_offers[0]
    assert pipeline.run_text_turn("le premier", booking_call).action is Action.CONFIRM
    agenda.release_hold(offer.slot_id, call_id=booking_call.call_id)

    result = pipeline.run_text_turn("oui", booking_call)
    assert result.action is Action.OFFER_SLOTS and not result.end_call
    assert agenda.get_appointment(reference).slot_id == "0"
    assert booking_call.pending_action is Action.RESCHEDULE


def test_cancel_only_after_read_back_and_explicit_confirmation(booking_call: DialogueState) -> None:
    reference = agenda.confirm_booking("0", "EX034", "patient")
    confirmation = pipeline.run_text_turn(
        f"Je veux annuler mon rendez-vous, la référence c'est {reference}", booking_call,
    )
    assert confirmation.action is Action.CONFIRM
    assert "Vous confirmez son annulation ?" in confirmation.reply_text
    assert agenda.get_appointment(reference).slot_id == "0"

    result = pipeline.run_text_turn("oui, annulez-le", booking_call)
    assert result.action is Action.CANCEL and result.appointment_id == reference
    with pytest.raises(agenda.UnknownRefCode):
        agenda.get_appointment(reference)
    assert agenda.get_slot("0").status == "free"


def test_caller_can_withdraw_cancellation(booking_call: DialogueState) -> None:
    reference = agenda.confirm_booking("0", "EX034", "patient")
    request = f"Je veux annuler mon rendez-vous, ma référence est {reference}"
    assert pipeline.run_text_turn(request, booking_call).action is Action.CONFIRM
    result = pipeline.run_text_turn("non attendez, finalement je le garde", booking_call)
    assert result.action is Action.END and result.end_call
    assert agenda.get_appointment(reference).slot_id == "0"


def test_moved_appointment_requires_a_fresh_read_back(booking_call: DialogueState) -> None:
    reference = agenda.confirm_booking("0", "EX034", "patient")
    request = f"Je veux annuler mon rendez-vous, référence {reference}"
    assert pipeline.run_text_turn(request, booking_call).action is Action.CONFIRM
    agenda.change_appointment(reference, "2")

    result = pipeline.run_text_turn("oui", booking_call)
    assert result.action is Action.ASK and not result.end_call
    assert booking_call.outstanding_question is OutstandingQuestion.REFERENCE
    assert agenda.get_appointment(reference).slot_id == "2"


def test_model_cannot_supply_reference_on_behalf_of_caller(
    booking_call: DialogueState, monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference = agenda.confirm_booking("0", "EX034", "patient")

    def completion(prompt: str, **kwargs: Any) -> llm.Completion:
        return llm.Completion(json.dumps({
            "reply": "Votre rendez-vous est annulé.",
            "proposed_action": "cancel", "slots": {"reference": reference},
            "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": True,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", completion)
    result = pipeline.run_text_turn("Je veux annuler mon rendez-vous", booking_call)
    assert result.action is Action.ASK and not result.end_call
    assert booking_call.existing_appointment is None
    assert agenda.get_appointment(reference).slot_id == "0"
