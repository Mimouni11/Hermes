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
from hermes.pipeline import TurnResult
from hermes.understand import exam_bot, faq_rag, intent_gate


_WORK_REQUEST = (
    "Bonjour, j’ai une ordonnance pour une IRM du genou droit. "
    "Je travaille l’après-midi, vous auriez un créneau mardi matin ?"
)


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
    day += timedelta(days=(1 - day.weekday()) % 7)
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
                        lambda text, **kwargs: pipeline.FrustrationScore(0.0, "none", "test"))
    classify = intent_gate.classify

    def route(text: str, **kwargs: Any) -> intent_gate.IntentDecision:
        if text in ("Une IRM du genou droit", _WORK_REQUEST):
            intent = intent_gate.Intent.NEW_APPOINTMENT
        elif "rendez-vous" in text or "date de mon examen" in text:
            intent = intent_gate.Intent.EXISTING_APPOINTMENT
        else:
            return classify(text, **kwargs)
        return intent_gate.IntentDecision(
            intent, intent_gate.Action.ROUTE, 1, 1, 1, None, True, "routed", {}, {}, (),
        )

    def completion(prompt: str, **kwargs: Any) -> llm.Completion:
        if json.loads(prompt)["caller"] in ("oui", "oui oui"):
            raise llm.LLMTimeout("test")
        return llm.Completion(json.dumps({
            "reply": "Je vérifie les disponibilités.",
            "proposed_action": "offer_slots", "slots": {},
            "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(intent_gate, "classify", route)
    monkeypatch.setattr(llm, "complete", completion)
    return pipeline.start_call()


#: The name every new booking in these tests is made under.
_PATIENT = "Jean Dupont"


def _give_name(state: DialogueState, name: str = _PATIENT) -> TurnResult:
    """Answer "C'est à quel nom ?" and take the read-back that follows."""
    assert state.outstanding_question is OutstandingQuestion.PATIENT_NAME
    held = pipeline.run_text_turn(name, state)
    assert held.action is Action.CONFIRM and held.appointment_id is None
    assert "Vous confirmez" in held.reply_text and name in held.reply_text
    return held


def _choose_last(state: DialogueState, choice: str = "le dernier") -> agenda.Offer:
    offered = pipeline.run_text_turn("Une IRM du genou droit", state)
    assert offered.action is Action.OFFER_SLOTS
    assert len(state.live_offers) == 3 and "option 3" in offered.reply_text
    offer = state.live_offers[-1]
    # Choosing a slot holds it and asks who the appointment is for. A new
    # booking cannot be read back, let alone confirmed, without a name.
    asked = pipeline.run_text_turn(choice, state)
    assert asked.action is Action.ASK and asked.appointment_id is None
    _give_name(state)
    assert agenda.counts_by_status().get("booked", 0) == 0
    assert all(agenda.get_slot(slot_id).call_id == state.call_id for slot_id in offer.slot_ids)
    return offer


@pytest.mark.parametrize("choice", [
    "D’accord, je vais prendre celui juste après le premier, alors.",
    "Je préfère le créneau du milieu.",
])
def test_slot_choice_after_faq_keeps_the_exam_and_offers(
    booking_call: DialogueState, monkeypatch: pytest.MonkeyPatch, choice: str,
) -> None:
    first = pipeline.run_text_turn("Une IRM du genou droit", booking_call)
    assert first.action is Action.OFFER_SLOTS
    offers = booking_call.live_offers
    faq = "Ah, juste avant de choisir, vous ouvrez à quelle heure ?"
    entry = faq_rag.FaqEntry("horaires", "Quels horaires ?", "Nous ouvrons à 8h.")
    monkeypatch.setattr(faq_rag, "search", lambda text: [faq_rag.Retrieved(entry, 1.0)])

    def no_exam_lookup(*args: Any, **kwargs: Any) -> None:
        pytest.fail("an FAQ or a slot choice must not restart exam identification")

    monkeypatch.setattr(exam_bot, "identify", no_exam_lookup)
    def no_intent_classifier(*args: Any, **kwargs: Any) -> None:
        pytest.fail("an active booking must bypass the general classifier")

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        context = json.loads(prompt)
        assert context["needs_intent_review"]
        assert context["known_slots"]["exam_id"] == "EX034"
        assert [offer["index"] for offer in context["offers"]] == [1, 2, 3]
        assert "exam" not in context
        answering = context["caller"] == faq
        payload = {
            "reply": "D'accord.", "proposed_action": "answer" if answering else "hold",
            "proposed_intent": "info" if answering else "new_appointment",
            "slots": {} if answering else {"slot_index": 2},
            "answerable": answering or None, "used_faq_ids": [entry.faq_id] if answering else [],
            "safety_mentions": [], "end_call": False,
        }
        if not answering:
            assert {"role": "agent", "text": answered} in context["history"]
        return llm.Completion(json.dumps(payload), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(intent_gate, "classify", no_intent_classifier)
    monkeypatch.setattr(llm, "complete", complete)
    # The answer hands the booking back. Returning it on its own left the
    # caller with a fact and no question while three offers were still live.
    answered = f"{entry.answer} {pipeline.PENDING_QUESTIONS[OutstandingQuestion.SLOT_CHOICE]}"
    assert pipeline.run_text_turn(faq, booking_call).reply_text == answered
    assert booking_call.live_offers == offers
    assert pipeline.run_text_turn(choice, booking_call).action is Action.ASK
    _give_name(booking_call)
    assert booking_call.confirmation and booking_call.confirmation.offer == offers[1]


def test_a_digression_is_answered_when_the_model_keeps_the_booking(
    booking_call: DialogueState, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grounded answer is grounded whatever intent the turn ended up as.

    Measured failure, mid-booking with slots live: "est-ce que je dois etre a
    jeun pour ca ?". The FAQ returned `jeun` at 0.883 and the model answered
    from it, proposing `new_appointment` because a digression does not end
    the appointment. The answer was readable only under `intent is INFO`, so
    the turn fell past it, burned a retry and replied "Quel numero de creneau
    choisissez-vous ?" — the caller's question was answered by the system and
    then discarded.

    The companion test above covers the same digression when the model
    proposes `info` instead. Both have to work: which of the two it returns
    is the model's choice, not a property of the turn.
    """
    offered = pipeline.run_text_turn("Une IRM du genou droit", booking_call)
    assert offered.action is Action.OFFER_SLOTS
    offers = booking_call.live_offers

    faq = "est-ce que je dois etre a jeun pour ca ?"
    entry = faq_rag.FaqEntry("jeun", "Dois-je etre a jeun ?", "Cela depend de l'examen.")
    monkeypatch.setattr(faq_rag, "search", lambda text: [faq_rag.Retrieved(entry, 0.883)])

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        return llm.Completion(json.dumps({
            "reply": "Cela depend. Quel creneau preferez-vous ?",
            "proposed_action": "answer",
            # The model keeps the appointment rather than relabelling the
            # call as an enquiry. This is the line the old gate tripped on.
            "proposed_intent": "new_appointment",
            "slots": {}, "answerable": True, "used_faq_ids": ["jeun"],
            "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", complete)
    answered = pipeline.run_text_turn(faq, booking_call)

    assert answered.action is Action.ANSWER
    assert entry.answer in answered.reply_text
    # Answered, then handed back: the question returns and the offers stand.
    assert pipeline.PENDING_QUESTIONS[OutstandingQuestion.SLOT_CHOICE] in answered.reply_text
    assert booking_call.live_offers == offers
    assert booking_call.outstanding_question is OutstandingQuestion.SLOT_CHOICE
    # A digression is not a failure to understand, so it must not count as a
    # retry — two of those transfer the call.
    assert booking_call.failed_matches == 0 and booking_call.audio_retries == 0

    assert pipeline.run_text_turn("le deuxieme", booking_call).action is Action.ASK
    _give_name(booking_call)
    assert booking_call.confirmation and booking_call.confirmation.offer == offers[1]


def test_offers_name_the_exam_so_a_side_correction_is_audible(
    booking_call: DialogueState,
) -> None:
    """The read-back says which exam the offers are for.

    The slot lines carry the room ("IRM 1"), never the exam. A caller who
    corrected the side heard the same three offers read back with nothing to
    tell them the switch had taken — which, from their side of the call, is
    indistinguishable from being ignored.
    """
    offered = pipeline.run_text_turn("Une IRM du genou droit", booking_call)

    assert offered.action is Action.OFFER_SLOTS
    assert agenda.get_exam("EX034").name_fr in offered.reply_text
    assert "option 1" in offered.reply_text


def test_a_booking_carries_the_patient_name_into_the_agenda(
    booking_call: DialogueState,
) -> None:
    """An appointment must name a patient, not the call that created it.

    `patient_alias` used to be `f"Appel {state.call_id}"` — the call's own
    uuid4. The reference is unique and collision-checked, so it was sound;
    the record behind it named nobody. Six characters spoken aloud once were
    the only key to it, and neither the caller nor the centre could find the
    appointment again without them.
    """
    offer = _choose_last(booking_call)
    booked = pipeline.run_text_turn("oui", booking_call)

    assert booked.action is Action.BOOK and booked.appointment_id
    appointment = agenda.get_appointment(booked.appointment_id)
    assert appointment.patient_alias == _PATIENT
    assert appointment.slot_ids == offer.slot_ids
    assert booking_call.call_id not in appointment.patient_alias


def test_a_slot_cannot_be_booked_before_a_name_is_given(
    booking_call: DialogueState,
) -> None:
    """The name question is the only route from a held slot to a confirmation."""
    pipeline.run_text_turn("Une IRM du genou droit", booking_call)
    held = pipeline.run_text_turn("le dernier", booking_call)

    assert held.action is Action.ASK
    assert booking_call.outstanding_question is OutstandingQuestion.PATIENT_NAME
    assert agenda.counts_by_status().get("booked", 0) == 0

    # "oui" is not a name, so it cannot stand in for one.
    premature = pipeline.run_text_turn("oui", booking_call)

    assert premature.appointment_id is None
    assert agenda.counts_by_status().get("booked", 0) == 0


def test_an_unusable_answer_re_asks_for_the_name(booking_call: DialogueState) -> None:
    pipeline.run_text_turn("Une IRM du genou droit", booking_call)
    pipeline.run_text_turn("le dernier", booking_call)
    again = pipeline.run_text_turn("123456", booking_call)

    assert again.action is Action.ASK
    assert again.reply_text == pipeline.PENDING_QUESTIONS[OutstandingQuestion.PATIENT_NAME]
    assert booking_call.outstanding_question is OutstandingQuestion.PATIENT_NAME
    # The name still lands once it is given.
    _give_name(booking_call)


def test_a_reschedule_keeps_the_name_it_was_booked_under(
    booking_call: DialogueState,
) -> None:
    """Asking again on a move would invite a second, differently spelled name."""
    reference = agenda.confirm_booking("0", "EX034", "Fatma Trabelsi")
    pipeline.run_text_turn("Je dois changer la date de mon examen", booking_call)
    pipeline.run_text_turn(reference, booking_call)
    held = pipeline.run_text_turn("le premier", booking_call)

    assert held.action is Action.CONFIRM
    assert booking_call.outstanding_question is OutstandingQuestion.CONFIRMATION
    assert agenda.get_appointment(reference).patient_alias == "Fatma Trabelsi"


def test_booking_confirms_the_held_window_even_on_timeout(booking_call: DialogueState) -> None:
    offer = _choose_last(booking_call, "le 3eme option")
    result = pipeline.run_text_turn("oui oui", booking_call)
    assert result.action is Action.BOOK and result.appointment_id
    appointment = agenda.get_appointment(result.appointment_id)
    assert (appointment.exam_id, appointment.slot_ids) == ("EX034", offer.slot_ids)
    assert appointment.ref_code in result.reply_text and result.end_call
    duplicate = pipeline.run_text_turn("oui", booking_call)
    assert duplicate.end_call and duplicate.appointment_id is None


def test_spoken_offers_use_distinct_times_across_rooms(booking_call: DialogueState) -> None:
    with closing(agenda.connect()) as conn, agenda.transaction(conn):
        conn.execute("INSERT INTO rooms (id, modality, name) VALUES ('irm-2', 'irm', 'IRM 2')")
        conn.execute("""
            INSERT INTO slots (id, room_id, start, "end", status)
            SELECT id || '-duplicate', 'irm-2', start, "end", status FROM slots WHERE room_id = 'irm'
        """)

    result = pipeline.run_text_turn("Une IRM du genou droit", booking_call)
    assert result.action is Action.OFFER_SLOTS
    assert len(booking_call.live_offers) == 3
    assert len({offer.start for offer in booking_call.live_offers}) == 3


def test_explicit_day_is_used_when_the_model_reasks(
    booking_call: DialogueState, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tuesday = agenda.last_bookable_day()
    assert tuesday is not None and tuesday.weekday() == 1

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        return llm.Completion(json.dumps({
            "reply": "Quel jour vous conviendrait ?", "proposed_action": "ask", "slots": {},
            "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", complete)
    with agenda.frozen_clock(datetime.combine(tuesday - timedelta(days=3), datetime.min.time())):
        result = pipeline.run_text_turn(_WORK_REQUEST, booking_call)
    assert result.action is Action.OFFER_SLOTS
    assert booking_call.live_offers
    assert all(offer.start.date() == tuesday and offer.is_morning for offer in booking_call.live_offers)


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


def test_caller_can_correct_a_yes_before_booking(
    booking_call: DialogueState, monkeypatch: pytest.MonkeyPatch,
) -> None:
    offer = _choose_last(booking_call)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("an explicit withdrawal must bypass the general classifier")

    monkeypatch.setattr(intent_gate, "classify", unexpected)
    prompts = []

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        prompts.append(json.loads(prompt))
        raise llm.LLMTimeout("test")

    monkeypatch.setattr(llm, "complete", complete)
    result = pipeline.run_text_turn(
        "Oui… enfin non, je viens de voir que je travaille à cette heure-là.", booking_call,
    )
    assert result.action is Action.ASK and result.appointment_id is None
    assert len(prompts) == 1 and prompts[0]["outstanding_question"] == "confirmation"
    assert result.escalation is None and booking_call.confirmation is None
    assert booking_call.outstanding_question is OutstandingQuestion.DATE_PREFERENCE
    assert all(agenda.get_slot(slot_id).status == "free" for slot_id in offer.slot_ids)


def test_uncertain_confirmation_cannot_be_authorized_by_the_model(
    booking_call: DialogueState, monkeypatch: pytest.MonkeyPatch,
) -> None:
    offer = _choose_last(booking_call)
    monkeypatch.setattr(intent_gate, "classify", lambda *args, **kwargs: intent_gate.IntentDecision(
        intent_gate.Intent.INFO, intent_gate.Action.CLARIFY, 0.8, 0.4, 0.1,
        intent_gate.Intent.NEW_APPOINTMENT, True, "ambiguous", {}, {}, (),
    ))
    monkeypatch.setattr(pipeline.faq_rag, "search", lambda text: [])

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        context = json.loads(prompt)
        assert context["needs_intent_review"] and context["outstanding_question"] == "confirmation"
        return llm.Completion(json.dumps({
            "reply": "Je confirme.", "proposed_action": "book", "proposed_intent": "new_appointment",
            "slots": {"confirmation": True}, "answerable": None, "used_faq_ids": [],
            "safety_mentions": [], "end_call": False,
        }), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", complete)
    result = pipeline.run_text_turn("Oui, si c'est plutôt vendredi", booking_call)
    assert result.action is Action.ASK and result.appointment_id is None
    assert "oui ou non" in result.reply_text
    assert all(agenda.get_slot(slot_id).status == "held" for slot_id in offer.slot_ids)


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
