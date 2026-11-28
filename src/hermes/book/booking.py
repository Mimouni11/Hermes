"""Apply guarded booking actions and build replies from agenda results."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta

from hermes.book import agenda
from hermes.book.dates import DatePreference
from hermes.book.proposals import ValidatedProposal
from hermes.state import (
    Action, DialogueState, OutstandingQuestion, PendingConfirmation, appointment_reference,
)

_CANCEL_REQUEST = re.compile(r"\b(?:annuler|annulation|annulez)\b")
_MOVE_REQUEST = re.compile(r"\b(?:deplacer|reporter|reprogrammer|modifier|changer la date)\b")


@dataclass(frozen=True)
class BookingReply:
    text: str
    action: Action
    reference: str | None = None


def release_confirmation(state: DialogueState) -> None:
    """Release any hold owned by this call before discarding its confirmation."""
    pending = state.confirmation
    if pending and pending.offer:
        try:
            agenda.release_hold(pending.offer.slot_id, call_id=state.call_id)
        except (agenda.SlotUnavailable, agenda.SlotNotFound):
            # The window was already taken or removed. There is nothing left to release.
            pass
    state.confirmation = None
    if state.outstanding_question is OutstandingQuestion.CONFIRMATION:
        state.pending_action = None
        state.outstanding_question = None


def reset_existing(state: DialogueState) -> None:
    """Forget the previously selected appointment and release any replacement hold."""
    release_confirmation(state)
    state.set_offers(())
    state.pending_action = None
    state.existing_appointment = None
    state.booking_preference = None
    state.slots.pop("reference", None)
    state.slots.pop("exam_id", None)
    state.outstanding_question = None


def prepare_existing(state: DialogueState, text: str, suggested: Action) -> BookingReply | None:
    """Read a caller-supplied reference and prepare an operation for confirmation."""
    normalized = agenda.strip_accents(text.casefold())
    cancel, move = bool(_CANCEL_REQUEST.search(normalized)), bool(_MOVE_REQUEST.search(normalized))
    reference = appointment_reference(
        text, expecting_reference=state.outstanding_question is OutstandingQuestion.REFERENCE,
    )
    current = state.existing_appointment
    pending = state.pending_action
    if cancel and move:
        reset_existing(state)
        return BookingReply("Souhaitez-vous déplacer ou annuler votre rendez-vous ?", Action.ASK)
    requested = Action.CANCEL if cancel else Action.RESCHEDULE if move else None
    if current and reference is None and requested in (None, pending):
        return None
    action = requested or (pending if pending in (Action.CANCEL, Action.RESCHEDULE) else suggested)
    if action not in (Action.CANCEL, Action.RESCHEDULE):
        return BookingReply("Souhaitez-vous déplacer ou annuler votre rendez-vous ?", Action.ASK)

    reference = reference or (current.ref_code if current else None)
    reset_existing(state)
    state.pending_action = action
    state.outstanding_question = OutstandingQuestion.REFERENCE
    if reference is None:
        return BookingReply("Quelle est la référence de votre rendez-vous ?", Action.ASK)
    try:
        appointment = agenda.get_appointment(reference)
    except agenda.UnknownRefCode:
        return BookingReply("Je ne retrouve pas ce rendez-vous. Pouvez-vous vérifier la référence ?", Action.ASK)

    state.existing_appointment = appointment
    state.slots.update(exam_id=appointment.exam_id, reference=appointment.ref_code)
    state.outstanding_question = None
    if action is Action.RESCHEDULE:
        return None
    exam = agenda.get_exam(appointment.exam_id)
    details = exam.name_fr
    if appointment.start:
        start = appointment.start
        details += f", le {start.day} {agenda.MONTHS_FR[start.month - 1]} à {start:%H:%M}"
    state.confirmation = PendingConfirmation(
        Action.CANCEL, appointment.exam_id, reference=appointment.ref_code,
        original_slot_id=appointment.slot_id,
    )
    state.outstanding_question = OutstandingQuestion.CONFIRMATION
    return BookingReply(f"J'ai trouvé votre rendez-vous pour {details}. Vous confirmez son annulation ?",
                        Action.CONFIRM)


def _find_offers(exam_id: str, preference: DatePreference | None) -> list[agenda.Offer]:
    if preference is None or preference.start is None or preference.end is None:
        period = preference.period if preference else None
        offers = agenda.find_slots(exam_id, period=period, distinct_starts=True)
        if period is None and len(offers) > 1 and all(offer.is_morning for offer in offers):
            afternoon = agenda.find_slots(exam_id, period="après-midi", limit=1)
            if afternoon:
                offers[-1] = afternoon[0]
        return offers
    offers: list[agenda.Offer] = []
    day = preference.start
    while day <= preference.end and len(offers) < 3:
        offers.extend(agenda.find_slots(exam_id, day=day, period=preference.period,
                                        limit=3 - len(offers), distinct_starts=True))
        day += timedelta(days=1)
    return offers


def offer_slots(
    state: DialogueState, exam_id: str, preference: DatePreference | None,
    *, appointment: agenda.Appointment | None = None,
) -> BookingReply:
    release_confirmation(state)
    offers = _find_offers(exam_id, preference)
    state.existing_appointment = appointment
    state.pending_action = Action.RESCHEDULE if appointment else None
    if appointment:
        state.slots["reference"] = appointment.ref_code
    else:
        state.slots.pop("reference", None)
    state.slots["exam_id"] = exam_id
    state.booking_preference = preference
    state.exam_request = None
    state.set_offers(offers)
    if not offers:
        state.outstanding_question = OutstandingQuestion.DATE_PREFERENCE
        return BookingReply("Je n'ai pas de créneau pour cette recherche. Quel autre jour vous conviendrait ?",
                            Action.ASK)
    spoken = ", ".join(f"option {index}, {agenda.format_slot(offer)}"
                       for index, offer in enumerate(offers, start=1))
    return BookingReply(f"Je peux vous proposer {spoken}. Quel créneau préférez-vous ?", Action.OFFER_SLOTS)


def refresh_offers(state: DialogueState, exam_id: str) -> BookingReply:
    refreshed = offer_slots(state, exam_id, state.booking_preference,
                            appointment=state.existing_appointment)
    return BookingReply(f"Le créneau n'est plus réservé. {refreshed.text}", refreshed.action)


def apply(proposal: ValidatedProposal, state: DialogueState, *, existing: bool = False) -> BookingReply:
    """Execute a validated agenda operation through the agenda."""
    if proposal.action is Action.OFFER_SLOTS:
        return offer_slots(state, proposal.exam_id, proposal.preference,
                           appointment=state.existing_appointment if existing else None)

    if proposal.action in (Action.RESCHEDULE, Action.CANCEL):
        if proposal.reference is None or proposal.original_slot_id is None:
            raise ValueError("an existing appointment operation needs a verified reference and original slot")
        if proposal.action is Action.CANCEL:
            agenda.cancel_appointment(proposal.reference, expected_slot_id=proposal.original_slot_id)
            _complete(state)
            return BookingReply("Votre rendez-vous est annulé.", Action.CANCEL, proposal.reference)
        if proposal.offer is None:
            raise ValueError("rescheduling requires a held replacement")
        updated = agenda.change_appointment(
            proposal.reference, proposal.offer.slot_id, call_id=state.call_id,
            expected_slot_id=proposal.original_slot_id, require_live_hold=True,
        )
        _complete(state)
        return BookingReply(
            f"Votre rendez-vous est déplacé à ce créneau : {agenda.format_slot(proposal.offer)}. "
            f"Votre référence reste {updated.ref_code}.", Action.RESCHEDULE, updated.ref_code,
        )

    offer = proposal.offer
    if offer is None:
        raise ValueError("a validated hold or booking requires an offer")
    exam = agenda.get_exam(proposal.exam_id)
    if proposal.action is Action.HOLD:
        appointment = state.existing_appointment if existing else None
        if existing and appointment is None:
            raise ValueError("holding a replacement requires the verified existing appointment")
        held = agenda.hold_slot(offer.slot_ids, state.call_id, require_future=True)
        expires = min(slot.held_until for slot in held if slot.held_until is not None)
        operation = Action.RESCHEDULE if appointment else Action.BOOK
        state.set_offers(())
        state.pending_action = operation
        state.outstanding_question = OutstandingQuestion.CONFIRMATION
        state.confirmation = PendingConfirmation(
            operation, proposal.exam_id, offer, expires,
            reference=appointment.ref_code if appointment else None,
            original_slot_id=appointment.slot_id if appointment else None,
        )
        question = "Vous confirmez le déplacement ?" if appointment else "Vous confirmez ?"
        return BookingReply(
            f"Je vous propose {exam.name_fr}, {agenda.format_slot(offer)}. {question}",
            Action.CONFIRM,
        )
    if proposal.action is not Action.BOOK:
        raise ValueError("unsupported new-booking action")
    reference = agenda.confirm_booking(
        offer.slot_id, proposal.exam_id, patient_alias=f"Appel {state.call_id}",
        call_id=state.call_id, require_live_hold=True,
    )
    _complete(state)
    reply = f"Votre rendez-vous est confirmé. Votre référence est {reference}."
    if exam.requires_fasting:
        reply += " Cet examen se fait à jeun."
    return BookingReply(reply, Action.BOOK, reference)


def _complete(state: DialogueState) -> None:
    state.confirmation = None
    state.existing_appointment = None
    state.pending_action = None
    state.outstanding_question = None
    state.closed = True
