"""Check agent proposals against caller input and Python-owned booking state."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from hermes.agent import AgentDecision
from hermes.book.agenda import REF_ALPHABET, REF_LENGTH, Offer
from hermes.book.dates import DatePreference, validate_preference
from hermes.config import get_settings
from hermes.state import Action, DialogueState, OutstandingQuestion, is_ordinal_reply, offer_reply_period
from hermes.understand import exam_bot


class ProposalError(ValueError):
    """The proposal needs clarification or human review."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ValidatedProposal:
    """Arguments resolved from current call context. Agenda availability is checked later."""

    action: Action
    exam_id: str
    preference: DatePreference | None = None
    offer: Offer | None = None
    reference: str | None = None
    original_slot_id: str | None = None


def _check_exam(exam_id: str | None, catalogue: exam_bot.ExamIndex, *, bookable: bool) -> str:
    exam = catalogue.exams.get(exam_id) if exam_id else None
    if exam is None:
        raise ProposalError("unknown_exam")
    if bookable and exam.escalate:
        raise ProposalError("exam_requires_transfer")
    return exam.exam_id


def _search_exam(
    proposed: str | None,
    state: DialogueState,
    match: exam_bot.ExamMatch | None,
    catalogue: exam_bot.ExamIndex,
) -> str:
    if match is not None and match.needs_human:
        raise ProposalError("exam_requires_transfer")
    if match is None or match.status is exam_bot.Status.MATCHED:
        verified = match.exam_id if match else state.slots.get("exam_id")
        if proposed is not None and proposed != verified:
            raise ProposalError("exam_conflict")
        return _check_exam(verified, catalogue, bookable=True)

    if (not proposed or match.status is not exam_bot.Status.CLARIFY
            or match.reason is not exam_bot.Reason.CLOSE_BASES):
        raise ProposalError("exam_needs_clarification")

    settings = get_settings()
    limit = max(0, min(5, settings.exam_llm_candidates))
    base = catalogue.base_for(proposed)
    if base is None or not any(
        candidate.base_key == base.key and proposed in candidate.exam_ids
        and candidate.score >= settings.exam_fuzzy_threshold
        for candidate in match.candidates[:limit]
    ):
        raise ProposalError("exam_not_in_shortlist")
    resolved, _ = exam_bot.resolve(base, match.laterality, match.contrast, catalogue)
    if resolved != proposed:
        raise ProposalError("exam_variant_conflict")
    return _check_exam(proposed, catalogue, bookable=True)


def validate_proposal(
    decision: AgentDecision,
    text: str,
    state: DialogueState,
    catalogue: exam_bot.ExamIndex,
    *,
    now: datetime,
    last_day: date,
    exam_match: exam_bot.ExamMatch | None = None,
) -> ValidatedProposal | None:
    """Resolve a booking proposal without changing dialogue state or the agenda."""
    action = decision.action
    if action not in (Action.OFFER_SLOTS, Action.HOLD, Action.BOOK, Action.RESCHEDULE, Action.CANCEL):
        return None
    if state.escalated:
        raise ProposalError("call_escalated")

    proposed_exam = decision.slots.get("exam_id")
    if action is Action.OFFER_SLOTS:
        exam_id = _search_exam(proposed_exam, state, exam_match, catalogue)
        preference = validate_preference(
            text, now=now, last_day=last_day, model_day=decision.slots.get("day"),
            model_period=decision.slots.get("period"),
        )
        # Keep the day the caller already asked for.
        #
        # `validate_preference` reads this turn only, so any re-search that
        # was not itself a date request fell back to the default day.
        # Measured, in a reschedule: the caller asked for jeudi, was offered
        # three jeudi slots, held one, withdrew it with "oui enfin non,
        # attendez", then said "finalement le premier" — and was read back
        # lundi. Nobody had mentioned lundi since the first search.
        #
        # A stated preference still wins, so answering "Quel autre jour ?"
        # with a new day replaces this rather than being merged with it.
        if preference is None:
            preference = state.booking_preference
        return ValidatedProposal(action, exam_id, preference=preference)

    if action is Action.HOLD:
        if state.outstanding_question is not OutstandingQuestion.SLOT_CHOICE or not state.live_offers:
            raise ProposalError("no_live_offers")
        if is_ordinal_reply(text):
            offer = state.resolve_ordinal(text)
            if offer is None:
                raise ProposalError("invalid_slot_choice")
        elif offer_reply_period(text):
            offer = state.resolve_offer_period(text)
            if offer is None:
                raise ProposalError("invalid_slot_choice")
        else:
            index = decision.slots.get("slot_index")
            if type(index) is not int or not 1 <= index <= len(state.live_offers):
                raise ProposalError("invalid_slot_choice")
            offer = state.live_offers[index - 1]

        if offer.start <= now or offer.start.date() > last_day:
            raise ProposalError("stale_offer")
        current_exam = state.slots.get("exam_id")
        if ((current_exam is not None and current_exam != offer.exam_id)
                or (proposed_exam is not None and proposed_exam != offer.exam_id)):
            raise ProposalError("exam_conflict")
        exam_id = _check_exam(offer.exam_id, catalogue, bookable=True)
        return ValidatedProposal(action, exam_id, offer=offer)

    pending = state.confirmation
    if pending is None or pending.action is not action or state.pending_action is not action:
        raise ProposalError("no_matching_confirmation")
    if state.resolve_confirmation(text) is not True:
        raise ProposalError("confirmation_required")
    if proposed_exam is not None and proposed_exam != pending.exam_id:
        raise ProposalError("exam_conflict")
    if decision.slots.get("slot_index") is not None:
        raise ProposalError("confirmation_slot_conflict")
    proposed_ref = decision.slots.get("reference")
    if proposed_ref is not None and proposed_ref != pending.reference:
        raise ProposalError("reference_conflict")
    if action in (Action.CANCEL, Action.RESCHEDULE):
        reference = pending.reference
        if (reference is None or len(reference) != REF_LENGTH
                or any(char not in REF_ALPHABET for char in reference)):
            raise ProposalError("invalid_reference")
        if pending.original_slot_id is None:
            raise ProposalError("no_matching_confirmation")
    if action in (Action.BOOK, Action.RESCHEDULE):
        if pending.offer is None or pending.offer.exam_id != pending.exam_id:
            raise ProposalError("no_matching_hold")
        if pending.held_until is None or pending.held_until <= now or pending.offer.start <= now:
            raise ProposalError("expired_hold")
        if pending.offer.start.date() > last_day:
            raise ProposalError("stale_offer")
    exam_id = _check_exam(pending.exam_id, catalogue, bookable=action is not Action.CANCEL)
    return ValidatedProposal(action, exam_id, offer=pending.offer, reference=pending.reference,
                             original_slot_id=pending.original_slot_id)
