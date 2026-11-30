"""The model can only propose booking operations supported by call state."""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta

import pytest

from hermes.agent import AgentDecision, parse_response
from hermes.book.agenda import Offer
from hermes.book.dates import DatePreference, DatePreferenceError
from hermes.book.proposals import ProposalError, validate_proposal
from hermes.state import Action, DialogueState, OutstandingQuestion, PendingConfirmation
from hermes.understand import exam_bot

NOW = datetime(2026, 11, 28, 10)
LAST_DAY = date(2026, 12, 13)


def proposal(action: Action, **slots: str | int | bool) -> AgentDecision:
    return parse_response(json.dumps({
        "reply": "Je vérifie les informations.", "proposed_action": action.value, "slots": slots,
        "answerable": None, "used_faq_ids": [], "safety_mentions": [], "end_call": False,
    }))


@pytest.fixture
def catalogue() -> exam_bot.ExamIndex:
    right = exam_bot.Exam("EX034", "IRM du genou droit", "IRM", "droite",
                          "non", "Genou", 25, False, "")
    left = replace(right, exam_id="EX035", name="IRM du genou gauche", laterality="gauche")
    flagged = replace(right, exam_id="EX042", escalate=True)
    base = exam_bot.Base("genou", "IRM", "genou", "IRM du genou", (), ("EX034", "EX035"),
                         frozenset({"IRM"}), ("droite", "gauche"), ("non",))
    return exam_bot.ExamIndex((base,), {exam.exam_id: exam for exam in (right, left, flagged)})


@pytest.fixture
def match() -> exam_bot.ExamMatch:
    candidate = exam_bot.Candidate("genou", "IRM du genou", 100, ("EX034", "EX035"))
    return exam_bot.ExamMatch(
        exam_bot.Status.MATCHED, exam_bot.Reason.CLEAR_WINNER, "EX034", (candidate,),
        100, 20, False, "", (), laterality="droite",
    )


@pytest.fixture
def offers() -> tuple[Offer, ...]:
    return tuple(
        Offer("EX034", str(hour), (str(hour),), "room", "IRM", "IRM",
              datetime(2026, 12, 3, hour), datetime(2026, 12, 3, hour, 25))
        for hour in (9, 11, 14)
    )


def test_search_uses_verified_exam_and_local_date(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    state = DialogueState("call")
    checked = validate_proposal(proposal(Action.OFFER_SLOTS), "jeudi matin", state, catalogue,
                                now=NOW, last_day=LAST_DAY, exam_match=match)
    assert checked is not None and checked.exam_id == "EX034"
    assert checked.preference is not None and checked.preference.start == date(2026, 12, 3)
    assert checked.preference.period == "matin"
    assert state.slots == {}


def test_a_re_search_keeps_the_day_the_caller_already_asked_for(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    """`validate_preference` reads one turn, so the call's own day has to persist.

    Measured, in a reschedule: the caller asked for jeudi, was offered three
    jeudi slots, held one, withdrew it with "oui enfin non, attendez", then
    said "finalement le premier" — and was read back lundi. Nobody had
    mentioned lundi since the first search.
    """
    state = DialogueState("call")
    state.booking_preference = DatePreference(
        start=date(2026, 12, 3), end=date(2026, 12, 3), period="matin",
    )
    checked = validate_proposal(proposal(Action.OFFER_SLOTS), "finalement le premier",
                                state, catalogue, now=NOW, last_day=LAST_DAY,
                                exam_match=match)

    assert checked is not None and checked.preference is not None
    assert checked.preference.start == date(2026, 12, 3)
    assert checked.preference.period == "matin"


def test_a_stated_day_replaces_the_one_the_call_was_carrying(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    """Answering "Quel autre jour ?" must override, not merge."""
    state = DialogueState("call")
    state.booking_preference = DatePreference(
        start=date(2026, 12, 3), end=date(2026, 12, 3), period="matin",
    )
    checked = validate_proposal(proposal(Action.OFFER_SLOTS), "plutôt vendredi",
                                state, catalogue, now=NOW, last_day=LAST_DAY,
                                exam_match=match)

    assert checked is not None and checked.preference is not None
    assert checked.preference.start == date(2026, 12, 4)


def test_search_rejects_a_model_date_that_contradicts_the_caller(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    """The caller's own words win, and the turn survives.

    This used to raise, which rejected the model's date by throwing away the
    caller's with it: "jeudi matin" parses correctly, the model answered
    2026-12-04, and the caller was asked for the day they had just given.
    Dropping the model's value rejects it just as firmly and keeps the turn.
    """
    checked = validate_proposal(proposal(Action.OFFER_SLOTS, day="2026-12-04"), "jeudi matin",
                                DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY,
                                exam_match=match)

    assert checked is not None and checked.preference is not None
    assert checked.preference.start == date(2026, 12, 3)
    assert checked.preference.end == date(2026, 12, 3)
    assert checked.preference.period == "matin"


def test_a_model_period_cannot_override_the_caller(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    checked = validate_proposal(proposal(Action.OFFER_SLOTS, period="après-midi"), "jeudi matin",
                                DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY,
                                exam_match=match)

    assert checked is not None and checked.preference is not None
    assert checked.preference.period == "matin"


def test_a_date_outside_the_horizon_is_still_refused(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    """Dropping the conflict raise must not drop the horizon check with it."""
    with pytest.raises(DatePreferenceError):
        validate_proposal(proposal(Action.OFFER_SLOTS), "le 15 décembre",
                          DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY,
                          exam_match=match)


def test_model_cannot_override_a_verified_exam(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    with pytest.raises(ProposalError, match="exam_conflict"):
        validate_proposal(proposal(Action.OFFER_SLOTS, exam_id="EX035"), "Une IRM du genou droit",
                          DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY, exam_match=match)


@pytest.mark.parametrize(("proposed", "reason"), [
    ("EX035", "exam_variant_conflict"), ("EX042", "exam_not_in_shortlist"),
])
def test_shortlisted_exam_must_resolve_to_requested_variant(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch, proposed: str, reason: str,
) -> None:
    ambiguous = replace(match, status=exam_bot.Status.CLARIFY, reason=exam_bot.Reason.CLOSE_BASES,
                        exam_id=None)
    with pytest.raises(ProposalError, match=reason):
        validate_proposal(proposal(Action.OFFER_SLOTS, exam_id=proposed), "Le droit",
                          DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY,
                          exam_match=ambiguous)
    checked = validate_proposal(proposal(Action.OFFER_SLOTS, exam_id="EX034"), "Le droit",
                                DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY,
                                exam_match=ambiguous)
    assert checked is not None and checked.exam_id == "EX034"


def test_missing_side_requires_clarification(
    catalogue: exam_bot.ExamIndex, match: exam_bot.ExamMatch,
) -> None:
    incomplete = replace(match, status=exam_bot.Status.CLARIFY, reason=exam_bot.Reason.MISSING_SIDE,
                         exam_id=None, laterality=None)
    with pytest.raises(ProposalError, match="exam_needs_clarification"):
        validate_proposal(proposal(Action.OFFER_SLOTS, exam_id="EX034"), "Une IRM du genou",
                          DialogueState("call"), catalogue, now=NOW, last_day=LAST_DAY,
                          exam_match=incomplete)


def test_existing_exam_is_rechecked_for_transfer(catalogue: exam_bot.ExamIndex) -> None:
    state = DialogueState("call", slots={"exam_id": "EX042"})
    with pytest.raises(ProposalError, match="exam_requires_transfer"):
        validate_proposal(proposal(Action.OFFER_SLOTS), "jeudi", state, catalogue,
                          now=NOW, last_day=LAST_DAY)


def test_ordinal_uses_spoken_order_even_if_model_picks_another_offer(
    catalogue: exam_bot.ExamIndex, offers: tuple[Offer, ...],
) -> None:
    state = DialogueState("call")
    state.set_offers(offers)
    checked = validate_proposal(proposal(Action.HOLD, slot_index=1), "le dernier", state,
                                catalogue, now=NOW, last_day=LAST_DAY)
    assert checked is not None and checked.offer is offers[2]
    assert state.outstanding_question is OutstandingQuestion.SLOT_CHOICE


def test_out_of_range_ordinal_cannot_be_rescued_by_the_model(
    catalogue: exam_bot.ExamIndex, offers: tuple[Offer, ...],
) -> None:
    state = DialogueState("call")
    state.set_offers(offers)
    with pytest.raises(ProposalError, match="invalid_slot_choice"):
        validate_proposal(proposal(Action.HOLD, slot_index=1), "le cinquième", state,
                          catalogue, now=NOW, last_day=LAST_DAY)


def test_booking_needs_an_explicit_yes_to_a_live_hold(
    catalogue: exam_bot.ExamIndex, offers: tuple[Offer, ...],
) -> None:
    pending = PendingConfirmation(Action.BOOK, "EX034", offers[0], NOW + timedelta(minutes=5))
    state = DialogueState("call", pending_action=Action.BOOK, confirmation=pending,
                          outstanding_question=OutstandingQuestion.CONFIRMATION)
    decision = proposal(Action.BOOK, confirmation=True)
    with pytest.raises(ProposalError, match="confirmation_required"):
        validate_proposal(decision, "oui mais plutôt vendredi", state, catalogue,
                          now=NOW, last_day=LAST_DAY)
    with pytest.raises(ProposalError, match="expired_hold"):
        validate_proposal(decision, "oui", state, catalogue,
                          now=NOW + timedelta(minutes=5), last_day=LAST_DAY)
    checked = validate_proposal(decision, "oui", state, catalogue, now=NOW, last_day=LAST_DAY)
    assert checked is not None and checked.offer is offers[0]
    assert state.confirmation is pending


def test_cancellation_stays_bound_to_the_read_back_reference(catalogue: exam_bot.ExamIndex) -> None:
    pending = PendingConfirmation(Action.CANCEL, "EX034", reference="A7K9Q2", original_slot_id="9")
    state = DialogueState("call", pending_action=Action.CANCEL, confirmation=pending,
                          outstanding_question=OutstandingQuestion.CONFIRMATION)
    with pytest.raises(ProposalError, match="reference_conflict"):
        validate_proposal(proposal(Action.CANCEL, reference="R9M3X7"), "oui", state,
                          catalogue, now=NOW, last_day=LAST_DAY)
    with pytest.raises(ProposalError, match="no_matching_confirmation"):
        validate_proposal(proposal(Action.RESCHEDULE), "oui", state,
                          catalogue, now=NOW, last_day=LAST_DAY)
    checked = validate_proposal(proposal(Action.CANCEL), "oui, annulez-le", state,
                                catalogue, now=NOW, last_day=LAST_DAY)
    assert checked is not None and checked.reference == "A7K9Q2"
