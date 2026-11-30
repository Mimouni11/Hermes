"""Slot choices are resolved against the offers presented in this call."""

from datetime import datetime

import pytest

from hermes.book.agenda import Offer
from hermes.state import DialogueState, OutstandingQuestion


@pytest.fixture
def offers() -> tuple[Offer, ...]:
    return tuple(
        Offer("EX075", f"slot-{hour}", (f"slot-{hour}",), "room", "Radio", "radiographie",
              datetime(2026, 12, 3, hour), datetime(2026, 12, 3, hour, 5))
        for hour in (11, 9, 14)
    )


@pytest.mark.parametrize(("text", "index"), [
    ("le dernier", 2),
    ("  LE DEUXIÈME.  ", 1),
    ("d’accord, le premier créneau alors", 0),
    ("bon, le deuxième", 1),
    ("le premier me va", 0),
    ("le premier ira", 0),
    ("le 2ème", 1),
    ("le 3eme option", 2),
    ("l’option 3", 2),
    ("D’accord, je vais prendre celui juste après le premier, alors.", 1),
    ("celui juste avant le dernier", 1),
    # A discourse filler between the opener and the choice. Rejecting these
    # cost two things at once: the choice was re-read as a fresh search, back
    # to the default day rather than the one the caller had asked for, and
    # the turn stopped counting as an answer to the pending question, so the
    # frustration model scored it and the agent apologised for the wait.
    ("bon, alors le deuxième créneau", 1),
    ("alors le deuxième", 1),
    ("du coup le troisième", 2),
    ("donc le 2ème", 1),
    ("dans ce cas le premier", 0),
])
def test_ordinal_uses_presented_order(offers: tuple[Offer, ...], text: str, index: int) -> None:
    state = DialogueState("call")
    state.set_offers(offers)
    assert state.resolve_ordinal(text) is offers[index]


@pytest.mark.parametrize("text", [
    "le cinquième",
    "celui juste après le dernier",
    "non, pas le deuxième",
    "le premier ou le deuxième",
    "et mon dernier scanner montrait une tache sur le foie, c'est grave ?",
    "celui de l'après-midi",
])
def test_unresolved_choice_preserves_offers(offers: tuple[Offer, ...], text: str) -> None:
    state = DialogueState("call")
    state.set_offers(offers)
    assert state.resolve_ordinal(text) is None
    assert state.live_offers == offers


def test_ordinal_requires_current_offers_and_a_pending_choice(offers: tuple[Offer, ...]) -> None:
    state = DialogueState("call", live_offers=offers)
    assert state.resolve_ordinal("le premier") is None

    state.set_offers(offers[1:])
    assert state.outstanding_question is OutstandingQuestion.SLOT_CHOICE
    assert state.resolve_ordinal("le premier") is offers[1]

    state.set_offers(())
    assert state.outstanding_question is None
    assert state.resolve_ordinal("le premier") is None


@pytest.mark.parametrize(("first_audio", "second_audio"), [
    (True, True), (False, False), (True, False), (False, True),
])
def test_second_consecutive_failure_signals_transfer(
    first_audio: bool, second_audio: bool,
) -> None:
    state = DialogueState("call")
    assert state.record_retry(audio=first_audio) is False
    assert state.record_retry(audio=second_audio) is True
    assert state.audio_retries == int(first_audio) + int(second_audio)
    assert state.failed_matches + state.audio_retries == 2


def test_usable_reply_resets_retries_and_keeps_booking_context(offers: tuple[Offer, ...]) -> None:
    state = DialogueState("call")
    state.set_offers(offers)
    assert state.record_retry(audio=True) is False
    assert state.resolve_ordinal("le premier") is offers[0]

    state.reset_retries()
    assert (state.audio_retries, state.failed_matches) == (0, 0)
    assert state.record_retry() is False
    assert state.live_offers == offers
    assert state.outstanding_question is OutstandingQuestion.SLOT_CHOICE


def test_hard_frustration_signals_transfer_on_first_hit() -> None:
    state = DialogueState("call")
    assert state.record_frustration("hard") is True


def test_two_consecutive_soft_hits_signal_transfer() -> None:
    state = DialogueState("call")
    assert state.record_frustration("soft") is False
    assert state.record_frustration("soft") is True


@pytest.mark.parametrize("level", ["none", None])
def test_calm_or_unscored_turn_breaks_soft_streak(level: str | None) -> None:
    state = DialogueState("call")
    assert state.record_frustration("soft") is False
    assert state.record_frustration(level) is False
    assert state.consecutive_soft_hits == 0
    assert state.record_frustration("soft") is False


# --------------------------------------------------------------------------
# The pending side question (WP6)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "le droit",
    "a gauche",
    "euh... le droit je crois",
    "je pense le gauche",
    "attendez non, c'est marque gauche sur l'ordonnance, pardon",
])
def test_a_hedged_side_still_answers_the_side_question(text: str) -> None:
    """A side inside a sentence answers "droit ou gauche ?" just as a bare one does.

    The bare-side `fullmatch` rejected every hedge, so the agent asked the
    same question again, scored the repetition as frustration, and
    transferred callers who had answered correctly the first time.
    """
    state = DialogueState(call_id="t")
    state.outstanding_question = OutstandingQuestion.LATERALITY

    assert state.expects_side_reply(text) is True


@pytest.mark.parametrize("text", ["euh je ne sais pas", "c'est pour mon genou", "banane"])
def test_a_turn_without_a_side_does_not_answer_the_side_question(text: str) -> None:
    state = DialogueState(call_id="t")
    state.outstanding_question = OutstandingQuestion.LATERALITY

    assert state.expects_side_reply(text) is False


@pytest.mark.parametrize("text", ["le droit", "euh... le droit je crois"])
def test_no_side_is_read_when_no_side_was_asked(text: str) -> None:
    """The loose reader is only safe behind the pending question.

    Outside it, "le droit" can be a permission, a right-hand side, or part of
    a longer request the exam matcher owns.
    """
    assert DialogueState(call_id="t").expects_side_reply(text) is False
