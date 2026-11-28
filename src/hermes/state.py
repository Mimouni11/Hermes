"""Per-call dialogue state and contextual slot selection."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from hermes.book.agenda import REF_ALPHABET, REF_LENGTH, Appointment, Offer, period_bounds, strip_accents
from hermes.book.dates import DatePreference
from hermes.config import RETRY_TRANSFER_THRESHOLD, SOFT_FRUSTRATION_TRANSFER_THRESHOLD


class Action(str, Enum):
    """The action associated with a turn."""

    ANSWER = "answer"
    ASK = "ask"
    CONFIRM = "confirm"
    BOOK = "book"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"
    OFFER_SLOTS = "offer_slots"
    HOLD = "hold"
    ESCALATE = "escalate"
    REFUSE = "refuse"
    END = "end"


class OutstandingQuestion(str, Enum):
    SLOT_CHOICE = "slot_choice"
    CONFIRMATION = "confirmation"
    LATERALITY = "laterality"
    DATE_PREFERENCE = "date_preference"
    REFERENCE = "reference"


@dataclass
class Turn:
    """One entry in the call history."""

    role: str
    text: str
    intent: str | None = None
    action: str | None = None


@dataclass(frozen=True)
class PendingConfirmation:
    """The operation and details Python read back to the caller."""

    action: Action
    exam_id: str
    offer: Offer | None = None
    held_until: datetime | None = None
    reference: str | None = None
    original_slot_id: str | None = None


_ORDINALS = {
    "premier": 1, "premiere": 1, "deuxieme": 2, "second": 2, "seconde": 2,
    "troisieme": 3, "quatrieme": 4, "cinquieme": 5,
}
_OFFER_CHOICE = re.compile(
    r"(?:(?:d['’]accord|ok|bon|oui)[, ]+)?"
    r"(?:(?:je vais prendre|je prends|je prendrai) )?"
    r"(?:(?:celui|celle)(?: qui est)? (?:juste )?(?P<relative>avant|apres) )?"
    r"(?:(?:le|la) )?"
    r"(?P<ordinal>" + "|".join(_ORDINALS) + r"|derniere?|(?P<number>[1-9][0-9]?)(?:er|re|e|eme)"
    r"|(?:l')?option (?P<option_number>[1-9][0-9]?))"
    r"(?: creneau| option)?(?:,? alors| me va| ira| s['’]il vous plait)?[.!]?"
)
_AFFIRMATIVE = re.compile(
    r"(?:(?:oui(?:[ ,]+oui)*|d'accord)(?:[ ,]+(?:c'est (?:parfait|bon|ça)|voilà|merci))?|parfait)"
)
_OFFER_PERIOD = re.compile(r"(?:celui|celle|le creneau) (?:du |de l')(?P<period>matin|apres[- ]midi)[.!]?")
_NEGATIVE = re.compile(r"non(?: merci)?")
_WITHDRAWN_YES = re.compile(r"oui[ ,.?!;…]+(?:enfin|pardon) non(?:[ ,;:].*)?")
_KEEP_APPOINTMENT = re.compile(r"(?:non(?: attendez)?[ ,]+)?(?:finalement )?je (?:le|la) garde")
_SIDE_REPLY = re.compile(r"(?:(?:le|la|c[oô]t[ée]|[àa]) )?(?:droit[e]?|gauche|bilat[ée]ral[e]?)")
_CONFIRMABLE_ACTIONS = {Action.BOOK, Action.RESCHEDULE, Action.CANCEL}
_REFERENCE = rf"([{REF_ALPHABET.lower()}]{{{REF_LENGTH}}})"
_NAMED_REFERENCE = re.compile(rf"\b(?:reference|code)(?: est| c'est)?[ :]+{_REFERENCE}\b")
_REFERENCE_REPLY = re.compile(rf"(?:c'est |c est )?{_REFERENCE}[.!]?")


def _normalize_reply(text: str) -> str:
    return " ".join(text.casefold().replace("’", "'").split())


def is_ordinal_reply(text: str) -> bool:
    """Whether the full utterance has the form of a numbered choice."""
    return _OFFER_CHOICE.fullmatch(strip_accents(_normalize_reply(text))) is not None


def offer_reply_period(text: str) -> str | None:
    match = _OFFER_PERIOD.fullmatch(strip_accents(_normalize_reply(text)))
    return ("matin" if match["period"] == "matin" else "après-midi") if match else None


def appointment_reference(text: str, *, expecting_reference: bool = False) -> str | None:
    """Read a reference from the caller's words."""
    normalized = strip_accents(_normalize_reply(text))
    match = (_REFERENCE_REPLY.fullmatch(normalized) if expecting_reference else None)
    references = {item.upper() for item in _NAMED_REFERENCE.findall(normalized)}
    if match:
        references.add(match[1].upper())
    return next(iter(references)) if len(references) == 1 else None


@dataclass
class DialogueState:
    """What the agent has gathered so far across the call."""

    call_id: str
    turns: list[Turn] = field(default_factory=list)
    slots: dict[str, Any] = field(default_factory=dict)
    pending_action: Action | None = None
    failed_matches: int = 0
    audio_retries: int = 0
    escalated: bool = False
    outstanding_question: OutstandingQuestion | None = None
    live_offers: tuple[Offer, ...] = ()
    consecutive_soft_hits: int = 0
    confirmation: PendingConfirmation | None = None
    exam_request: str | None = None
    booking_preference: DatePreference | None = None
    closed: bool = False
    existing_appointment: Appointment | None = None

    def record_retry(self, *, audio: bool = False) -> bool:
        """Count a failed turn and return whether the shared retry limit was reached.

        Count one failure per caller turn. The first clarification of a missing
        detail is part of normal dialogue and does not count as a retry.
        """
        if audio:
            self.audio_retries += 1
        else:
            self.failed_matches += 1
        return self.audio_retries + self.failed_matches >= RETRY_TRANSFER_THRESHOLD

    def reset_retries(self) -> None:
        """Clear the shared retry streak when a usable reply advances the call."""
        self.audio_retries = 0
        self.failed_matches = 0

    def record_frustration(self, level: str | None) -> bool:
        """Return whether frustration calls for transfer. Pass None for an unscored turn."""
        if level == "soft":
            self.consecutive_soft_hits += 1
        else:
            self.consecutive_soft_hits = 0
        return level == "hard" or self.consecutive_soft_hits >= SOFT_FRUSTRATION_TRANSFER_THRESHOLD

    def set_offers(self, offers: Iterable[Offer]) -> None:
        """Record the offers in the order they were presented. An empty set clears them."""
        self.live_offers = tuple(offers)
        if self.live_offers:
            self.outstanding_question = OutstandingQuestion.SLOT_CHOICE
        elif self.outstanding_question == OutstandingQuestion.SLOT_CHOICE:
            self.outstanding_question = None

    def resolve_ordinal(self, text: str) -> Offer | None:
        """Resolve a standalone ordinal while the caller is choosing an offer."""
        if self.outstanding_question != OutstandingQuestion.SLOT_CHOICE or not self.live_offers:
            return None
        normalized = strip_accents(_normalize_reply(text))
        match = _OFFER_CHOICE.fullmatch(normalized)
        if match is None:
            return None
        ordinal = match["ordinal"]
        if ordinal in ("dernier", "derniere"):
            number = len(self.live_offers)
        else:
            spoken_number = match["number"] or match["option_number"]
            number = int(spoken_number) if spoken_number else _ORDINALS[ordinal]
        if match["relative"] == "apres":
            number += 1
        elif match["relative"] == "avant":
            number -= 1
        if 1 <= number <= len(self.live_offers):
            return self.live_offers[number - 1]
        return None

    def resolve_offer_period(self, text: str) -> Offer | None:
        if self.outstanding_question is not OutstandingQuestion.SLOT_CHOICE:
            return None
        period = offer_reply_period(text)
        if period is None:
            return None
        start, end = period_bounds(period)
        offers = [offer for offer in self.live_offers if start <= offer.start.hour < end]
        return offers[0] if len(offers) == 1 else None

    def resolve_confirmation(self, text: str) -> bool | None:
        """Read an explicit yes or no to a pending booking operation."""
        if (self.outstanding_question != OutstandingQuestion.CONFIRMATION
                or self.pending_action not in _CONFIRMABLE_ACTIONS):
            return None
        normalized = _normalize_reply(text).rstrip(".!").rstrip()
        if _AFFIRMATIVE.fullmatch(normalized):
            return True
        if self.pending_action is Action.CANCEL and re.fullmatch(r"oui[ ,]+annulez-le", normalized):
            return True
        if _NEGATIVE.fullmatch(normalized) or _WITHDRAWN_YES.fullmatch(normalized):
            return False
        if self.pending_action is Action.CANCEL and _KEEP_APPOINTMENT.fullmatch(normalized):
            return False
        return None

    def expects_side_reply(self, text: str) -> bool:
        """Whether a standalone side answers the pending exam clarification."""
        return (self.outstanding_question is OutstandingQuestion.LATERALITY
                and _SIDE_REPLY.fullmatch(_normalize_reply(text).rstrip(".!").rstrip()) is not None)
