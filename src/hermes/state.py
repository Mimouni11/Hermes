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
    #: Asked once a slot is held, before the booking is read back. Without it
    #: an appointment carried no patient at all: `patient_alias` was the
    #: call's own uuid4, so the only key to the record was six characters
    #: spoken aloud once, and nobody — caller or centre — could find it again.
    PATIENT_NAME = "patient_name"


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
    r"(?:(?:d['’]accord|ok|bon|oui|parfait)[, ]+)?"
    # A discourse filler between the opener and the choice. "bon, alors le
    # deuxième créneau" was rejected outright by the `alors`, and the miss
    # cost two things at once: the choice was re-read as a fresh search back
    # to the default day, and the turn stopped counting as an answer to the
    # pending question, so the frustration model scored it and apologised.
    r"(?:(?:alors|donc|du coup|ben|eh bien|dans ce cas|finalement)[, ]+)?"
    r"(?:(?:je vais prendre|je prends|je prendrai) )?"
    r"(?:(?:celui|celle)(?: qui est)? (?:juste )?(?P<relative>avant|apres) )?"
    r"(?:(?:le|la) )?"
    r"(?P<ordinal>" + "|".join(_ORDINALS) + r"|derniere?|(?P<number>[1-9][0-9]?)(?:er|re|e|eme)"
    r"|(?:l')?option (?P<option_number>[1-9][0-9]?))"
    r"(?: creneau| option)?(?:,? alors| me va| ira| s['’]il vous plait)?[.!]?"
)
#: An unambiguous spoken agreement to the operation just read back.
#:
#: A closed list, matched with `fullmatch`, and it stays that way: the next
#: step books, reschedules or cancels, and this is the caller's one chance to
#: stop it. A conditional or hedged yes — "Oui, si c'est plutôt vendredi",
#: "oui mais plutôt jeudi" — has to fall through to "oui ou non ?" rather
#: than be read as consent, which is why the model's `confirmation` slot is
#: *not* wired in as a fallback here the way its `laterality` slot is. A
#: wrong side is re-resolved through the catalogue on the next turn; a wrong
#: booking is an appointment the caller never agreed to.
#:
#: The optional closing phrase is the fix. "Vous confirmez ?" is a question
#: with a verb in it, and the natural French answer repeats the verb, so the
#: bare-yes list missed the commonest replies and asked again as if the
#: caller had said nothing:
#:
#:     oui                        -> True
#:     oui je confirme            -> None
#:     oui c'est bon, je confirme -> None
_AGREEMENT = r"oui(?:[ ,]+oui)*|d'accord|c'est bon|parfait|voil[àa]"
#: Accents are case-folded but not stripped by `_normalize_reply`, and the
#: call tab is typed as often as it is spoken, so every accented word is
#: written to accept its bare spelling too.
_CONFIRM_CLOSER = (
    r"je (?:confirme|valide)|c'est (?:parfait|bon|[çc]a)|voil[àa]|merci"
    r"|d'accord|allez-y|[çc]a me va|on fait comme [çc]a"
    r"|vous pouvez (?:valider|confirmer|r[ée]server)"
)
_AFFIRMATIVE = re.compile(
    rf"(?:(?:{_AGREEMENT})(?:[ ,]+(?:{_CONFIRM_CLOSER})){{0,2}}|(?:{_CONFIRM_CLOSER}))"
)
_OFFER_PERIOD = re.compile(r"(?:celui|celle|le creneau) (?:du |de l')(?P<period>matin|apres[- ]midi)[.!]?")
_NEGATIVE = re.compile(r"non(?: merci)?")
_WITHDRAWN_YES = re.compile(r"oui[ ,.?!;…]+(?:enfin|pardon) non(?:[ ,;:].*)?")
_KEEP_APPOINTMENT = re.compile(r"(?:non(?: attendez)?[ ,]+)?(?:finalement )?je (?:le|la) garde")
_SIDE_REPLY = re.compile(r"(?:(?:le|la|c[oô]t[ée]|[àa]) )?(?:droit[e]?|gauche|bilat[ée]ral[e]?)")
#: The frame around a spoken name — "c'est au nom de X", "alors, X" — removed
#: so the alias stored in the agenda is the name and nothing else.
_NAME_FRAME = re.compile(
    r"^(?:(?:euh|alors|bon|oui|ben|eh bien)[\s,]+)*"
    r"(?:(?:c'?est|ça sera|ce sera|je suis|mon nom est|mon nom c'?est)[\s,]+)?"
    r"(?:(?:au|le|du)\s+nom\s+(?:de\s+|d'?)?)?"
    r"(?:(?:pour|de)\s+)?",
    re.IGNORECASE,
)
_NAME_TITLE = re.compile(
    r"^(?:m\.|mr|monsieur|mme|madame|mlle|mademoiselle|dr|docteur)[\s.]+",
    re.IGNORECASE,
)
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
    #: The patient the appointment is booked under. Kept out of `slots` on
    #: purpose: `slots` is handed to the model as `known_slots` on every
    #: later turn, and a name is not a field the model has any business
    #: proposing. It still reaches the provider once, inside the read-back
    #: this call already spoke — see `booking.read_back`.
    patient_name: str | None = None
    #: Whatever the telephony front-end knows about who is calling, usually a
    #: number. Never written to disk: `log_call` stores
    #: `logging_utils.caller_ref()` of it, a salted hash.
    #:
    #: `start_call` accepted a `caller_id` argument and dropped it on the
    #: floor, which is why `patient_alias` was a per-call uuid4 and no
    #: appointment could be found by its caller. The parameter was never the
    #: problem; there was nowhere to put the value.
    caller_id: str | None = None
    #: ISO timestamp, for the call summary's duration.
    started_at: str = ""
    #: Why the call ended, set by `pipeline.end_call` and written with the
    #: summary. Held rather than logged on the spot because `end_call` runs
    #: *before* the final turn is appended — a transfer releases its hold and
    #: then speaks — so a summary written there counts zero turns and lands
    #: above the turn it summarises.
    outcome: str | None = None
    #: Whether the one-per-call summary has been written.
    summary_logged: bool = False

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

    def resolve_patient_name(self, text: str) -> str | None:
        """Read the name the appointment should be booked under.

        Only runs while the name is the outstanding question, which is what
        lets it be generous: the agent has just asked "C'est à quel nom ?",
        so the answer is a name unless it is obviously not one.

        What it strips is the frame, not the name: "c'est au nom de Ben
        Salah", "au nom de Mme Dupont", "Jean Dupont". What it refuses is an
        empty answer, something that is all digits, or something long enough
        to be a sentence rather than a name — those go back as a re-ask
        rather than into the agenda under a nonsense alias.
        """
        if self.outstanding_question is not OutstandingQuestion.PATIENT_NAME:
            return None
        candidate = _NAME_FRAME.sub("", " ".join((text or "").split())).strip(" .,!?;:")
        candidate = _NAME_TITLE.sub("", candidate).strip(" .,!?;:")
        if not candidate or len(candidate) > 60:
            return None
        if not any(ch.isalpha() for ch in candidate):
            return None
        if len(candidate.split()) > 5:
            return None
        return " ".join(part.capitalize() if part.islower() else part
                        for part in candidate.split())

    def expects_side_reply(self, text: str) -> bool:
        """Whether the caller's turn answers the pending side question.

        Two readers in order: `_SIDE_REPLY` for a bare side ("le droit",
        "à gauche"), then `exam_bot.laterality_in`, which reads a side out of
        a sentence.

        The second one is not a refinement, it is the common case. "euh... le
        droit je crois" is an ordinary answer to "droit ou gauche ?" and the
        bare-side `fullmatch` rejected it, so the agent asked the same
        question again, scored the repetition as frustration, and transferred
        a caller who had answered correctly the first time.

        The loose reader is safe here because this only runs while a side
        question is outstanding: the agent has just asked which side, so a
        turn that names one is answering it.
        """
        if self.outstanding_question is not OutstandingQuestion.LATERALITY:
            return False
        normalized = _normalize_reply(text).rstrip(".!").rstrip()
        if _SIDE_REPLY.fullmatch(normalized) is not None:
            return True
        from hermes.understand import exam_bot

        return exam_bot.laterality_in(text) is not None
