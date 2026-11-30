"""Call logs that are useful for the report but hold no personal data.

Writes one JSONL record per turn and one summary per call: timings per stage,
intent, scores, action taken, escalation reason, backend used. Before anything
is written, the text goes through a scrubber that removes names, phone numbers,
dates of birth, social security numbers, emails and addresses, and the caller is
identified only by a salted hash.

This is a school project on real-sounding medical calls, so the rule is simple:
nothing identifiable reaches disk, and the audio clips are gitignored.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

#: A name the caller announces rather than one we already hold. The frame is
#: the detector, so `frame` is kept and everything after it is replaced.
_NAME_ANNOUNCED = re.compile(
    r"(?P<frame>\b(?:je m'appelle|mon nom est|mon nom c'est|au nom de |"
    r"monsieur |madame |mademoiselle |m\. |mme |mlle )\s*)"
    r"[^,;.!?\n]*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TurnRecord:
    """One logged turn, already anonymised."""

    call_id: str
    turn_index: int
    timestamp: str
    transcript: str
    reply: str
    intent: str | None
    intent_score: float | None
    frustration_score: float | None
    action: str | None
    escalated: bool
    escalation_reason: str | None
    snr_db: float | None
    stage_timings_ms: dict[str, float]
    backend: str | None


@dataclass(frozen=True)
class CallRecord:
    """The summary written when a call ends."""

    call_id: str
    caller_ref: str
    started_at: str
    ended_at: str
    turns: int
    outcome: str
    escalated: bool
    escalation_reason: str | None
    appointment_id: str | None


def get_logger(name: str = "hermes") -> logging.Logger:
    """Return the configured logger, set up on first call."""
    ...


def setup_logging(level: int = logging.INFO, log_file: str | Path | None = None) -> None:
    """Configure console and file handlers for the whole package."""
    ...


# --------------------------------------------------------------------------
# Anonymisation
# --------------------------------------------------------------------------

#: An email address. Deliberately the first substitution: an address can
#: contain digits and dots that the phone pattern would otherwise eat half of,
#: leaving `[PHONE]@gmail.com` behind.
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")

#: A social security number before a phone number, because both are runs of
#: digits and this one is longer. The French NIR is 13 digits plus a two-digit
#: key; the Tunisian CNSS identifier is 8 to 12. Anything from 11 digits up is
#: not a phone number in either country.
_SSN = re.compile(
    r"\b(?:[12][\s.-]?\d{2}[\s.-]?\d{2}[\s.-]?\d{2,3}[\s.-]?\d{2,3}[\s.-]?\d{2,3}"
    r"|\d{11,15})\b"
)

#: A phone number. Eight digits is the Tunisian length, ten the French one,
#: and both are commonly spoken and written in two- or three-digit groups.
#:
#: What this must *not* eat is the reason it is shaped this way rather than
#: "a run of digits": `190` in the emergency script, `15 minutes` in the
#: lateness answer, `08:00` in every slot the agent reads out, `2026-12-03`,
#: and `EX035`. All of those are shorter than eight digits or carry a
#: separator this pattern does not accept.
#: The separator is **required** inside every grouped alternative, and that is
#: the whole reason this pattern is safe. An optional separator let `\d{2}\d{2}`
#: read "2026" as two groups, so `2026-12-03` matched as an eight-digit number
#: and every appointment date in the log became `[PHONE]`. Requiring a
#: separator means a four-digit year cannot start a group.
_PHONE = re.compile(
    r"(?<!\d)"
    r"(?:(?:\+|00)\s?216[\s.-]?)?"
    r"(?:"
    r"\d{2}[\s.-]\d{3}[\s.-]\d{3}"        # 2-3-3, how Tunisian numbers are written
    r"|\d{2}(?:[\s.-]\d{2}){3,4}"         # 2-2-2-2(-2), the French convention
    r"|\d{3}[\s.-]\d{3}[\s.-]\d{2,4}"     # 3-3-2 and 3-3-4
    r"|\d{8}|\d{10}"                      # written as one unbroken run
    r")"
    r"(?!\d)"
)

#: A street address. Tunisian and French addresses both lead with an optional
#: number and then a thoroughfare word, which is the only reliable anchor —
#: the name that follows can be anything.
_ADDRESS = re.compile(
    r"\b(?:\d{1,4}\s+)?"
    r"(?:rue|avenue|av\.|boulevard|bd\.?|impasse|route|place|cité|cite|"
    r"résidence|residence|lotissement|immeuble)\b"
    r"[^,;.!?\n]*",
    re.IGNORECASE,
)

#: A date of birth announced as one. The frame is the signal, so whatever
#: follows it goes, in any format.
_DOB_FRAME = re.compile(
    r"\b(?:né|nee|née|ne)\s+(?:le|en)\s+[^,;.!?\n]*"
    r"|\bdate\s+de\s+naissance\s*:?\s*[^,;.!?\n]*",
    re.IGNORECASE,
)

#: A numeric date with a four-digit year, in the slash and dot formats a
#: caller uses for a birth date and never for an appointment.
_DOB_NUMERIC = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")

#: A bare four-digit year. Only replaced when it is old enough to be a birth
#: year — see :func:`scrub_dates`.
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")

#: How far back a year has to be before it is treated as a birth date rather
#: than an appointment. One full year of slack, because a call in December can
#: legitimately book into January.
_DOB_YEARS_BACK = 2


def scrub(text: str, *, known_names: Iterable[str] = ()) -> str:
    """Replace personal data in free text with placeholder tags.

    Order matters and is not arbitrary. Emails go first, or the phone pattern
    eats the digits inside one. Social security numbers go before phone
    numbers, because both are runs of digits and the longer shape has to win.
    Names go last, so a name sitting inside an address has already gone with
    the address.
    """
    cleaned = _EMAIL.sub("[EMAIL]", text or "")
    cleaned = _ADDRESS.sub("[ADDRESS]", cleaned)
    cleaned = scrub_dates(cleaned)
    cleaned = _SSN.sub("[SSN]", cleaned)
    cleaned = scrub_phone(cleaned)
    return scrub_names(cleaned, known=known_names)


def scrub_reply(text: str, *, known_names: Iterable[str] = ()) -> str:
    """Scrub what the *agent* said, which needs less than what the caller said.

    Measured. Sweeping the full scrubber over the FAQ corpus and every
    template the agent can speak — 82 strings — produced exactly one false
    positive, and it was the centre's own address:

        Le centre se trouve au 12 avenue de la Liberté, Tunis …
        Le centre se trouve au [ADDRESS], Tunis …

    That is public information the agent reads out, not personal data, and
    redacting it makes the log worse for no privacy gain.

    The asymmetry is structural rather than a special case. Every reply a
    caller hears is built by Python from the corpus or a template, so the only
    personal data that can appear in one is the patient's name in the
    read-back — and that is a value the system holds, so it is removed by
    exact match. A caller, by contrast, can say anything, so their side gets
    everything.
    """
    return scrub_names(text, known=known_names)


def scrub_phone(text: str) -> str:
    """Replace phone numbers with ``[PHONE]``."""
    return _PHONE.sub("[PHONE]", text or "")


def scrub_names(text: str, *, known: Iterable[str] = ()) -> str:
    """Replace person names with ``[NAME]``.

    Two mechanisms, and neither is a gazetteer.

    **Known values.** Since WP6 the system holds the name: the caller gives
    it, `DialogueState.resolve_patient_name` reads it, and it is stored on
    `state.patient_name`. Redacting a string you already have is not a
    detection problem, so this is exact-value replacement — the whole name and
    each of its parts, case-insensitively.

    **Announcement frames.** A caller can say their name without being asked.
    "Je m'appelle X", "au nom de X", "Monsieur X" announce a name
    structurally, so the frame is the detector and whatever follows it goes.

    Open-ended detection is deliberately absent. In French it means a
    gazetteer or an NER model: the first misses Tunisian names, and both flag
    `Genou` and `Thorax`. A detector can be added as a later pass; it is not
    what makes the log safe.
    """
    cleaned = text or ""
    parts = sorted(
        {
            fragment
            for name in known
            for fragment in [(name or "").strip(), *(name or "").split()]
            if len(fragment) > 1
        },
        key=len,
        reverse=True,
    )
    for fragment in parts:
        cleaned = re.sub(rf"\b{re.escape(fragment)}\b", "[NAME]", cleaned, flags=re.IGNORECASE)
    return _NAME_ANNOUNCED.sub(
        lambda m: f"{m.group('frame')}[NAME]", cleaned
    )


def scrub_dates(text: str, *, today: date | None = None) -> str:
    """Replace dates of birth with ``[DOB]``, leaving appointment dates alone.

    A birth date and an appointment date are the same thing on the page. What
    separates them is *when*: an appointment is inside the booking horizon,
    days ahead; a birth date is decades behind. So the year decides, with two
    years of slack so a December call booking into January is never touched.

    `docs/WP7.md` Decision 6 said to reuse `book/dates.py` rather than write a
    second parser. That did not survive contact: `dates._DATE` recognises the
    forms a caller uses for an *appointment* — ISO, "demain", a weekday, "3
    décembre" — and has no slash format and no "né le" at all. The rule from
    that decision carries over; the parser does not.
    """
    reference = today or date.today()
    cutoff = reference.year - _DOB_YEARS_BACK
    cleaned = _DOB_FRAME.sub("[DOB]", text or "")

    def numeric(match: re.Match[str]) -> str:
        return "[DOB]" if int(match.group(3)) <= cutoff else match.group(0)

    cleaned = _DOB_NUMERIC.sub(numeric, cleaned)

    def year(match: re.Match[str]) -> str:
        return "[DOB]" if int(match.group(1)) <= cutoff else match.group(0)

    return _YEAR.sub(year, cleaned)


def caller_ref(identifier: str, salt: str | None = None) -> str:
    """Return the salted, truncated hash that stands in for a caller.

    Raises without a salt rather than falling back to a default. Tunisian
    mobile numbers are eight digits: an unsalted SHA-256 of one is recovered
    by exhausting 10**8 candidates, and so is one salted with a value that
    ships in the repository. A log that looks anonymised and is not is worse
    than a log with an empty caller column, because only one of the two
    misleads the person reading it.

    Truncated to 16 hex characters, which is 64 bits — ample to tell two
    callers apart in a corpus of a few hundred calls, and not a figure anyone
    should be reversing anything from.
    """
    from hermes.config import get_settings

    key = salt or get_settings().log_salt
    if not key:
        raise ValueError(
            "caller_ref needs a salt: set LOG_SALT in .env. There is no "
            "default on purpose — see the docstring."
        )
    material = f"{key}:{(identifier or '').strip()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def new_call_id() -> str:
    """Return a fresh call id."""
    ...


def log_turn(record: TurnRecord, path: str | Path | None = None) -> None:
    """Append one scrubbed turn to the JSONL call log."""
    ...


def log_call(record: CallRecord, path: str | Path | None = None) -> None:
    """Append one call summary to the JSONL call log."""
    ...


def log_event(call_id: str, event: str, payload: dict[str, Any] | None = None) -> None:
    """Record a one-off event: a backend failure, a cache miss, a retry."""
    ...


# --------------------------------------------------------------------------
# Reading back
# --------------------------------------------------------------------------

def read_turns(path: str | Path | None = None) -> list[TurnRecord]:
    """Load the logged turns, for the evaluation notebooks."""
    ...


def read_calls(path: str | Path | None = None) -> list[CallRecord]:
    """Load the logged call summaries, for the evaluation notebooks."""
    ...
