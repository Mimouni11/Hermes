"""Tests for anonymisation — the ones that matter most in this project.

Rule 3 forbids real caller data in a fixture, so every name, number and
address below is invented. That is the right trade and it bounds what these
tests prove: that the scrubber does what it was told, not that the set of
things it was told about is complete.

The hard half is not removal, it is *not* removing. The agent reads out slot
times, durations, an emergency number and appointment dates all day, and a
scrubber that eats those produces a log nobody can read a failure out of.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest

from hermes import pipeline
from hermes.guard import handover
from hermes.infra import logging_utils as lu
from hermes.understand import exam_bot, faq_rag, intent_gate

#: A fixed clock, so "is this year old enough to be a birth year" is stable.
TODAY = datetime.date(2026, 11, 30)

SALT = "test-salt-not-the-real-one"


def _scrub(text: str, **kwargs: object) -> str:
    """The full scrubber at a fixed date."""
    return lu.scrub_dates(lu.scrub(text, **kwargs), today=TODAY)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Removal
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "mon numéro c'est 12 345 678",          # 2-3-3, how Tunisian numbers are written
    "appelez-moi au +216 98 765 432",
    "00216 98 765 432",
    "06 12 34 56 78",                       # the French convention, 2-2-2-2-2
    "mon portable 12345678",                # one unbroken run
    "rappelez au 71 234 567",
])
def test_phone_numbers_are_removed(text: str) -> None:
    """A phone number in any common format is replaced by a placeholder."""
    cleaned = _scrub(text)

    assert "[PHONE]" in cleaned
    assert not any(ch.isdigit() for ch in cleaned)


def test_names_are_removed() -> None:
    """A person's name is replaced by a placeholder."""
    known = ("Mohamed Ben Salah",)

    assert _scrub("c'est au nom de Mohamed Ben Salah", known_names=known) == (
        "c'est au nom de [NAME]"
    )
    # Each part on its own, too — the read-back may use only the surname.
    assert "Salah" not in _scrub("rendez-vous de Salah", known_names=known)
    # And a name announced without us ever having asked for it.
    assert "Karim" not in _scrub("bonjour, je m'appelle Karim Ben Ali")


def test_dates_of_birth_are_removed() -> None:
    """A date of birth is replaced, while an appointment date survives."""
    assert "1985" not in _scrub("je suis né le 12/03/1985")
    assert "1972" not in _scrub("née en 1972")
    assert "[DOB]" in _scrub("date de naissance : 3 mars 1985")

    kept = "jeudi 3 décembre à 08:50, le 2026-12-03"

    assert _scrub(kept) == kept


def test_emails_and_addresses_are_removed() -> None:
    """Emails and street addresses are replaced by placeholders."""
    assert _scrub("mon mail c'est karim.benali@example.com") == (
        "mon mail c'est [EMAIL]"
    )
    assert "Marseille" not in _scrub("j'habite 12 rue de Marseille, Tunis")
    assert "[ADDRESS]" in _scrub("avenue Habib Bourguiba")


def test_social_security_numbers_are_removed() -> None:
    """A social security number is replaced by a placeholder."""
    assert "[SSN]" in _scrub("mon numéro est 185037511600185")
    assert "1850375116001" not in _scrub("sécurité sociale 1 85 03 75 116 001")


# --------------------------------------------------------------------------
# Not removing — the half that decides whether the log is usable
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Le centre n'est pas un service d'urgence. Appelez le SAMU au 190.",
    "Au-delà de 15 minutes de retard, l'examen peut être reporté.",
    "option 1, lundi 30 novembre à 08:00 (IRM 1, 25 min)",
    "Votre référence est LQMC2W.",
    "jeudi 3 décembre à 08:50",
    "Comptez 5 minutes pour une radio, 20 à 50 minutes pour une IRM.",
    "C'est noté pour le 2026-12-03.",
])
def test_the_agents_own_wording_survives(text: str) -> None:
    """An appointment date is not a birth date and a slot time is not a number.

    `2026-12-03` was the one that caught the first implementation out: an
    optional separator let the phone pattern read "2026" as two digit groups,
    so every appointment date in the log became `[PHONE]`.
    """
    assert _scrub(text) == text


def test_the_scrubber_is_quiet_on_the_corpus_and_the_templates() -> None:
    """The measurement behind `scrub_reply`: 82 strings, one false positive.

    That one was the centre's *own* address, from the `adresse` FAQ entry —
    public information the agent reads out, not personal data. It is why the
    reply side is scrubbed for names only.
    """
    try:
        rows = faq_rag.load_faq()
    except OSError:
        pytest.skip("data/raw/faq.csv is not present (it is gitignored)")

    spoken = [
        *(row["answer_fr"] for row in rows),
        *handover.SAFETY_SCRIPTS.values(),
        *pipeline.PENDING_QUESTIONS.values(),
        handover.TRANSFER_CLAUSE,
        handover.DEFAULT_SAFETY_SCRIPT,
        intent_gate.DEFAULT_DECLINE_REPLY,
        exam_bot.SIDE_QUESTION,
        exam_bot.CONTRAST_QUESTION,
        exam_bot.OPEN_QUESTION,
        exam_bot.EXAM_QUESTION,
    ]

    # `scrub_reply` is what the agent's side actually gets, and it must not
    # touch any of it: none of these strings carries a caller's name.
    assert [line for line in spoken if lu.scrub_reply(line) != line] == []

    # The full scrubber is allowed exactly the one known address.
    altered = [line for line in spoken if _scrub(line) != line]
    assert len(altered) <= 1
    assert all("avenue" in line or "rue" in line for line in altered)


# --------------------------------------------------------------------------
# The caller reference
# --------------------------------------------------------------------------

def test_caller_ref_is_stable_and_not_reversible() -> None:
    """The same identifier hashes the same way and does not contain the input."""
    number = "98765432"
    first = lu.caller_ref(number, salt=SALT)

    assert first == lu.caller_ref(number, salt=SALT)
    assert lu.caller_ref("98765433", salt=SALT) != first
    assert number not in first
    assert len(first) == 16


def test_caller_ref_refuses_to_run_without_a_salt() -> None:
    """Tunisian mobile numbers are eight digits: 10**8 candidates.

    An unsalted hash of one, or one salted with a value that ships in the
    repository, is recovered by exhaustive search. A log that looks
    anonymised and is not is worse than a log with an empty caller column,
    because only one of the two misleads the person reading it.
    """
    from dataclasses import replace

    from hermes import config

    original = config.get_settings()
    config.set_settings(replace(original, log_salt=None))
    try:
        with pytest.raises(ValueError, match="salt"):
            lu.caller_ref("98765432")
    finally:
        config.set_settings(original)


def test_a_different_salt_gives_a_different_reference() -> None:
    assert lu.caller_ref("98765432", salt="a") != lu.caller_ref("98765432", salt="b")


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def _turn(transcript: str, reply: str = "") -> lu.TurnRecord:
    return lu.TurnRecord(
        call_id="call-1", turn_index=1, timestamp="2026-11-30T10:00:00",
        transcript=transcript, reply=reply, intent="new_appointment",
        intent_score=0.91, frustration_score=0.01, action="offer_slots",
        escalated=False, escalation_reason=None, snr_db=18.3,
        stage_timings_ms={"intent": 12.5, "agent": 840.0}, backend="piper",
    )


def test_logged_turn_contains_no_raw_transcript(tmp_path: Path) -> None:
    """What reaches the log file is the scrubbed text, never the original.

    Asserted against the file's bytes, not the scrubber's return value. The
    distinction is the point: a call site that forgets to scrub is exactly the
    failure this has to catch, so `log_turn` scrubs again on the way out and
    this test reads what landed.
    """
    target = tmp_path / "calls.jsonl"
    raw = "je m'appelle Karim Ben Ali, mon numéro c'est 12 345 678"

    # Deliberately unscrubbed on the way in.
    lu.log_turn(_turn(raw, reply="Je vous propose jeudi 3 décembre à 08:50."), target)

    written = target.read_text(encoding="utf-8")

    assert "Karim" not in written
    assert "12 345 678" not in written
    assert "[NAME]" in written and "[PHONE]" in written
    # The agent's own words are untouched, so a failure stays readable.
    assert "jeudi 3 décembre à 08:50" in written


def test_log_lines_are_valid_jsonl(tmp_path: Path) -> None:
    """Every written line parses as a standalone JSON object."""
    target = tmp_path / "calls.jsonl"
    lu.log_turn(_turn("bonjour"), target)
    lu.log_turn(_turn("une IRM du genou"), target)
    lu.log_call(lu.CallRecord(
        call_id="call-1", caller_ref=lu.caller_ref("98765432", salt=SALT),
        started_at="2026-11-30T10:00:00", ended_at="2026-11-30T10:03:00",
        turns=2, outcome="booked", escalated=False, escalation_reason=None,
        appointment_id="LQMC2W",
    ), target)

    lines = target.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 3
    kinds = [json.loads(line)["kind"] for line in lines]
    assert kinds == ["turn", "turn", "call"]


def test_records_round_trip_through_the_file(tmp_path: Path) -> None:
    target = tmp_path / "calls.jsonl"
    lu.log_turn(_turn("une IRM du genou droit"), target)
    lu.log_call(lu.CallRecord(
        call_id="call-1", caller_ref="", started_at="a", ended_at="b",
        turns=1, outcome="booked", escalated=False, escalation_reason=None,
        appointment_id=None,
    ), target)

    turns = lu.read_turns(target)
    calls = lu.read_calls(target)

    assert len(turns) == 1 and len(calls) == 1
    assert turns[0].stage_timings_ms == {"intent": 12.5, "agent": 840.0}
    assert turns[0].transcript == "une IRM du genou droit"
    assert calls[0].outcome == "booked"


def test_a_truncated_last_line_does_not_lose_the_rest(tmp_path: Path) -> None:
    """A log is append-only, and a crash mid-write truncates one line."""
    target = tmp_path / "calls.jsonl"
    lu.log_turn(_turn("bonjour"), target)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write('{"kind": "turn", "call_id": "call-1"')

    assert len(lu.read_turns(target)) == 1


def test_an_unwritable_path_does_not_raise(tmp_path: Path) -> None:
    """Logging must not be able to end a call.

    A full disk or a read-only mount is an operational problem, and none of
    them is a reason to stop talking to a caller mid-booking.
    """
    blocked = tmp_path / "a-file"
    blocked.write_text("not a directory", encoding="utf-8")

    lu.log_turn(_turn("bonjour"), blocked / "calls.jsonl")


def test_log_event_takes_no_free_text(tmp_path: Path) -> None:
    """Which is why it needs no scrubbing and can be called from anywhere."""
    target = tmp_path / "calls.jsonl"
    lu._append("event", {"call_id": "call-1", "event": "llm_timeout",
                         "payload": {"budget_s": 2.0}}, target)

    record = json.loads(target.read_text(encoding="utf-8").strip())

    assert record["kind"] == "event" and record["event"] == "llm_timeout"


def test_new_call_id_is_unique() -> None:
    assert lu.new_call_id() != lu.new_call_id()
