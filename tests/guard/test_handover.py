"""The fixed handover script: one source for every word spoken while transferring."""

from __future__ import annotations

import pytest

from hermes.guard import escalation, handover
from hermes.guard.handover import Priority, Reason
from hermes.understand import faq_rag, intent_gate


# --------------------------------------------------------------------------
# Every reason is covered
# --------------------------------------------------------------------------

@pytest.mark.parametrize("reason", list(Reason))
def test_every_reason_has_its_own_script(reason: Reason) -> None:
    """Eleven reasons used to share two sentences.

    Nine of them spoke the same generic "Je vous passe un collègue", which
    told the caller nothing about why the call was moving or to whom.
    """
    script = handover.safety_script(reason)

    assert script
    assert script is not handover.DEFAULT_SAFETY_SCRIPT
    assert script != handover.DEFAULT_SAFETY_SCRIPT


def test_no_two_reasons_share_a_script() -> None:
    scripts = [handover.safety_script(reason) for reason in Reason]

    assert len(set(scripts)) == len(scripts)


@pytest.mark.parametrize("reason", list(Reason))
def test_no_script_names_its_internal_reason(reason: Reason) -> None:
    """`repeated_failure` and `turn_limit` are our vocabulary, not the caller's."""
    script = handover.safety_script(reason).casefold()

    assert reason.value not in script
    for word in ("escalation", "intent", "fallback", "timeout", "error", "none"):
        assert word not in script


@pytest.mark.parametrize("reason", list(Reason))
def test_every_reason_routes_somewhere(reason: Reason) -> None:
    """`Escalation.transfer_to` was None on every escalation before WP7."""
    assert handover.route(reason)


def test_clinical_reasons_route_away_from_reception() -> None:
    assert handover.route(Reason.MEDICAL_URGENCY) == "urgence"
    assert handover.route(Reason.MEDICAL_ADVICE) == "secretariat_medical"
    assert handover.route(Reason.RESULTS_REQUEST) == "secretariat_medical"
    assert handover.route(Reason.CALLER_REQUEST) == handover.DEFAULT_ROUTE


# --------------------------------------------------------------------------
# The emergency script
# --------------------------------------------------------------------------

def test_the_emergency_script_gives_the_tunisian_number() -> None:
    """The stub specified 15 — the French number — in a Tunisian call line.

    `escalation.emergency_script()`'s docstring read "call 15, transferring
    now". It was never shipped, because the body was never written, but it was
    the written specification and would have been built as written. A wrong
    number in the one piece of wording that is not allowed to vary is the
    worst defect this project could carry, so it gets its own test.
    """
    script = handover.emergency_script()

    assert handover.EMERGENCY_NUMBER == "190"
    assert "190" in script
    assert "15" not in script.replace("15 minutes", "")


def test_the_emergency_script_says_the_centre_is_not_an_emergency_service() -> None:
    script = handover.emergency_script().casefold()

    assert "n'est pas un service d'urgence" in script
    assert "samu" in script


def test_the_emergency_number_matches_the_centre_s_own_faq() -> None:
    """The corpus is the authority on the wording; the constant is the runtime.

    The WP7 plan proposed reading the number out of the FAQ at call time so
    the two could not drift. That was the wrong trade — a fixed safety script
    that can fail to load is not a fixed safety script — so the number is a
    constant and this test is the drift guard instead.
    """
    try:
        rows = faq_rag.load_faq()
    except OSError:
        pytest.skip("data/raw/faq.csv is not present (it is gitignored)")
    urgence = [row for row in rows if row.get("faq_id") == "urgence"]
    if not urgence:
        pytest.skip("the FAQ corpus has no `urgence` row")

    assert handover.EMERGENCY_NUMBER in urgence[0]["answer_fr"]


# --------------------------------------------------------------------------
# Priority and the assembled decision
# --------------------------------------------------------------------------

def test_only_a_suspected_emergency_is_immediate() -> None:
    immediate = [r for r in Reason if handover.priority_for(r) is Priority.IMMEDIATE]

    assert immediate == [Reason.MEDICAL_URGENCY]


def test_high_priority_is_actually_used() -> None:
    """`Priority.HIGH` existed and nothing ever returned it."""
    high = {r for r in Reason if handover.priority_for(r) is Priority.HIGH}

    assert high == {Reason.MEDICAL_ADVICE, Reason.RESULTS_REQUEST, Reason.FRUSTRATION}


@pytest.mark.parametrize("reason", list(Reason))
def test_escalate_for_assembles_a_complete_decision(reason: Reason) -> None:
    decided = handover.escalate_for(reason)

    assert decided.escalate and decided.end_call
    assert decided.reason is reason
    assert decided.script == handover.safety_script(reason)
    assert decided.transfer_to == handover.route(reason)
    assert decided.priority is handover.priority_for(reason)


def test_no_escalation_is_neutral() -> None:
    carry_on = handover.no_escalation()

    assert not carry_on.escalate and not carry_on.end_call
    assert carry_on.reason is None and carry_on.transfer_to is None
    assert carry_on.script == ""


# --------------------------------------------------------------------------
# One source, re-exported
# --------------------------------------------------------------------------

def test_escalation_re_exports_the_types_it_used_to_define() -> None:
    """Callers import `escalation`; the types moved below it to break a cycle."""
    assert escalation.Reason is handover.Reason
    assert escalation.Priority is handover.Priority
    assert escalation.Escalation is handover.Escalation
    assert escalation.safety_script is handover.safety_script


def test_the_intent_gate_does_not_keep_its_own_copy_of_the_wording() -> None:
    """`TRANSFER_REPLIES` is derived, so the words cannot drift from the script."""
    for intent, reason in intent_gate.TRANSFER_REASONS.items():
        assert intent_gate.TRANSFER_REPLIES[intent] == handover.safety_script(reason)
    assert intent_gate.DEFAULT_TRANSFER_REPLY == handover.DEFAULT_SAFETY_SCRIPT
