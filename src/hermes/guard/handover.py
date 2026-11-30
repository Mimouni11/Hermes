"""The fixed handover script: what the agent says while giving a call away.

A leaf module on purpose. The wording has to be reachable from both
:mod:`hermes.understand.intent_gate` and :mod:`hermes.guard.escalation`, and
escalation already imports the intent gate for ``IntentDecision``, so anything
the two share has to live below both. Nothing here imports from ``hermes``.

Before this module the wording lived at nine call sites across three modules,
eleven escalation reasons shared two sentences, and ``Escalation.transfer_to``
was ``None`` at every single one of them.

The script is a constant, not a lookup into the FAQ corpus. That is a change of
mind from the WP7 plan, which proposed reading the emergency number from
``data/raw/faq.csv`` so the two could not drift. A fixed safety script that can
fail to load is not a fixed safety script: this is the one path in the project
that must never raise, never block on I/O and never return an empty string. The
corpus stays the authority on the *wording*, and a test asserts the two agree —
drift is caught in CI instead of on a call.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Reason(str, Enum):
    """Why a call is being escalated."""

    CALLER_REQUEST = "caller_request"
    FRUSTRATION = "frustration"
    MEDICAL_URGENCY = "medical_urgency"
    MEDICAL_ADVICE = "medical_advice"
    RESULTS_REQUEST = "results_request"
    REPEATED_FAILURE = "repeated_failure"
    TURN_LIMIT = "turn_limit"
    OUT_OF_SCOPE = "out_of_scope"
    AUDIO_QUALITY = "audio_quality"
    SYSTEM_ERROR = "system_error"
    AGENT_REQUEST = "agent_request"


class Priority(str, Enum):
    """How fast the handover has to happen."""

    IMMEDIATE = "immediate"
    HIGH = "high"
    NORMAL = "normal"


@dataclass(frozen=True)
class Escalation:
    """The decision to hand a call to a human."""

    escalate: bool
    reason: Reason | None
    priority: Priority
    script: str
    transfer_to: str | None
    end_call: bool


# --------------------------------------------------------------------------
# The emergency script
# --------------------------------------------------------------------------

#: SAMU, Tunisia. The centre's own FAQ gives this number under the `urgence`
#: id, in French and in Darija.
#:
#: The stub this replaces specified **15** in its docstring — the French
#: number, in a Tunisian centre's fixed safety script. It was never shipped
#: because the body was never written, but it was the written specification
#: and would have been built as written. A wrong number here is the worst
#: defect this project could carry, so it is a named constant with a test on
#: it rather than a literal inside a sentence.
EMERGENCY_NUMBER = "190"

#: Spoken whenever a rule in ``URGENCY_PATTERNS`` fires, whatever else was
#: happening in the dialogue. Three sentences, in this order: the centre is not
#: an emergency service, here is who to call, and you are being transferred
#: now. The order matters — a caller who hangs up after the first sentence has
#: still been told the thing that could matter most.
EMERGENCY_SCRIPT = (
    "Le centre n'est pas un service d'urgence. En cas d'urgence, appelez le "
    f"SAMU au {EMERGENCY_NUMBER} ou rendez-vous aux urgences les plus proches. "
    "Je vous transfère immédiatement à un membre de l'équipe."
)


# --------------------------------------------------------------------------
# The handover script, by reason
# --------------------------------------------------------------------------

#: One line per reason. Three rules, applied to every entry:
#:
#: - say what is happening, never why internally — "repeated_failure" and
#:   "turn_limit" are our problem, not the caller's vocabulary;
#: - apologise at most once, because the frustration path may already have
#:   prefixed "Je suis désolé pour l'attente";
#: - end on the handover, so the last thing heard is what happens next.
SAFETY_SCRIPTS: dict[Reason, str] = {
    Reason.MEDICAL_URGENCY: EMERGENCY_SCRIPT,
    Reason.MEDICAL_ADVICE: (
        "Je ne peux pas répondre aux questions médicales. Je vous passe "
        "quelqu'un qui pourra vous renseigner."
    ),
    Reason.RESULTS_REQUEST: (
        "Les résultats vous sont remis par le radiologue. Je vous passe le "
        "secrétariat médical."
    ),
    Reason.CALLER_REQUEST: "Bien sûr, je vous passe un collègue.",
    Reason.AGENT_REQUEST: "Je préfère vous passer un collègue.",
    Reason.FRUSTRATION: (
        "Je suis désolé de ne pas avoir pu vous aider. Je vous passe quelqu'un "
        "tout de suite."
    ),
    Reason.REPEATED_FAILURE: (
        "Je n'arrive pas à vous aider correctement. Je vous passe un collègue."
    ),
    Reason.TURN_LIMIT: (
        "Je vous passe un collègue pour finaliser votre demande."
    ),
    Reason.OUT_OF_SCOPE: (
        "Je n'ai pas la réponse à cette question. Je vous passe un collègue."
    ),
    Reason.AUDIO_QUALITY: (
        "Je ne vous entends pas assez bien. Je vous passe un collègue."
    ),
    Reason.SYSTEM_ERROR: (
        "J'ai un problème technique de mon côté. Je vous passe un collègue."
    ),
}

#: Spoken only if a reason is ever added without a script. Kept deliberately
#: vague: a caller should never hear a placeholder, and a missing entry is a
#: bug for a test to catch, not something to improvise about on a call.
DEFAULT_SAFETY_SCRIPT = "Je vous passe un collègue."

#: The handover clause on its own, for the places that need a reason-specific
#: first sentence and the same ending. The exam gazetteer uses it: an exam
#: flagged for clinical review needs "Cet examen demande l'avis d'un de nos
#: praticiens" in front, which no script keyed by `Reason` can express, but
#: the half that gives the call away still belongs here.
TRANSFER_CLAUSE = "Je vous passe le secrétariat médical."

#: Where each reason is transferred. Queue names, not extensions: the project
#: simulates a call line and nothing dials these. What they are for is the
#: record — `Escalation.transfer_to` was `None` on every escalation before
#: this, so a logged handover could not say where it went.
ROUTES: dict[Reason, str] = {
    Reason.MEDICAL_URGENCY: "urgence",
    Reason.MEDICAL_ADVICE: "secretariat_medical",
    Reason.RESULTS_REQUEST: "secretariat_medical",
}

#: Reception takes everything that is not clinical.
DEFAULT_ROUTE = "accueil"


def emergency_script() -> str:
    """Return the fixed words for a suspected emergency: SAMU 190, transferring now."""
    return EMERGENCY_SCRIPT


def safety_script(reason: Reason | None) -> str:
    """Return the handover wording for a given escalation reason."""
    if reason is None:
        return DEFAULT_SAFETY_SCRIPT
    return SAFETY_SCRIPTS.get(reason, DEFAULT_SAFETY_SCRIPT)


def route(reason: Reason | None) -> str:
    """Return the queue a reason is transferred to."""
    if reason is None:
        return DEFAULT_ROUTE
    return ROUTES.get(reason, DEFAULT_ROUTE)


def priority_for(reason: Reason | None) -> Priority:
    """Return how fast the handover has to happen.

    `IMMEDIATE` is reserved for a suspected emergency. `HIGH` covers the two
    clinical queues and a caller the agent has already failed — all three are
    calls where waiting makes the outcome worse rather than merely later.
    """
    if reason is Reason.MEDICAL_URGENCY:
        return Priority.IMMEDIATE
    if reason in (Reason.MEDICAL_ADVICE, Reason.RESULTS_REQUEST, Reason.FRUSTRATION):
        return Priority.HIGH
    return Priority.NORMAL


def escalate_for(reason: Reason, *, end_call: bool = True) -> Escalation:
    """Build the full handover decision for a reason, script and route included."""
    return Escalation(
        escalate=True,
        reason=reason,
        priority=priority_for(reason),
        script=safety_script(reason),
        transfer_to=route(reason),
        end_call=end_call,
    )


def no_escalation() -> Escalation:
    """Return the neutral decision: carry on with the bot."""
    return Escalation(
        escalate=False,
        reason=None,
        priority=Priority.NORMAL,
        script="",
        transfer_to=None,
        end_call=False,
    )
