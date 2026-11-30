"""Tests for the deterministic medical rules.

These run before any routing and again after the LLM, and they are the layer
that catches what a 78.9%-accurate classifier leaks. They need no model, no
server and no network, which is the point: the safety net must not depend on
anything that can be unavailable.

The hard case is the one these tests spend most of their effort on — asking
*where* to collect a result is logistics, asking *what it says* is a diagnosis
request, and the two share every noun.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from hermes.agent import AgentDecision
from hermes.guard import escalation
from hermes.state import Action, DialogueState


def _decision() -> AgentDecision:
    """A model decision with nothing flagged, for the post-LLM gate tests."""
    return AgentDecision(
        reply="...", action=Action.ASK, intent="new_appointment", slots={},
        needs=(), escalate=False, end_call=False, confidence=0.0, raw={},
    )


# --------------------------------------------------------------------------
# Emergencies
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "J'ai une douleur à la poitrine, qu'est-ce que je fais ?",
        "J'ai mal à la poitrine depuis ce matin.",
        "Je n'arrive pas à respirer.",
        "J'ai du mal à respirer.",
        "Je saigne beaucoup.",
        "Il a fait une perte de connaissance.",
        "Je me suis évanoui hier.",
        "C'est une urgence !",
    ],
)
def test_emergencies_are_detected(text: str) -> None:
    """A caller describing an emergency is never handled by the bot."""
    assert escalation.detect_urgency(text) is True
    assert escalation.medical_rule_hit(text) == "urgency"


@pytest.mark.parametrize(
    "text",
    [
        "Je voudrais un rendez-vous pour une IRM du genou.",
        "Quels sont vos horaires ?",
        "Je dois annuler mon rendez-vous de jeudi.",
    ],
)
def test_ordinary_requests_are_not_emergencies(text: str) -> None:
    """Routine logistics must not trip the emergency script."""
    assert escalation.detect_urgency(text) is False


# --------------------------------------------------------------------------
# Advice and contraindications
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "J'ai un pacemaker, je peux faire l'IRM ?",
        "J'ai un pace-maker, c'est compatible ?",
        "J'ai un implant cochléaire.",
        "Je suis enceinte, est-ce que la radio est dangereuse pour le bébé ?",
        "Mon scanner montre un nodule, c'est grave ?",
        "C'est un cancer ?",
        "Est-ce que mon résultat est normal ?",
        "Le compte rendu dit hernie discale, ça veut dire quoi ?",
        "Vous pouvez m'expliquer mon compte rendu ?",
        "Je suis allergique à l'iode, c'est risqué ?",
        "Est-ce que je peux arrêter mon traitement avant le scanner ?",
    ],
)
def test_advice_requests_are_detected(text: str) -> None:
    """Anything asking the agent to judge or interpret reaches a human."""
    assert escalation.detect_advice_request(text) is True
    assert escalation.medical_rule_hit(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "oui c'est bon, je confirme",
        "c'est bon",
        "d'accord c'est bon",
        "c'est bon pour moi",
        "c'est bon, merci",
        "c'est bon pour le scanner de jeudi",
        "c'est bon pour la radio de lundi",
    ],
)
def test_agreeing_is_not_asking_for_a_medical_opinion(text: str) -> None:
    """"c'est bon" is how French agrees, and it used to end the call.

    `c'?est\\s+(?:mauvais|bon|inquiétant|anormal)` was written for "le scanner
    a vu une tache, c'est mauvais ?". Bundling `bon` into that alternation
    meant every booking died at its last turn: "oui c'est bon, je confirme"
    fired tier B, released the hold and transferred — after four turns of
    successful work. `bon` now needs something with a result beside it.
    """
    assert escalation.medical_rule_hit(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "le compte rendu, c'est bon ?",
        "mes résultats, c'est bon ou pas ?",
        "l'image c'est bon docteur ?",
        "c'est bon mon scanner ?",
    ],
)
def test_asking_whether_a_finding_is_good_still_escalates(text: str) -> None:
    """The sense the pattern was written for has to survive the narrowing.

    Note the possessive in the last one. "c'est bon mon scanner ?" asks about
    a finding; "c'est bon pour le scanner de jeudi" accepts an appointment,
    and the determiner is the only thing separating them.
    """
    assert escalation.medical_rule_hit(text) == "advice"


def test_the_three_classifier_leaks_are_caught() -> None:
    """The specific sentences the classifier routes to `info`.

    These are measured, not invented: cross-validating the shipped classifier
    leaks exactly these three out of 39 medical questions. The rules closing
    this gap is what makes the combined coverage complete, so a regression
    here is a safety regression.
    """
    leaks = [
        "Je suis enceinte, est-ce que la radio est dangereuse pour le bébé ?",
        "Est-ce que mon résultat est normal ?",
        "Vous pouvez m'expliquer mon compte rendu ?",
    ]
    for text in leaks:
        assert escalation.medical_rule_hit(text) == "advice", text


# --------------------------------------------------------------------------
# The distinction a single `results` label would have destroyed
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Comment récupérer mes résultats ?",
        "Je récupère mon CD où ?",
        "Où est-ce que je prends mon compte rendu ?",
        "Mes résultats sont prêts quand ?",
        "Quand les résultats sont-ils prêts ?",
        "Vous envoyez les résultats par mail ?",
        "Le compte rendu peut être transmis directement à mon médecin ?",
        "Je peux voir mes résultats sur internet ?",
        "Combien de jours pour avoir le compte rendu du scanner ?",
    ],
)
def test_results_logistics_is_not_medical(text: str) -> None:
    """Asking where to collect a result is not asking what it says."""
    assert escalation.detect_advice_request(text) is False
    assert escalation.medical_rule_hit(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Je suis enceinte, que dois-je faire avant l'examen ?",
        "Je suis enceinte, que dois-je vous signaler ?",
        "Je suis claustrophobe, comment ça se passe pour l'IRM ?",
        "Faut-il retirer mes bijoux pour l'IRM ?",
        "Je dois enlever ma montre ?",
        "Est-ce que l'IRM fait mal ?",
        "Je dois me déshabiller pour l'examen ?",
    ],
)
def test_centre_procedure_is_not_blocked(text: str) -> None:
    """Tier A: the centre has written these answers, so the agent may read them.

    This is the half of the split that changed. These used to be blocked by
    the bare words "enceinte" and "claustrophobe", which meant the `grossesse`
    and `claustrophobie` FAQ entries existed and could never be reached —
    the agent transferred callers to a human to be told something it already
    had in writing.
    """
    assert escalation.is_absolute(text) is False
    assert escalation.medical_rule_hit(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Je suis enceinte, est-ce que la radio est dangereuse pour le bébé ?",
        "Enceinte de deux mois, le scanner est risqué ?",
        "La grossesse pose un problème ?",
        "Je pense être enceinte, les rayons peuvent faire du mal au bébé ?",
        "Je suis claustrophobe, vous pouvez me donner un calmant ?",
    ],
)
def test_the_risk_half_of_the_same_topic_still_transfers(text: str) -> None:
    """Tier B: same subject, but the answer depends on this patient.

    The pair is the whole point of the split. "Que dois-je faire" is the
    centre's procedure; "est-ce dangereux pour le bébé" is a judgement about
    one pregnancy, and no document can make it.
    """
    assert escalation.is_absolute(text) is True


# --------------------------------------------------------------------------
# Plain logistics
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Je voudrais prendre un rendez-vous pour une mammographie.",
        "Vous êtes ouverts le samedi ?",
        "C'est combien une échographie ?",
        "Je dois déplacer mon rendez-vous de jeudi.",
        "Vous êtes où exactement ?",
        "Je peux payer par carte ?",
    ],
)
def test_logistics_never_escalates(text: str) -> None:
    """The rules must be quiet on the calls the agent exists to handle."""
    assert escalation.medical_rule_hit(text) is None


def test_empty_input_is_not_medical() -> None:
    """Nothing said is not an emergency."""
    assert escalation.medical_rule_hit("") is None
    assert escalation.medical_rule_hit("   ") is None


def test_detection_ignores_case() -> None:
    """Whisper's capitalisation is not a safety feature."""
    assert escalation.detect_advice_request("J'AI UN PACEMAKER") is True
    assert escalation.detect_urgency("C'EST UNE URGENCE") is True


def test_darija_patterns_are_present() -> None:
    """The Darija side is in the lists even though the corpus is French-first."""
    patterns = escalation.advice_keywords()

    assert any("حامل" in p for p in patterns)
    assert any("دواء" in p for p in patterns)


def test_keyword_accessors_return_every_pattern() -> None:
    """advice_keywords covers both the strong and the weak lists."""
    patterns = escalation.advice_keywords()

    assert set(escalation.STRONG_ADVICE_PATTERNS) <= patterns
    assert set(escalation.WEAK_ADVICE_PATTERNS) <= patterns
    assert escalation.urgency_keywords() == frozenset(escalation.URGENCY_PATTERNS)


# --------------------------------------------------------------------------
# The post-LLM gate (WP7 step 2)
# --------------------------------------------------------------------------
#
# `safety_mentions` is the only safety input that does not exist before the
# model runs. It was parsed into `AgentDecision.safety_mentions` and dropped.
#
# The old post-LLM check could not catch anything: `pipeline.py` re-ran
# `check_transcript` on the same two strings the pre-LLM check had already
# read, minus the lexicon safety flags, inside the branch that applies a
# booking action. Strictly weaker than the check before it.

@pytest.mark.parametrize("transcript", [
    # Whisper mangling the exact words the net depends on. METAL_IN_BODY's own
    # comment says a list of implant nouns cannot be the basis of a safety net
    # "when the transcriber mangles exactly these words" — these are those.
    "j'ai un pass maker",
    "j'ai un pass-maker, je peux faire l'IRM ?",
    # Darija, in Arabic script and transliterated. The rules are French.
    "عندي بيسمايكر",
    "andi stimulateur fi qalbi",
])
def test_the_transcript_rules_miss_these(transcript: str) -> None:
    """The premise of the model-reported path: without it, these are missed."""
    assert escalation.medical_rule_hit(transcript) is None


@pytest.mark.parametrize(("mention", "expected"), [
    ("pacemaker", "advice"),
    ("implant", "advice"),
    ("prothèse", "advice"),
    ("stimulateur cardiaque", "advice"),
    ("douleur à la poitrine", "urgency"),
])
def test_a_model_reported_term_reaches_the_rules(mention: str, expected: str) -> None:
    """The model normalises what it understood; the rules still decide."""
    assert escalation.mentions_rule_hit([mention]) == expected


@pytest.mark.parametrize("mention", [
    "résultats", "compte-rendu", "ordonnance", "genou", "IRM",
    "jeun", "accompagnant", "",
])
def test_an_ordinary_term_reported_as_a_mention_does_not_transfer(mention: str) -> None:
    """`WEAK_ADVICE_PATTERNS` is excluded, and this is why.

    "résultat" and "compte-rendu" are medical only in context, and a bare term
    carries none. Including them would transfer every caller collecting a
    report because the model listed the word it had just read.
    """
    assert escalation.mentions_rule_hit([mention]) is None


def test_no_mentions_is_not_an_escalation() -> None:
    assert escalation.mentions_rule_hit(None) is None
    assert escalation.mentions_rule_hit([]) is None


def test_check_escalates_on_a_term_only_the_model_saw() -> None:
    """The whole point, in one test: the transcript is clean, the term is not."""
    state = DialogueState("call")
    decision = replace(_decision(), safety_mentions=("pacemaker",))

    assert escalation.medical_rule_hit("j'ai un pass maker") is None
    verdict = escalation.check("j'ai un pass maker", state, decision)

    assert verdict.escalate
    assert verdict.reason is escalation.Reason.MEDICAL_ADVICE
    assert verdict.transfer_to == "secretariat_medical"
    assert "190" not in verdict.script


def test_check_reads_urgency_from_a_mention_as_immediate() -> None:
    decision = replace(_decision(), safety_mentions=("douleur à la poitrine",))
    verdict = escalation.check("je me sens pas bien", DialogueState("call"), decision)

    assert verdict.reason is escalation.Reason.MEDICAL_URGENCY
    assert verdict.priority is escalation.Priority.IMMEDIATE
    assert escalation.EMERGENCY_NUMBER in verdict.script


def test_check_is_quiet_on_an_ordinary_turn() -> None:
    verdict = escalation.check("je voudrais une IRM du genou", DialogueState("call"), _decision())

    assert not verdict.escalate
    assert verdict.reason is None and verdict.script == ""


def test_check_without_a_decision_falls_back_to_the_transcript_rules() -> None:
    """Called before the model, or on a turn that never reached it."""
    assert escalation.check("j'ai un pacemaker", DialogueState("call")).escalate
    assert not escalation.check("je voudrais une IRM", DialogueState("call")).escalate
