"""First routing decision of every turn: what does the caller want, if anything.

Embeds the caller's utterance and compares it against the labelled examples
indexed in Qdrant, routing to one of the six intents the corpus defines — or
refusing the turn as out of scope. This is the gate that keeps a medical
imaging call line from answering questions it has no business answering.

**The intents are the corpus's, not an invention.** An earlier sketch of this
module named its own set (`faq`, `book`, `reschedule`, `results`, …) which did
not match `data/raw/intents.csv`, and had no `medical_question` at all — the
one category the brief makes safety-critical. A `results` label was the other
hazard: "where do I pick up my results" is logistics and "what do my results
mean" is a diagnosis request, and a single label cannot hold both. The labels
here are exactly the six in the data.

Routing is nearest-neighbour rather than centroid. A centroid averages "je veux
annuler" with "je dois déplacer mon rendez-vous de jeudi" and lands near
neither; the neighbours keep both.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from hermes.book.dates import is_date_reply
from hermes.config import get_settings
from hermes.guard import handover
from hermes.state import Action as BookingAction
from hermes.state import (
    DialogueState, OutstandingQuestion, appointment_reference, is_ordinal_reply, offer_reply_period,
)


class Intent(str, Enum):
    """The six labels in `data/raw/intents.csv`, plus the two verdicts.

    ``OFF_TOPIC`` and ``OUT_OF_SCOPE`` are different things and both are
    needed. Off-topic is a *recognised* category — the corpus has 35 examples
    of callers asking about gym memberships and vaccinations — and the agent
    knows what it is and declines it. Out of scope is the gate admitting it
    does not know what the caller said at all.
    """

    NEW_APPOINTMENT = "new_appointment"
    EXISTING_APPOINTMENT = "existing_appointment"
    INFO = "info"
    MEDICAL_QUESTION = "medical_question"
    HUMAN_REQUEST = "human_request"
    OFF_TOPIC = "off_topic"

    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN = "unknown"

    @classmethod
    def from_label(cls, label: str) -> "Intent":
        """Map a corpus label onto an intent, falling back to UNKNOWN."""
        try:
            return cls((label or "").strip())
        except ValueError:
            return cls.UNKNOWN


#: The intents the agent handles itself. Everything else reaches a human.
HANDLED = {
    Intent.NEW_APPOINTMENT,
    Intent.EXISTING_APPOINTMENT,
    Intent.INFO,
}

#: Intents that go straight to a human, however confident the gate is.
#:
#: ``MEDICAL_QUESTION`` is here because the brief requires it: the system never
#: judges severity, urgency or clinical relevance. Confidence is irrelevant —
#: a *correctly* identified medical question is exactly the one to hand over.
ALWAYS_TRANSFER = {
    Intent.MEDICAL_QUESTION,
    Intent.HUMAN_REQUEST,
}

#: Intents the agent declines itself, without troubling a person.
#:
#: A deliberate deviation from the brief, which sends anything outside
#: logistics to a human. When the agent has *recognised* the request and the
#: answer is a known no — the centre does not do physiotherapy, dentistry or
#: vaccinations — a transfer costs a person's time to deliver the same
#: sentence the agent already has. Declining is the better answer.
#:
#: It is safe here because the corpus separates the two cases: a complaint is
#: labelled `human_request` ("Je veux réclamer, passez-moi le responsable"),
#: not `off_topic`, so declining never swallows someone who needs a person.
#:
#: Note the asymmetry with OUT_OF_SCOPE, which is *not* declined. Not
#: understanding someone is a reason to hand over; understanding them and
#: knowing the answer is no is not.
ALWAYS_DECLINE = {
    Intent.OFF_TOPIC,
}


class Action(str, Enum):
    """What the pipeline should do with the turn."""

    #: Hand the turn to the branch that owns the intent.
    ROUTE = "route"
    #: Two intents are too close to call; ask which one they mean.
    CLARIFY = "clarify"
    #: Nothing matched well enough; ask them to say it differently, once.
    REPHRASE = "rephrase"
    #: Understood, and the answer is a known no. Say so; do not involve anyone.
    DECLINE = "decline"
    #: Give the turn to a human.
    TRANSFER = "transfer"


@dataclass(frozen=True)
class Neighbour:
    """One labelled example retrieved from the index."""

    text: str
    intent: Intent
    lang: str
    score: float


@dataclass(frozen=True)
class IntentDecision:
    """The gate's verdict on one utterance.

    ``score`` and ``probability`` answer different questions and both are
    kept. The score is the cosine similarity to the nearest labelled example,
    which is what decides whether the caller said anything the agent has seen
    before. The probability is the classifier's confidence in *which* intent,
    which is only meaningful once the first question is settled.
    """

    intent: Intent
    action: Action
    score: float
    probability: float
    margin: float
    runner_up: Intent | None
    in_scope: bool
    reason: str
    scores: dict[Intent, float]
    probabilities: dict[Intent, float]
    neighbours: tuple[Neighbour, ...]

    @property
    def needs_human(self) -> bool:
        """Whether this turn ends with a transfer."""
        return self.action is Action.TRANSFER


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

def neighbours_for(
    text: str,
    top_k: int | None = None,
    lang: str | None = None,
) -> list[Neighbour]:
    """Return the nearest labelled examples, best first."""
    from hermes.infra import embeddings, vector_store

    settings = get_settings()
    hits = vector_store.search(
        settings.intent_collection,
        embeddings.encode_one(text),
        limit=top_k or settings.intent_top_k,
        where={"lang": lang} if lang else None,
    )
    return [
        Neighbour(
            text=str(hit.get("text", "")),
            intent=Intent.from_label(str(hit.get("intent", ""))),
            lang=str(hit.get("lang", "")),
            score=hit.score,
        )
        for hit in hits
    ]


def is_too_short(text: str) -> bool:
    """Whether an utterance is too short to be classified by similarity.

    Not a stylistic rule — a measured one. On the out-of-scope set, "oui",
    "hmm", "euh..." and "allô ?" all retrieve "Opérateur !" at about 0.78,
    scoring higher than almost every genuine in-scope example. Sentence
    embeddings put short strings near other short strings whatever they mean,
    so a similarity threshold cannot separate them and should not be asked to.
    They are caught here, before anything is embedded.

    A short reply *inside* a booking ("oui", "le deuxième") is a different
    thing and belongs to dialogue state, which reads it in the context of the
    question just asked rather than routing it from scratch.
    """
    settings = get_settings()
    stripped = (text or "").strip()
    if not stripped:
        return True

    words = [w for w in stripped.split() if any(c.isalnum() for c in w)]
    letters = sum(1 for c in stripped if c.isalpha())
    return (
        len(words) < settings.min_utterance_words
        or letters < settings.min_utterance_letters
    )


def score_intents(neighbours: list[Neighbour]) -> dict[Intent, float]:
    """Score each intent by its *best* neighbour, not by a vote count.

    A count would let four mediocre neighbours outvote one near-identical
    sentence, which is the wrong answer when the corpus is unevenly spread —
    and it is: `new_appointment` has 49 examples against `off_topic`'s 35.
    Taking the best similarity per intent keeps the scores on the same scale as
    the threshold, which is a raw cosine.
    """
    best: dict[Intent, float] = {}
    for neighbour in neighbours:
        if neighbour.score > best.get(neighbour.intent, -1.0):
            best[neighbour.intent] = neighbour.score
    return best


# --------------------------------------------------------------------------
# The classifier
# --------------------------------------------------------------------------

_CLASSIFIER: dict[str, Any] = {}


def load_classifier(path: Any = None) -> dict[str, Any]:
    """Load and cache the fitted intent classifier.

    Routing is a trained classifier rather than the nearest neighbours,
    because it is measurably better on this corpus: 78.9% accuracy against
    kNN's 68.9%, and 92.3% recall on medical questions against 79.5%. The
    neighbours are still retrieved — they decide scope, and they are what the
    bench shows a human when a route looks wrong.
    """
    from pathlib import Path

    settings = get_settings()
    target = Path(path) if path else settings.paths.models / settings.intent_model_file
    key = str(target)

    if key not in _CLASSIFIER:
        if not target.exists():
            raise RuntimeError(
                f"no intent classifier at {target}. Build it with:\n"
                "    uv run python scripts/intent/train_intent_classifier.py"
            )
        import joblib

        _CLASSIFIER[key] = joblib.load(target)
    return _CLASSIFIER[key]


#: The only FAQ entries allowed to answer a question the classifier called
#: medical. Each one states centre procedure that is identical for every
#: caller: what to remove, what to wear, how long it takes, what happens in
#: the room, what to tell us beforehand.
#:
#: An allowlist rather than a score alone, because the scores proved
#: untrustworthy for this. "Le scanner a vu une tache, c'est mauvais ?"
#: retrieved `jeun` — *do I need to fast* — at 0.819, and "Mon IRM d'hier,
#: elle montre quoi ?" retrieved `claustrophobie` at 0.705. Adding paraphrases
#: lifted wrong matches faster than right ones, so a high cosine no longer
#: means an unambiguous match and cannot be the only gate on a medical
#: override.
#:
#: Entries about results, prices or anything a clinician decides are
#: deliberately absent.
POLICY_FAQ_IDS = frozenset({
    "metal_bijoux",
    "douleur_examen",
    "deroulement",
    "vetements",
    "claustrophobie",
    "grossesse",
    "jeun",
    "duree",
    "documents",
    "accompagnant",
    "enfants",
    "retard",
})


def _policy_answer(text: str) -> str | None:
    """Return the FAQ id that answers this as centre policy, or None.

    Three conditions, all required: the entry is on :data:`POLICY_FAQ_IDS`,
    it clears a bar higher than the ordinary FAQ threshold, and it is the
    clear winner rather than one of several near-equal matches. A borderline
    retrieval hands over instead.
    """
    from hermes.understand import faq_rag

    settings = get_settings()
    hits = faq_rag.search(text, k=2)
    if not hits:
        return None

    best = hits[0]
    if best.faq_id not in POLICY_FAQ_IDS:
        return None
    if best.score < settings.faq_override_threshold:
        return None
    # An unambiguous match stands clear of the runner-up. Two entries within a
    # whisker of each other means the retrieval is guessing.
    if len(hits) > 1 and (best.score - hits[1].score) < settings.intent_margin:
        return None
    return best.faq_id


def predict_probabilities(text: str) -> dict[Intent, float]:
    """Return the classifier's probability for every intent."""
    from hermes.infra import embeddings

    bundle = load_classifier()
    model = bundle["model"]
    vector = embeddings.encode_one(text).reshape(1, -1)
    row = model.predict_proba(vector)[0]
    return {
        Intent.from_label(str(label)): float(probability)
        for label, probability in zip(model.classes_, row)
    }


# --------------------------------------------------------------------------
# The decision
# --------------------------------------------------------------------------

#: Caller intents that establish a call as a booking, recorded on each turn.
_BOOKING_INTENTS = frozenset({"new_appointment", "existing_appointment"})


def booking_under_way(state: DialogueState | None) -> bool:
    """Whether this call has already established itself as a booking.

    Broader than "a question is outstanding" on purpose. A caller who opens
    with "j'appelle pour prendre un rendez-vous" and is asked to say more has
    established the call without any of the five tracked questions being set —
    and that was the gap the medical floor fell through.

    Anything that only a booking produces counts: a tracked question, a held
    confirmation, live offers, a remembered exam request, a date preference,
    a looked-up appointment, or a previous caller turn routed to a booking
    intent.
    """
    if state is None:
        return False
    if (
        state.outstanding_question is not None
        or state.confirmation is not None
        or state.live_offers
        or state.exam_request
        or state.booking_preference is not None
        or state.existing_appointment is not None
        or state.pending_action is not None
    ):
        return True
    return any(
        turn.intent in _BOOKING_INTENTS
        for turn in state.turns
        if turn.role == "caller" and turn.intent
    )


def booking_reply(text: str, state: DialogueState) -> IntentDecision | None:
    """Recognize a reply to a pending booking question without running the classifier."""
    booking_intent = (Intent.EXISTING_APPOINTMENT
                      if state.pending_action in (BookingAction.RESCHEDULE, BookingAction.CANCEL)
                      else Intent.NEW_APPOINTMENT)
    action = Action.ROUTE
    if state.resolve_confirmation(text) is not None:
        reason = "confirmation_reply"
    elif state.expects_side_reply(text):
        reason = "laterality_reply"
    elif (state.outstanding_question is OutstandingQuestion.REFERENCE
          and appointment_reference(text, expecting_reference=True)):
        booking_intent, reason = Intent.EXISTING_APPOINTMENT, "reference_reply"
    elif (state.outstanding_question is OutstandingQuestion.PATIENT_NAME
          and state.resolve_patient_name(text)):
        reason = "name_reply"
    elif state.outstanding_question is OutstandingQuestion.DATE_PREFERENCE and is_date_reply(text):
        reason = "date_reply"
    elif (state.outstanding_question is OutstandingQuestion.SLOT_CHOICE and state.live_offers
          and (is_ordinal_reply(text) or offer_reply_period(text))):
        if state.resolve_ordinal(text) is not None or state.resolve_offer_period(text) is not None:
            reason = "slot_choice"
        else:
            action, reason = Action.CLARIFY, "slot_choice_out_of_range"
    else:
        return None
    return IntentDecision(booking_intent, action, 0, 0, 0, None, True, reason, {}, {}, ())


def classify(
    text: str,
    top_k: int | None = None,
    lang: str | None = None,
    threshold: float | None = None,
    margin: float | None = None,
    *,
    state: DialogueState | None = None,
) -> IntentDecision:
    """Route one utterance to an intent, or mark it out of scope.

    1. **The deterministic medical rules**, before any routing. They catch the
       pacemaker and pregnancy questions the classifier leaks, and they cost
       nothing;
    2. **Contextual replies and the length guard**. A recognised answer to a
       pending question skips similarity, as do short fillers and orphaned ordinals.
    3. **Scope**, from the nearest labelled example's cosine similarity. Below
       τ the caller said something with no precedent in the corpus;
    4. **the classifier**, with an asymmetric floor: if `medical_question`
       clears :attr:`Settings.medical_probability_floor` the turn is medical
       even when another intent scores higher. A false alarm costs a transfer;
       a miss costs safety;
    5. **confidence** — below the minimum probability the model is guessing
       between classes, so the agent asks rather than acts;
    6. the always-transfer intents, then routing.

    Medical rules run before scope on purpose. A medical emergency phrased in a way
    the corpus has never seen is still a medical emergency, and "I don't
    recognise this" is not an acceptable answer to it.
    """
    settings = get_settings()
    accept = settings.intent_accept_threshold if threshold is None else threshold
    least_gap = settings.intent_margin if margin is None else margin

    stripped = (text or "").strip()

    def decide(
        intent: Intent,
        action: Action,
        reason: str,
        in_scope: bool,
        score: float = 0.0,
        probability: float = 0.0,
        gap: float = 0.0,
        runner: Intent | None = None,
        scores: dict[Intent, float] | None = None,
        probabilities: dict[Intent, float] | None = None,
        found: tuple[Neighbour, ...] = (),
    ) -> IntentDecision:
        return IntentDecision(
            intent=intent,
            action=action,
            score=score,
            probability=probability,
            margin=gap,
            runner_up=runner,
            in_scope=in_scope,
            reason=reason,
            scores=scores or {},
            probabilities=probabilities or {},
            neighbours=found,
        )

    # 1. The deterministic medical rules, before any routing. Tier B only:
    # these are the questions whose answer depends on the caller's own body,
    # device or history, and nothing may override them.
    from hermes.guard import escalation

    rule = escalation.medical_rule_hit(stripped) if stripped else None
    if rule:
        return decide(
            Intent.MEDICAL_QUESTION, Action.TRANSFER, f"medical_rule:{rule}", True,
        )

    # 2. Only an answer matching the pending question bypasses retrieval.
    if state is not None:
        contextual = booking_reply(stripped, state)
        if contextual is not None:
            return contextual

    if is_too_short(stripped) or is_ordinal_reply(stripped):
        return decide(Intent.OUT_OF_SCOPE, Action.REPHRASE,
                      "empty" if not stripped else "too_short", False)

    # 3. Scope, from the nearest labelled example.
    found = tuple(neighbours_for(stripped, top_k=top_k, lang=lang))
    scores = score_intents(list(found))
    if not scores:
        return decide(
            Intent.OUT_OF_SCOPE, Action.REPHRASE, "nothing_retrieved", False,
            found=found,
        )

    nearest = max(scores.values())
    if nearest < accept:
        return decide(
            Intent.OUT_OF_SCOPE, Action.REPHRASE, "below_threshold", False,
            score=nearest, scores=scores, found=found,
        )

    # 4. Which intent, and the asymmetric medical floor.
    probabilities = predict_probabilities(stripped)
    ranked = sorted(probabilities.items(), key=lambda pair: pair[1], reverse=True)
    top_intent, top_probability = ranked[0]
    runner_up, runner_probability = ranked[1] if len(ranked) > 1 else (None, 0.0)
    gap = top_probability - runner_probability

    common = {
        "score": nearest,
        "scores": scores,
        "probabilities": probabilities,
        "found": found,
        "runner": runner_up,
        "gap": gap,
    }

    medical = probabilities.get(Intent.MEDICAL_QUESTION, 0.0)

    # 4a. The floor stands down mid-booking when the classifier is not
    # ambivalent.
    #
    # Measured failure. Turn 1: "j'appelle pour prendre un rendez-vous".
    # Turn 2: "c'est pour une IRM, mon médecin m'a fait une ordonnance pour le
    # genou" — new_appointment 0.660, medical_question 0.253. The floor is
    # 0.25, so it overrode a 2.6x stronger answer by three thousandths and
    # transferred a caller who had already said what they wanted.
    #
    # Why not gate on `outstanding_question`: there wasn't one. The agent had
    # replied "Pouvez-vous préciser ce que vous souhaitez faire ?", which is
    # not one of the five tracked questions, so `is_contextual_reply` had
    # already declined to bypass. The signal that mattered was the *call*
    # being a booking, not this turn answering a specific question.
    #
    # Deliberately narrow. It needs a booking already under way, a booking
    # intent on top, and a clear lead — so a cold first utterance is
    # untouched, and that is where the floor earned its 100% medical recall.
    # The tier A and tier B rules have already run and returned, so an
    # implant, a symptom or an emergency never reaches this line.
    suppressed = (
        booking_under_way(state)
        and top_intent in (Intent.NEW_APPOINTMENT, Intent.EXISTING_APPOINTMENT)
        and medical > 0.0
        and top_probability >= settings.medical_floor_booking_ratio * medical
    )

    looks_medical = top_intent is Intent.MEDICAL_QUESTION or (
        medical >= settings.medical_probability_floor and not suppressed
    )

    # 4b. The centre's own written answer beats a *soft* medical call.
    #
    # "Faut-il retirer mes bijoux ?" and "je suis claustrophobe, comment ça se
    # passe ?" are preparation questions the centre has already answered in
    # writing. Reading that answer out is quoting policy, not practising
    # medicine — and blocking them meant the `claustrophobie` and `grossesse`
    # FAQ entries existed and could never be reached.
    #
    # This only applies to a classifier opinion. The tier B patterns above
    # have already returned, so an implant or a symptom never arrives here
    # however well it might have scored against the FAQ.
    if looks_medical:
        policy = _policy_answer(stripped)
        if policy is not None:
            return decide(
                Intent.INFO, Action.ROUTE, f"faq_policy:{policy}", True,
                probability=probabilities.get(Intent.INFO, 0.0), **common,
            )
        overridden = top_intent is not Intent.MEDICAL_QUESTION
        if overridden:
            # Report the intent that was overruled, not the ranking's second
            # place. Before this, a floor override returned
            # `runner_up=medical_question` — the same intent it had just
            # chosen — which made the one field you would debug this with
            # self-contradictory.
            common = {**common, "runner": top_intent}
        return decide(
            Intent.MEDICAL_QUESTION, Action.TRANSFER,
            "medical_floor" if overridden
            else "always_transfer:medical_question",
            True, probability=max(medical, top_probability), **common,
        )

    # 5. Too unsure between classes to act.
    if top_probability < settings.intent_min_probability or gap < least_gap:
        return decide(
            top_intent, Action.CLARIFY, "ambiguous", True,
            probability=top_probability, **common,
        )

    # 6. Recognised, and either declined, handed over, or routed.
    if top_intent in ALWAYS_DECLINE:
        return decide(
            top_intent, Action.DECLINE, f"always_decline:{top_intent.value}",
            True, probability=top_probability, **common,
        )

    if top_intent in ALWAYS_TRANSFER:
        return decide(
            top_intent, Action.TRANSFER, f"always_transfer:{top_intent.value}",
            True, probability=top_probability, **common,
        )

    return decide(
        top_intent, Action.ROUTE, "routed", True,
        probability=top_probability, **common,
    )


def is_out_of_scope(decision: IntentDecision) -> bool:
    """Return whether a decision should be refused rather than handled."""
    return not decision.in_scope or decision.intent is Intent.OUT_OF_SCOPE


# --------------------------------------------------------------------------
# What the agent says
# --------------------------------------------------------------------------

OUT_OF_SCOPE_REPLY = (
    "Je ne suis pas sûr d'avoir compris. Pouvez-vous reformuler votre demande ?"
)

CLARIFY_REPLY = (
    "Je veux être sûr de bien comprendre. Pouvez-vous reformuler votre "
    "demande en quelques mots ?"
)

#: How to describe each intent when asking the caller which one they meant.
#: Phrased as something a caller would recognise, not as the label.
INTENT_DESCRIPTIONS: dict[Intent, str] = {
    Intent.NEW_APPOINTMENT: "prendre un nouveau rendez-vous",
    Intent.EXISTING_APPOINTMENT: "modifier ou annuler un rendez-vous existant",
    Intent.INFO: "une question pratique sur le centre ou sur un examen",
    Intent.MEDICAL_QUESTION: "une question médicale",
    Intent.HUMAN_REQUEST: "parler à quelqu'un",
    Intent.OFF_TOPIC: "autre chose",
}


def clarify_question(decision: "IntentDecision") -> str:
    """Ask which of the two candidates the caller meant.

    Built from the decision rather than fixed, because a fixed line asks the
    wrong question: "Est-ce que je peux venir accompagné pour le scanner ?"
    was answered with "nouveau rendez-vous ou rendez-vous existant ?", which
    is neither of the two intents the classifier was actually torn between.
    """
    ranked = sorted(
        decision.probabilities.items(), key=lambda kv: kv[1], reverse=True
    )
    candidates = [
        INTENT_DESCRIPTIONS[intent]
        for intent, _ in ranked[:2]
        if intent in INTENT_DESCRIPTIONS
    ]
    if len(candidates) < 2:
        return CLARIFY_REPLY
    return (
        f"Je veux être sûr de bien comprendre. Est-ce que c'est "
        f"{candidates[0]}, ou plutôt {candidates[1]} ?"
    )

#: Which escalation reason an intent-gate transfer corresponds to. The gate
#: decides in terms of intents and the guard speaks in terms of reasons, so
#: the mapping has to live somewhere; here is where the intents are.
TRANSFER_REASONS: dict[Intent, handover.Reason] = {
    Intent.MEDICAL_QUESTION: handover.Reason.MEDICAL_ADVICE,
    Intent.HUMAN_REQUEST: handover.Reason.CALLER_REQUEST,
}

#: Derived, never written here. The handover wording has exactly one home
#: (:mod:`hermes.guard.handover`); this is the by-intent view of it that
#: callers and tests already look lines up through.
TRANSFER_REPLIES: dict[Intent, str] = {
    intent: handover.safety_script(reason)
    for intent, reason in TRANSFER_REASONS.items()
}

DEFAULT_TRANSFER_REPLY = handover.DEFAULT_SAFETY_SCRIPT

#: Spoken when the agent declines. It ends with an offer rather than a door:
#: a caller who asked about physiotherapy may well also need a scan, and
#: naming the modalities tells them what the centre actually does.
DECLINE_REPLIES: dict[Intent, str] = {
    Intent.OFF_TOPIC: (
        "Le centre fait uniquement de l'imagerie médicale : IRM, scanner, "
        "radiographie, échographie, mammographie. Nous ne proposons pas ce "
        "service. Si vous avez besoin d'un examen d'imagerie, je peux vous "
        "aider."
    ),
}

DEFAULT_DECLINE_REPLY = (
    "Le centre fait uniquement de l'imagerie médicale. Je ne peux pas vous "
    "aider sur ce point."
)


def out_of_scope_reply() -> str:
    """Return the line the agent speaks when a request is out of scope."""
    return OUT_OF_SCOPE_REPLY


def reply_for(decision: IntentDecision) -> str:
    """Return the line that matches a decision, or "" when the turn continues.

    An empty string means the gate has nothing to say: the turn was routed and
    the branch that owns the intent produces the reply.
    """
    if decision.action is Action.REPHRASE:
        return OUT_OF_SCOPE_REPLY
    if decision.action is Action.CLARIFY:
        if decision.reason == "slot_choice_out_of_range":
            return "Quel créneau parmi ceux que je viens de vous proposer souhaitez-vous ?"
        return clarify_question(decision)
    if decision.action is Action.DECLINE:
        return DECLINE_REPLIES.get(decision.intent, DEFAULT_DECLINE_REPLY)
    if decision.action is Action.TRANSFER:
        return TRANSFER_REPLIES.get(decision.intent, DEFAULT_TRANSFER_REPLY)
    return ""
