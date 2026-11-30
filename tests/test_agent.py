"""Tests for prompt assembly and for parsing the model's JSON answer."""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

import pytest

from hermes.agent import build_prompt, decide, parse_response, response_schema, system_prompt
from hermes.book.agenda import Offer
from hermes.config import get_settings
from hermes.infra import llm
from hermes.state import Action, DialogueState, Turn
from hermes.understand import exam_bot, faq_rag, intent_gate

_not_implemented = pytest.mark.skip(reason="not implemented yet")


def test_prompt_includes_the_retrieved_faq() -> None:
    """Retrieved FAQ passages appear in the prompt as grounding."""
    hits = [
        faq_rag.Retrieved(faq_rag.FaqEntry(str(i), "À jeun ?", f"Consigne {i}"), 0.9)
        for i in range(4)
    ]
    prompt = json.loads(build_prompt("Dois-je être à jeun ?", DialogueState("call"),
                                     faq_hits=hits))
    assert prompt["faq"] == [
        {"id": str(i), "question": "À jeun ?", "answer": f"Consigne {i}"} for i in range(3)
    ]


def test_prompt_includes_the_exam_candidates() -> None:
    """Exam candidates appear in the prompt when the intent calls for them."""
    result = exam_bot.ExamMatch(
        status=exam_bot.Status.CLARIFY, reason=exam_bot.Reason.MISSING_SIDE, exam_id=None,
        candidates=(exam_bot.Candidate("genou", "IRM du genou", 99, ("EX034", "EX035")),),
        score=99, margin=20, used_llm=False, question="Quel genou ?", trace=("internal trace",),
    )
    prompt = build_prompt("Une IRM du genou", DialogueState("call"), exam_result=result)
    exam = json.loads(prompt)["exam"]
    assert exam["reason"] == "missing_side"
    assert exam["question"] == "Quel genou ?"
    assert exam["candidates"] == [
        {"label": "IRM du genou", "exam_ids": ["EX034", "EX035"], "resolved_exam_id": None}
    ]
    assert "internal trace" not in prompt


def test_prompt_includes_the_dialogue_history() -> None:
    """Earlier turns and filled slots are carried into the prompt."""
    state = DialogueState(
        "internal-call-id", turns=[
            Turn("caller", "Une radio du thorax"),
            Turn("agent", "Je vous propose jeudi à 14h ou à 9h."),
        ],
        slots={"exam_id": "EX075", "slot_id": "internal-slot-state"},
    )
    state.set_offers(
        Offer("EX075", f"internal-slot-{hour}", ("internal-slot-run",), "internal-room",
              "Radio", "radiographie", datetime(2026, 12, 3, hour),
              datetime(2026, 12, 3, hour, 5))
        for hour in (14, 9)
    )
    raw = build_prompt("Le dernier", state, today=date(2026, 11, 28))
    prompt = json.loads(raw)
    assert prompt["today"] == "2026-11-28"
    assert prompt["today_weekday"] == "samedi"
    assert prompt["caller"] == "Le dernier"
    assert prompt["history"] == [
        {"role": "caller", "text": "Une radio du thorax"},
        {"role": "agent", "text": "Je vous propose jeudi à 14h ou à 9h."},
    ]
    assert prompt["known_slots"] == {"exam_id": "EX075"}
    assert prompt["outstanding_question"] == "slot_choice"
    assert [(offer["index"], offer["start"]) for offer in prompt["offers"]] == [
        (1, "2026-12-03T14:00"), (2, "2026-12-03T09:00"),
    ]
    assert "internal-" not in raw


def test_system_prompt_includes_the_parser_schema() -> None:
    assert json.loads(system_prompt().splitlines()[-1]) == response_schema()


def test_one_llm_call_per_turn(monkeypatch: pytest.MonkeyPatch, response: dict[str, Any]) -> None:
    """A turn triggers exactly one completion, never two."""
    calls = []

    def complete(prompt: str, **kwargs: Any) -> llm.Completion:
        calls.append((json.loads(prompt), kwargs))
        return llm.Completion(json.dumps(response), "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", complete)
    state = DialogueState("call")
    decision = decide("Une IRM", state, today=date(2026, 11, 28))
    assert decision.action is Action.OFFER_SLOTS
    assert state.turns == [] and state.slots == {}
    assert len(calls) == 1
    prompt, kwargs = calls[0]
    assert (prompt["caller"], prompt["today"]) == ("Une IRM", "2026-11-28")
    assert kwargs == {
        "system": system_prompt(), "temperature": 0.0, "json_mode": True,
        "use_cache": False, "timeout": get_settings().llm_timeout_s,
    }


class _RateLimitError(Exception):
    code = 429


@pytest.mark.parametrize(("provider_result", "reason"), [
    ("timeout", "timeout"),
    ("rate_limit", "rate_limited"),
    ("error", "provider_error"),
    (" ", "empty_response"),
    ("{", "invalid_json"),
    ("{}", "invalid_schema"),
])
def test_completion_failure_falls_back_without_retry(
    monkeypatch: pytest.MonkeyPatch, provider_result: str, reason: str,
) -> None:
    attempts = 0

    def complete(*args: Any, **kwargs: Any) -> llm.Completion:
        nonlocal attempts
        attempts += 1
        if provider_result == "timeout":
            raise llm.LLMTimeout("test timeout")
        if provider_result == "rate_limit":
            raise llm.LLMError("test rate limit") from _RateLimitError()
        if provider_result == "error":
            raise llm.LLMError("test service unavailable")
        return llm.Completion(provider_result, "test", "test", None, None, 0.1, False)

    monkeypatch.setattr(llm, "complete", complete)
    decision = decide("Une IRM", DialogueState("call"))
    assert attempts == 1
    assert decision.action is Action.ASK
    assert decision.fallback_reason == reason
    assert decision.slots == {}


@pytest.mark.parametrize("ambiguous", [False, True])
def test_faq_timeout_uses_only_a_safe_verbatim_answer(
    monkeypatch: pytest.MonkeyPatch, ambiguous: bool,
) -> None:
    def complete(*args: Any, **kwargs: Any) -> llm.Completion:
        raise llm.LLMTimeout("test timeout")

    monkeypatch.setattr(llm, "complete", complete)
    info = intent_gate.IntentDecision(
        intent=intent_gate.Intent.INFO, action=intent_gate.Action.ROUTE, score=1,
        probability=1, margin=1, runner_up=None, in_scope=True, reason="routed",
        scores={}, probabilities={}, neighbours=(),
    )
    entry = faq_rag.FaqEntry("horaires", "Quels sont vos horaires ?", "Nous ouvrons à 8h.")
    hits = [faq_rag.Retrieved(entry, 1.0)]
    if ambiguous:
        hits.append(faq_rag.Retrieved(faq_rag.FaqEntry("contact", "Votre adresse ?", "Adresse"), 1.0))
    decision = decide(entry.question, DialogueState("call"), intent=info, faq_hits=hits)
    assert decision.fallback_reason == "timeout"
    assert decision.intent == "info"
    if ambiguous:
        assert decision.action is Action.ASK
        assert decision.used_faq_ids == ()
    else:
        assert decision.action is Action.ANSWER
        assert decision.reply == entry.answer
        assert decision.used_faq_ids == (entry.faq_id,)


@pytest.fixture
def response() -> dict[str, Any]:
    return {
        "reply": "Je vais vérifier les créneaux disponibles.",
        "proposed_action": "offer_slots",
        "slots": {"exam_id": "EX034", "day": "2026-12-03", "period": "matin",
                  "confirmation": False, "reference": None},
        "answerable": None,
        "used_faq_ids": ["jeun"],
        "safety_mentions": ["implant"],
        "end_call": False,
    }


def test_valid_json_is_parsed(response: dict[str, Any]) -> None:
    decision = parse_response(json.dumps(response))
    assert decision.reply == response["reply"]
    assert decision.action is Action.OFFER_SLOTS
    assert decision.slots == {"exam_id": "EX034", "day": "2026-12-03",
                              "period": "matin", "confirmation": False}
    assert decision.used_faq_ids == ("jeun",)
    assert decision.safety_mentions == ("implant",)
    assert decision.answerable is None
    assert not decision.escalate
    assert decision.fallback_reason is None


def test_json_in_a_code_fence_is_parsed(response: dict[str, Any]) -> None:
    fenced = "```json\n" + json.dumps(response) + "\n```"
    assert parse_response(fenced).action is Action.OFFER_SLOTS


@pytest.mark.parametrize("raw", ["{", '{"reply":"one","reply":"two"}', "prefix {}"])
def test_malformed_json_falls_back_safely(raw: str) -> None:
    decision = parse_response(raw)
    assert decision.action is Action.ASK
    assert decision.fallback_reason == "invalid_json"
    assert decision.slots == {}
    assert not decision.end_call


def test_unknown_action_falls_back_safely(response: dict[str, Any]) -> None:
    response["proposed_action"] = "write_agenda"
    assert parse_response(json.dumps(response)).fallback_reason == "invalid_schema"


@pytest.mark.parametrize(("field", "value"), [
    ("slots", {"slot_index": True}),
    ("slots", {"slot_index": 0}),
    ("slots", {"slot_id": "internal-id"}),
    ("slots", {"day": "jeudi prochain"}),
    ("slots", {"confirmation": "oui"}),
    ("slots", {"period": "soir"}),
    ("answerable", 1),
    ("used_faq_ids", [1]),
    ("reply", "   "),
    ("end_call", "false"),
])
def test_rejects_invalid_response_fields(response: dict[str, Any], field: str, value: Any) -> None:
    response[field] = value
    decision = parse_response(json.dumps(response))
    assert decision.fallback_reason == "invalid_schema"
    assert decision.raw == {}


def test_booking_proposal_uses_numbered_offer_without_agenda_id(response: dict[str, Any]) -> None:
    response.update(proposed_action="hold", slots={"slot_index": 2})
    decision = parse_response(json.dumps(response))
    assert decision.action is Action.HOLD
    assert decision.slots == {"slot_index": 2}


@_not_implemented
def test_state_update_appends_the_turn() -> None:
    """Folding a decision into the state records the turn and the slots."""
    ...
