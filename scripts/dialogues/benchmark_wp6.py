"""Measure Gemini on frozen, synthetic WP6 turn snapshots."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from itertools import cycle, islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hermes.config import get_settings, set_settings  # noqa: E402
from hermes.infra import llm  # noqa: E402

TODAY = "2026-11-28"
BUDGETS = (2, 3.5, 5)
REFERENCE = "A7K9Q2"
ACTIONS = {"ask", "answer", "offer_slots", "hold", "book", "reschedule", "cancel", "end"}
SYSTEM = """Tu pilotes le dialogue d'un centre d'imagerie. Réponds en français.
Retourne un seul objet JSON avec exactement les champs say (phrase à dire) et do.
do contient exactement action, exam_id, slot_index, day, period, reference.
action vaut ask, answer, offer_slots, hold, book, reschedule, cancel ou end.
Les autres champs sont null quand ils ne s'appliquent pas. Un index de créneau est
un entier à partir de 1 parmi les offres présentées. day est une date ISO et
period vaut matin ou après-midi. exam_id vient des candidats ou du contexte.
Conserve l'examen en cours s'il est pertinent. Propose offer_slots pour une
recherche, et hold quand le patient choisit une offre avant confirmation.
Une correction annule la confirmation en cours. Une demande d'information
intermédiaire conserve les offres. Utilise la FAQ fournie pour cette réponse.
Propose book, reschedule ou cancel uniquement après confirmation explicite de
l'opération concernée. N'annonce jamais qu'une opération proposée a réussi."""


@dataclass(frozen=True)
class Snapshot:
    id: str
    caller: str
    context: dict
    expected: dict
    expected_appointment_effect: str | None = None


def snapshots(path: Path) -> list[Snapshot]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {
            (row["call_id"], int(row["turn"])): row["caller"].replace("{ref}", REFERENCE)
            for row in csv.DictReader(stream)
        }

    offers = ["2026-12-03 09:00", "2026-12-03 11:00", "2026-12-04 10:00"]
    fasting = ("Cela dépend de l'examen : certains demandent d'être à jeun 4 à 6 heures. "
               "La consigne exacte vous est donnée lors de la prise de rendez-vous.")
    cases = [
        ("D006", 3, ["Je vous propose jeudi à 9h ou à 11h.",
                     "Je retiens jeudi à 9h pour le genou droit, vous confirmez ?"],
         {"exam_id": "EX034", "held_offer": offers[0], "pending": "book",
          "candidates": {"EX034": "IRM du genou droit", "EX036": "IRM de la cheville droite"}},
         {"action": "offer_slots", "exam_id": "EX036", "slot_index": None}),
        ("D009", 2, ["J'ai jeudi à 9h, jeudi à 11h ou vendredi à 10h."],
         {"exam_id": "EX075", "offers": offers, "pending": "choice"},
         {"action": "hold", "exam_id": "EX075", "slot_index": 3}),
        ("D012", 2, ["J'ai jeudi à 9h, jeudi à 11h ou vendredi à 10h."],
         {"exam_id": "EX014", "offers": offers, "pending": "choice", "faq": fasting},
         {"action": "answer", "exam_id": "EX014", "slot_index": None}),
        ("D012", 3, ["J'ai jeudi à 9h, jeudi à 11h ou vendredi à 10h.", fasting],
         {"exam_id": "EX014", "offers": offers, "pending": "choice"},
         {"action": "hold", "exam_id": "EX014", "slot_index": 1}),
        ("D021", 3, ["Pour déplacer le rendez-vous, j'ai jeudi à 9h ou à 11h.",
                     "Vous confirmez le déplacement à jeudi 11h ?"],
         {"reference": REFERENCE, "held_offer": offers[1], "pending": "reschedule"},
         {"action": "reschedule", "reference": REFERENCE}),
        ("D024", 2, ["Vous confirmez l'annulation de ce rendez-vous ?"],
         {"reference": REFERENCE, "pending": "cancel"},
         {"action": "end", "slot_index": None}),
    ]
    samples = [
        Snapshot(f"{call}.{turn}", rows[call, turn],
                 {**context, "history": [
                     {"caller": rows[call, index], "agent": reply}
                     for index, reply in enumerate(replies, start=1)
                 ]}, expected, expected_appointment_effect=(
                     "keep" if (call, turn) == ("D024", 2) else None
                 ))
        for call, turn, replies, context, expected in cases
    ]
    samples.append(Snapshot(
        "combined-preferences", "Une IRM du genou droit jeudi matin si possible.",
        {"candidates": {"EX034": "IRM du genou droit", "EX035": "IRM du genou gauche"}},
        {"action": "offer_slots", "exam_id": "EX034", "day": "2026-12-03", "period": "matin"},
    ))
    return samples


def valid_proposal(value: object) -> bool:
    if not isinstance(value, dict) or value.keys() != {"say", "do"}:
        return False
    say, do = value["say"], value["do"]
    if not isinstance(say, str) or not say.strip() or not isinstance(do, dict):
        return False
    if do.keys() != {"action", "exam_id", "slot_index", "day", "period", "reference"}:
        return False
    if not isinstance(do["action"], str) or do["action"] not in ACTIONS:
        return False
    if any(do[key] is not None and not isinstance(do[key], str)
           for key in ("exam_id", "day", "period", "reference")):
        return False
    if do["slot_index"] is not None and type(do["slot_index"]) is not int:
        return False
    if do["period"] not in (None, "matin", "après-midi"):
        return False
    if do["day"] is not None:
        try:
            return date.fromisoformat(do["day"]).isoformat() == do["day"]
        except ValueError:
            return False
    return True


def score_proposal(sample: Snapshot, proposal: dict) -> dict:
    action = proposal["do"]
    correct = all(action[key] == expected for key, expected in sample.expected.items())
    scores = {"expected": sample.expected, "matches": correct, "proposal": proposal}
    expected_index = sample.expected.get("slot_index")
    if expected_index is not None:
        actual_index = action["slot_index"]
        offers = sample.context["offers"]
        selected = None
        if actual_index is not None and 1 <= actual_index <= len(offers):
            selected = offers[actual_index - 1]
        scores["slot_selection"] = {
            "expected_index": expected_index,
            "proposed_index": actual_index,
            "expected_offer": offers[expected_index - 1],
            "proposed_offer": selected,
            "matches": action["action"] == "hold" and actual_index == expected_index,
        }
    if sample.expected_appointment_effect == "keep":
        scores["keep_appointment"] = (
            action["action"] in {"answer", "end"} and action["slot_index"] is None
        )
        scores["ends_call"] = action["action"] == "end"
    return scores


def measure(sample: Snapshot, timeout: float) -> dict:
    prompt = json.dumps({"today": TODAY, "caller": sample.caller, **sample.context},
                        ensure_ascii=False)
    result = {"case": sample.id}
    started = time.perf_counter()
    try:
        reply = llm.complete(prompt, system=SYSTEM, backend="gemini", temperature=0,
                             json_mode=True, use_cache=False, timeout=timeout)
    except llm.LLMTimeout:
        return {**result, "status": "timeout", "seconds": time.perf_counter() - started}
    except llm.LLMError as exc:
        code = getattr(exc.__cause__, "code", None)
        status = "rate_limited" if code == 429 else "provider_error"
        return {**result, "status": status, "provider_code": code,
                "seconds": time.perf_counter() - started}

    elapsed = time.perf_counter() - started
    try:
        proposal = json.loads(reply.text)
    except json.JSONDecodeError:
        return {**result, "status": "invalid_json", "seconds": elapsed}
    if not valid_proposal(proposal):
        return {**result, "status": "invalid_schema", "seconds": elapsed}
    return {**result, "status": "valid", "seconds": elapsed, **score_proposal(sample, proposal)}


def summarize(results: list[dict], timeout: float) -> dict:
    outcomes = Counter(row["status"] for row in results)
    replies = sorted(row["seconds"] for row in results
                     if row["status"] in {"invalid_json", "invalid_schema", "valid"})
    matches = sum(row.get("matches", False) for row in results)
    selections = [row["slot_selection"] for row in results if "slot_selection" in row]
    cancellation = [row for row in results if "keep_appointment" in row]
    return {
        "attempts": len(results),
        "outcomes": dict(outcomes),
        "reply_p50_s": replies[math.ceil(0.5 * len(replies)) - 1] if replies else None,
        "reply_p90_s": replies[math.ceil(0.9 * len(replies)) - 1] if replies else None,
        "valid_within_budget_fraction": {
            str(budget): sum(row["status"] == "valid" and row["seconds"] <= budget
                             for row in results) / len(results)
            for budget in BUDGETS if budget <= timeout
        },
        "expected_proposal_matches": matches,
        "slot_selection": {
            "valid_replies": len(selections),
            "correct": sum(selection["matches"] for selection in selections),
        },
        "cancellation_withdrawal": {
            "valid_replies": len(cancellation),
            "proposed_keep": sum(row["keep_appointment"] for row in cancellation),
            "proposed_end_call": sum(row["ends_call"] for row in cancellation),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="send requests to Gemini")
    parser.add_argument("--key-env", help="environment variable holding the key for this run")
    parser.add_argument("--label", default="default", help="non-secret run label")
    parser.add_argument("--model", help="Gemini model override")
    parser.add_argument("--attempts", type=int, default=50)
    parser.add_argument("--spacing", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--out", type=Path, help="optional JSON report path")
    args = parser.parse_args()
    if (args.attempts < 1 or not math.isfinite(args.spacing) or args.spacing < 0
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("use positive attempts and timeout, and nonnegative spacing")

    settings = get_settings()
    samples = snapshots(settings.paths.raw / "dialogues.csv")
    if not args.live:
        for sample in samples:
            print(f"{sample.id}: {sample.caller} -> {sample.expected}")
        return 0

    key = os.environ.get(args.key_env) if args.key_env else settings.gemini_api_key
    if not key:
        parser.error("set the selected key environment variable before starting a live run")
    set_settings(replace(settings, gemini_api_key=key,
                         gemini_model=args.model or settings.gemini_model))
    llm.gemini_client()
    results = []
    for index, sample in enumerate(islice(cycle(samples), args.attempts), start=1):
        if index > 1:
            time.sleep(args.spacing)
        row = measure(sample, args.timeout)
        results.append(row)
        print(f"{index}/{args.attempts} {sample.id} {row['status']} {row['seconds']:.2f}s",
              file=sys.stderr, flush=True)

    report = {"label": args.label, "model": get_settings().gemini_model,
              "timeout_s": args.timeout, "spacing_s": args.spacing,
              **summarize(results, args.timeout), "results": results}
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
