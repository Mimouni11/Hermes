"""Replay WP6 dialogue fixtures against a fresh temporary agenda per call."""

from __future__ import annotations

import argparse
import csv
import sys
import wave
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from hermes import pipeline  # noqa: E402
from hermes.book import agenda  # noqa: E402
from hermes.config import get_settings  # noqa: E402
from hermes.infra import embeddings, vector_store  # noqa: E402
from hermes.state import Action  # noqa: E402
from scripts.agenda import build_agenda  # noqa: E402
from scripts.faq import build_faq_index  # noqa: E402
from scripts.intent import build_intent_index  # noqa: E402

END_STATES = {"booked", "rescheduled", "cancelled", "transferred", "declined", "abandoned"}


@dataclass(frozen=True)
class Row:
    number: int
    caller: str
    action: str
    exam: str
    end_state: str
    expect_ref: str
    shape: str


def load_fixture(path: Path) -> dict[str, list[Row]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"call_id", "turn", "caller"} <= set(reader.fieldnames or ()):
            raise ValueError("fixture needs call_id, turn and caller columns")
        groups: dict[str, list[Row]] = {}
        for record in reader:
            if None in record:
                raise ValueError(f"unexpected fields at CSV line {reader.line_num}")
            fields = {key: (value or "").strip() for key, value in record.items()}
            call_id = fields["call_id"]
            number = int(fields["turn"])
            if not call_id or number < 1 or not fields["caller"]:
                raise ValueError(f"invalid call id, turn number or caller at CSV line {reader.line_num}")
            row = Row(number, fields["caller"], fields.get("expect_action", ""),
                      fields.get("expect_exam", ""), fields.get("end_state", ""),
                      fields.get("expect_ref", ""), fields.get("shape", ""))
            if row.action and row.action not in {action.value for action in Action}:
                raise ValueError(f"{call_id} turn {number}: unknown action {row.action}")
            if row.end_state and row.end_state not in END_STATES:
                raise ValueError(f"{call_id} turn {number}: unknown end state {row.end_state}")
            if row.expect_ref not in ("", "yes", "no"):
                raise ValueError(f"{call_id} turn {number}: expect_ref must be yes or no")
            groups.setdefault(call_id, []).append(row)
    if not groups:
        raise ValueError("empty fixture")
    for call_id, rows in groups.items():
        rows.sort(key=lambda row: row.number)
        if [row.number for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"{call_id}: turn numbers must be consecutive")
        if any(row.end_state or row.expect_ref for row in rows[:-1]):
            raise ValueError(f"{call_id}: put end_state and expect_ref on the last turn")
    return groups


@contextmanager
def local_index(use_local: bool) -> Iterator[None]:
    if not use_local:
        vector_store.require_server()
        yield
        return

    from qdrant_client import QdrantClient

    settings = get_settings()
    intents = build_intent_index.load_rows(settings.paths.raw / "intents.csv")
    faq = build_faq_index.load_points(settings.paths.raw / "faq.csv")
    with closing(QdrantClient(":memory:")) as client, vector_store.using_client(client):
        for name, items, texts, keys in (
            (settings.intent_collection, intents, [row["text"] for row in intents],
             [row["id"] for row in intents]),
            (settings.faq_collection, faq, [build_faq_index.embedded_text(row, "question") for row in faq],
             [str(index) for index in range(len(faq))]),
        ):
            print(f"Indexing {len(items)} examples for {name}…", flush=True)
            vectors = embeddings.encode(texts)
            vector_store.ensure_collection(name, vectors.shape[1])
            vector_store.upsert(name, vectors, items, keys=keys)
        yield


def seed_agenda(path: Path, today: date, exams_csv: Path) -> None:
    agenda.init_db(path)
    rooms = build_agenda.build_rooms()
    slots = build_agenda.generate_slots(
        rooms, build_agenda.slot_lengths(exams_csv), build_agenda.next_monday(today),
    )
    with closing(agenda.connect(path)) as conn, agenda.transaction(conn):
        build_agenda.seed_rooms(conn, rooms)
        build_agenda.insert_slots(conn, slots, prebook=0, seed=7)


def silent_clip(path: Path) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(64000))


def appointment_state(reference: str | None) -> tuple[str | None, str | None]:
    if reference is None:
        return None, None
    with closing(agenda.connect()) as conn:
        row = conn.execute("SELECT status, slot_id FROM appointments WHERE ref_code = ?",
                           (reference,)).fetchone()
    return (row["status"], row["slot_id"]) if row else (None, None)


def replay(
    rows: list[Row], silence: Path, *, live: bool,
) -> tuple[str, list[str]]:
    state = pipeline.start_call()
    reference = None
    original_slot = None
    if any("{ref}" in row.caller for row in rows):
        first_offer = agenda.find_slots("EX034", limit=1)[0]
        reference = agenda.confirm_booking(first_offer.slot_id, first_offer.exam_id, "Appel de test")
        original_slot = first_offer.slot_id
    original_reference = reference

    divergences = []
    last = None
    try:
        for row in rows:
            if last and last.end_call:
                divergences.append(f"turn {row.number}: call already ended")
                break
            text = row.caller.replace("{ref}", reference or "")
            if text == "<inaudible>":
                last = pipeline.run_turn(silence, state, speak=False, use_llm=live)
            else:
                last = pipeline.run_text_turn(text, state, use_llm=live)
            action = last.action.value if last.action else None
            if row.action and row.action != action:
                divergences.append(f"turn {row.number}: action expected {row.action}, got {action}")
            if row.exam and row.exam != last.exam_id:
                divergences.append(f"turn {row.number}: exam expected {row.exam}, got {last.exam_id}")
            reference = last.appointment_id or reference
            if last.error:
                divergences.append(f"turn {row.number}: {last.error}")

        status, slot = appointment_state(reference)
        if state.escalated:
            actual = "transferred"
        elif status == "confirmed" and original_slot is None:
            actual = "booked"
        elif status == "confirmed" and slot != original_slot:
            actual = "rescheduled"
        elif status == "cancelled":
            actual = "cancelled"
        else:
            actual = "declined" if last and last.end_call else "abandoned"

        expected = rows[-1]
        if expected.end_state and expected.end_state != actual:
            divergences.append(f"turn {expected.number}: outcome expected {expected.end_state}, got {actual}")
        if expected.expect_ref and (status == "confirmed") != (expected.expect_ref == "yes"):
            divergences.append(f"turn {expected.number}: active reference expected {expected.expect_ref}")
        if original_reference and original_reference != reference:
            divergences.append(f"turn {expected.number}: original reference changed")
        with closing(agenda.connect()) as conn:
            written = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        if written != int(bool(original_reference or status == "confirmed")):
            divergences.append(f"turn {expected.number}: unexpected number of agenda records ({written})")
        if last and last.end_call and agenda.counts_by_status().get("held", 0):
            divergences.append(f"turn {last.turn_index}: hold still present after end of call")
        return actual, divergences
    finally:
        pipeline.end_call(state, outcome="replay_finished")


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=settings.paths.raw / "dialogues.csv")
    parser.add_argument("--case", action="append", help="replay a single call ID; repeat to select more")
    parser.add_argument("--today", type=date.fromisoformat, default=date(2026, 11, 28))
    parser.add_argument("--preview", action="store_true", help="validate the CSV and exit before replay")
    parser.add_argument("--local-index", action="store_true", help="build temporary in-memory Qdrant indexes")
    parser.add_argument("--live", action="store_true", help="send fixture utterances to the configured LLM")
    args = parser.parse_args()

    try:
        calls = load_fixture(args.fixture)
        if args.case:
            calls = {case: calls[case] for case in args.case}
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{len(calls)} calls, {sum(map(len, calls.values()))} turns from {args.fixture.name}", flush=True)
    if args.preview:
        return 0

    exams = settings.paths.raw / "exams.csv"
    old_db, old_exams = agenda.DB_PATH, agenda.EXAMS_CSV
    totals: Counter[str] = Counter()
    passed: Counter[str] = Counter()
    with TemporaryDirectory(prefix="hermes-dialogues-") as directory:
        work = Path(directory)
        seed, silence = work / "seed.db", work / "silence.wav"
        seed_agenda(seed, args.today, exams)
        silent_clip(silence)
        needs_index = any(row.caller != "<inaudible>" for rows in calls.values() for row in rows)
        indexes = local_index(args.local_index) if needs_index else nullcontext()
        try:
            with indexes, agenda.frozen_clock(datetime.combine(args.today, time(9))):
                for number, (call_id, rows) in enumerate(calls.items(), start=1):
                    db = work / f"call-{number}.db"
                    copyfile(seed, db)
                    agenda.configure(db_path=db, exams_csv=exams)
                    actual, divergences = replay(rows, silence, live=args.live)
                    shape = rows[0].shape or "unlabelled"
                    totals[shape] += 1
                    passed[shape] += not divergences
                    print(f"{call_id} {shape}: {actual} {'FAIL' if divergences else 'PASS'}", flush=True)
                    for divergence in divergences:
                        print(f"  {divergence}", flush=True)
        finally:
            agenda.configure(old_db, old_exams)
    for shape, count in sorted(totals.items()):
        print(f"{shape}: {passed[shape]}/{count}")
    print(f"Total: {passed.total()}/{totals.total()} calls passed")
    return int(passed.total() != totals.total())


if __name__ == "__main__":
    raise SystemExit(main())
