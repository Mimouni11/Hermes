"""Average the TTS listening test. Reads reports/tts_listening.csv.

    uv run python scripts/score_tts.py

Writes `reports/tts_listening.md`. The form and the instructions given to the
listeners are in `report/tts_listening_form.md`.

Cahier des charges, projet 3, §6.1: a 1--5 grid, at least five listeners, mean
at least 3.5.

Reports the two axes separately and never averages them together. A voice can
be perfectly intelligible and plainly synthetic -- which is the expected result
for Piper -- and a single mean would hide exactly that, by letting a good
intelligibility score carry a poor naturalness one past the threshold.

Also reports the per-listener means, because five listeners is few enough that
one who understood the task differently moves the overall figure, and the only
way to see that is to look at them one by one.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "tts_listening.csv"
OUT = ROOT / "reports" / "tts_listening.md"

AXES = (("intelligibilite", "intelligibilité"), ("naturel", "naturel"))

#: The brief's bar, on each axis independently.
TARGET = 3.5

#: The brief asks for at least five listeners.
MIN_LISTENERS = 5


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def fr(value: float | None, places: int = 2) -> str:
    """French decimal comma, and an em dash rather than a fake zero."""
    return "—" if value is None else f"{value:.{places}f}".replace(".", ",")


def main() -> int:
    if not SOURCE.is_file():
        raise SystemExit(
            f"missing {SOURCE.relative_to(ROOT)}.\n"
            "Fill the grid in report/tts_listening_form.md first — this script\n"
            "averages a real campaign and will not invent one."
        )

    with open(SOURCE, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    scores: dict[str, list[float]] = {axis: [] for axis, _ in AXES}
    per_clip: dict[str, dict[str, list[float]]] = {}
    per_listener: dict[str, dict[str, list[float]]] = {}
    skipped = 0

    for row in rows:
        clip = (row.get("extrait") or "").strip()
        who = (row.get("auditeur") or "").strip()
        if not clip or not who:
            skipped += 1
            continue
        for axis, _ in AXES:
            raw = (row.get(axis) or "").strip().replace(",", ".")
            if not raw:
                continue
            try:
                value = float(raw)
            except ValueError:
                skipped += 1
                continue
            if not 1 <= value <= 5:
                print(f"  ignoré, hors échelle 1–5 : {who} extrait {clip} {axis}={raw}")
                skipped += 1
                continue
            scores[axis].append(value)
            per_clip.setdefault(clip, {a: [] for a, _ in AXES})[axis].append(value)
            per_listener.setdefault(who, {a: [] for a, _ in AXES})[axis].append(value)

    listeners = len(per_listener)
    lines = [
        "# Test d'écoute — synthèse vocale Piper",
        "",
        "Généré par `scripts/score_tts.py` depuis `reports/tts_listening.csv`.",
        f"Grille 1–5, cible $\\geq$ {fr(TARGET, 1)} par axe",
        "(cahier des charges, projet 3, §6.1).",
        "",
        f"{listeners} auditeurs, {len(rows) - skipped} notes retenues"
        + (f", {skipped} ignorées." if skipped else "."),
        "",
    ]

    if listeners < MIN_LISTENERS:
        lines += [
            f"> **Campagne incomplète : {listeners} auditeurs sur "
            f"{MIN_LISTENERS} demandés.** Les moyennes ci-dessous ne satisfont",
            "> pas la condition du cahier des charges et ne doivent pas être",
            "> citées comme un résultat.",
            "",
        ]

    lines += ["| axe | moyenne | écart-type | n | cible atteinte |",
              "|---|---:|---:|---:|---|"]
    for axis, french in AXES:
        values = scores[axis]
        average = mean(values)
        spread = statistics.stdev(values) if len(values) > 1 else None
        met = "—" if average is None else ("oui" if average >= TARGET else "**non**")
        lines.append(
            f"| {french} | {fr(average)} | {fr(spread)} | {len(values)} | {met} |"
        )

    lines += ["", "## Par extrait", "",
              "| extrait | intelligibilité | naturel | n |", "|---|---:|---:|---:|"]
    for clip in sorted(per_clip, key=lambda c: (len(c), c)):
        axes = per_clip[clip]
        n = max(len(axes[a]) for a, _ in AXES)
        lines.append(f"| {clip} | {fr(mean(axes['intelligibilite']))} "
                     f"| {fr(mean(axes['naturel']))} | {n} |")

    lines += ["", "## Par auditeur", "",
              "Cinq auditeurs, c'est assez peu pour qu'un seul qui a compris la",
              "consigne autrement déplace la moyenne. La seule façon de le voir",
              "est de les regarder un par un.", "",
              "| auditeur | intelligibilité | naturel |", "|---|---:|---:|"]
    for who in sorted(per_listener):
        axes = per_listener[who]
        lines.append(f"| {who} | {fr(mean(axes['intelligibilite']))} "
                     f"| {fr(mean(axes['naturel']))} |")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
