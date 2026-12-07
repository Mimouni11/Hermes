"""Gazetteer alone against gazetteer + LLM, on the same denominator.

    uv run python scripts/exams/combine_exam_eval.py

Writes `reports/exam_combined.md`. Reads only the two CSVs that already exist:
`reports/exam_eval.csv` (the gazetteer, no model called) and
`reports/exam_llm_eval.csv` (the fallback runs).

**The denominator is the whole point.** `exam_eval.md` and `exam_llm_eval.md`
count different things on purpose — one is every labelled request, the other is
only the cases the fallback is allowed to touch — and the brief asks for a
top-1 that compares the two. So both columns here are over *labelled requests
in the set*, and the LLM column is the gazetteer's correct answers plus the
recoveries the model actually produced. Nothing is rescaled.

Only the quality run is used for recoveries. The availability run deliberately
times calls out, so counting it as accuracy would measure the free tier's
latency rather than the method.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

#: The sets written by hand or replayed from real transcripts. T1 is a
#: hold-out construction over the catalogue, so it answers a different
#: question and is reported separately rather than folded in.
CALLER_SETS = ("T2", "T3", "T4")


def read(name: str) -> list[dict[str, str]]:
    path = REPORTS / name
    if not path.is_file():
        raise SystemExit(f"missing {path.relative_to(ROOT)} — run the eval first")
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def labelled(row: dict[str, str]) -> bool:
    """Whether this request has an expected exam at all.

    Rows with no `expected` are the ones written to check that the bot asks a
    question, and they cannot contribute to a top-1.
    """
    return bool((row.get("expected") or "").strip())


def main() -> int:
    gaz = read("exam_eval.csv")
    llm = read("exam_llm_eval.csv")

    # Gazetteer: labelled requests, and how many it resolved correctly.
    total: dict[str, int] = defaultdict(int)
    correct: dict[str, int] = defaultdict(int)
    wrong: dict[str, int] = defaultdict(int)
    for row in gaz:
        tier = (row.get("tier") or "").strip()
        if not labelled(row):
            continue
        total[tier] += 1
        if (row.get("outcome") or "") == "correct":
            correct[tier] += 1
        elif (row.get("outcome") or "") == "wrong":
            wrong[tier] += 1

    # LLM: the quality run only, and only rows carrying a label.
    asked: dict[str, int] = defaultdict(int)
    recovered: dict[str, int] = defaultdict(int)
    llm_wrong: dict[str, int] = defaultdict(int)
    for row in llm:
        if (row.get("run") or "").strip() not in ("quality", ""):
            continue
        tier = (row.get("tier") or "").strip()
        asked[tier] += 1
        expected = (row.get("expected") or "").strip()
        got = (row.get("llm_id") or "").strip()
        if not expected or not got:
            continue
        if got in expected.split("|"):
            recovered[tier] += 1
        else:
            llm_wrong[tier] += 1

    lines: list[str] = [
        "# WP4 — gazetteer seul contre gazetteer + LLM",
        "",
        "Généré par `scripts/exams/combine_exam_eval.py` depuis",
        "`reports/exam_eval.csv` et `reports/exam_llm_eval.csv`.",
        "",
        "Les deux colonnes de top-1 portent sur **le même dénominateur** : les",
        "demandes étiquetées du jeu. La colonne LLM ajoute aux réponses du",
        "gazetteer les examens que le modèle a effectivement récupérés, sans",
        "remise à l'échelle. Seule la passe de qualité est comptée : la passe de",
        "disponibilité fait expirer les appels exprès.",
        "",
        "| jeu | étiquetées | top-1 gazetteer | top-1 gazetteer+LLM | envoyées au LLM | faux (gaz.) | faux (LLM) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    sums = defaultdict(int)
    for tier in CALLER_SETS:
        n = total.get(tier, 0)
        if not n:
            continue
        g, r, a = correct.get(tier, 0), recovered.get(tier, 0), asked.get(tier, 0)
        sums["n"] += n
        sums["g"] += g
        sums["r"] += r
        sums["a"] += a
        sums["gw"] += wrong.get(tier, 0)
        sums["lw"] += llm_wrong.get(tier, 0)
        lines.append(
            f"| {tier} | {n} | {g}/{n} ({100*g/n:.0f} %) | "
            f"{g+r}/{n} ({100*(g+r)/n:.0f} %) | {a} ({100*a/n:.0f} %) | "
            f"{wrong.get(tier,0)} | {llm_wrong.get(tier,0)} |"
        )

    if sums["n"]:
        n, g, r, a = sums["n"], sums["g"], sums["r"], sums["a"]
        lines.append(
            f"| **T2–T4** | **{n}** | **{g}/{n} ({100*g/n:.0f} %)** | "
            f"**{g+r}/{n} ({100*(g+r)/n:.0f} %)** | **{a} ({100*a/n:.0f} %)** | "
            f"**{sums['gw']}** | **{sums['lw']}** |"
        )

    t1_n, t1_g = total.get("T1", 0), correct.get("T1", 0)
    t1_r, t1_a = recovered.get("T1", 0), asked.get("T1", 0)
    lines += [
        "",
        "## T1, à part",
        "",
        "T1 retire la requête de toutes les bases du catalogue avant le classement :",
        "c'est une construction de tenue à l'écart, pas une formulation d'appelant.",
        "Elle répond à une autre question et n'est pas fondue dans le tableau.",
        "",
    ]
    if t1_n:
        lines.append(
            f"| T1 | {t1_n} | {t1_g}/{t1_n} ({100*t1_g/t1_n:.0f} %) | "
            f"{t1_g+t1_r}/{t1_n} ({100*(t1_g+t1_r)/t1_n:.0f} %) | "
            f"{t1_a} ({100*t1_a/t1_n:.0f} %) | {wrong.get('T1',0)} | "
            f"{llm_wrong.get('T1',0)} |"
        )
        lines.insert(len(lines) - 1,
                     "| jeu | étiquetées | top-1 gazetteer | top-1 gazetteer+LLM "
                     "| envoyées au LLM | faux (gaz.) | faux (LLM) |")
        lines.insert(len(lines) - 1, "|---|---:|---:|---:|---:|---:|---:|")

    out = REPORTS / "exam_combined.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
