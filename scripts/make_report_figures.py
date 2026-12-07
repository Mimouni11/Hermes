"""Build the report's figures from the evaluation CSVs in `reports/`.

    uv run python scripts/make_report_figures.py

Every figure is written as PDF into `report/figures/`, because the report is
LaTeX and a vector figure in a vector document does not get resampled.

**Nothing here invents a number.** Each function reads one CSV from
`reports/`, says so in its docstring, and skips with a message if the file is
absent. A figure that cannot be built is not drawn with placeholder data — it
is left out, and the report carries a `\\todo` where it would have gone.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = ROOT / "report" / "figures"

#: One typeface and one palette across every figure, so the report does not
#: look like it was assembled from four different documents.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

INK = "#1f2a37"
ACCENT = "#2563eb"
WARN = "#b45309"
CALM = "#0f766e"


def read_csv(name: str) -> list[dict[str, str]] | None:
    path = REPORTS / name
    if not path.is_file():
        print(f"  skipped: {path.relative_to(ROOT)} is not there")
        return None
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / name
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.relative_to(ROOT)}")


# --------------------------------------------------------------------------
# Figure 1 — where the STT falls over
# --------------------------------------------------------------------------

def figure_stt_wer() -> None:
    """WER against the noise tier. Source: reports/stt_results.csv.

    The `small` model only, raw variant, because that is what ships and the
    normalised variant was measured and found to be within noise.
    """
    rows = read_csv("stt_results.csv")
    if rows is None:
        return

    by_source: dict[str, list[float]] = defaultdict(list)
    snr: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("model") != "small" or row.get("variant") not in ("raw", ""):
            continue
        try:
            wer = float(row["wer"])
        except (KeyError, ValueError):
            continue
        label = row.get("bucket") or row.get("source") or "?"
        by_source[label].append(wer)
        try:
            snr[label].append(float(row["snr_estimate_db"]))
        except (KeyError, ValueError):
            pass

    if not by_source:
        print("  skipped: no `small` rows in stt_results.csv")
        return

    # Ordered by measured SNR, so the x axis is the physical story rather
    # than alphabetical order.
    labels = sorted(by_source, key=lambda k: -(sum(snr[k]) / len(snr[k]) if snr[k] else 0))
    means = [sum(by_source[k]) / len(by_source[k]) for k in labels]
    counts = [len(by_source[k]) for k in labels]

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    bars = ax.bar(range(len(labels)), means,
                  color=[WARN if m >= 0.5 else ACCENT for m in means], width=0.62)
    ax.axhline(0.5, color=INK, lw=0.8, ls="--")
    ax.annotate("WER 0,5 : un mot sur deux", xy=(len(labels) - 0.4, 0.52),
                ha="right", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{k}\n(n={n})" for k, n in zip(labels, counts)], fontsize=7.5)
    ax.set_ylabel("WER moyen")
    ax.set_title("Dégradation du WER avec le bruit (modèle small)")
    for bar, mean in zip(bars, means):
        ax.annotate(f"{mean:.3f}".replace(".", ","),
                    xy=(bar.get_x() + bar.get_width() / 2, mean),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
    save(fig, "stt_wer_par_bruit.pdf")


# --------------------------------------------------------------------------
# Figure 2 — how well the frustration model separates the two classes
# --------------------------------------------------------------------------

def figure_frustration_separation() -> None:
    """Out-of-fold probabilities by label. Source: reports/frustration_eval.csv.

    The thresholds are drawn on it because the saturation is the finding: the
    probabilities pile up at both ends and the decisions all happen in a thin
    band, which is why a row at 0.597 is uncomfortable.
    """
    rows = read_csv("frustration_eval.csv")
    if rows is None:
        return

    calm, frustrated = [], []
    for row in rows:
        try:
            prob = float(row["mean_prob"])
        except (KeyError, ValueError):
            continue
        (frustrated if row.get("label") in ("1", "frustrated", "true")
         else calm).append(prob)

    if not (calm or frustrated):
        print("  skipped: no probabilities in frustration_eval.csv")
        return

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    bins = [i / 20 for i in range(21)]
    ax.hist(calm, bins=bins, color=CALM, alpha=0.75, label=f"calme (n={len(calm)})")
    ax.hist(frustrated, bins=bins, color=WARN, alpha=0.75,
            label=f"frustré (n={len(frustrated)})")
    for tau, name in ((0.62, r"$\tau_{soft}=0{,}62$"), (0.98, r"$\tau_{hard}=0{,}98$")):
        ax.axvline(tau, color=INK, lw=0.9, ls="--")
        ax.annotate(name, xy=(tau, ax.get_ylim()[1] * 0.92), xytext=(-4, 0),
                    textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    ax.set_xlabel("probabilité hors-pli")
    ax.set_ylabel("nombre de tours")
    ax.set_title("Séparation des classes et seuils retenus")
    ax.legend(frameon=False, fontsize=7.5)
    save(fig, "frustration_separation.pdf")


# --------------------------------------------------------------------------
# Figure 3 — what the gazetteer resolves, per modality
# --------------------------------------------------------------------------

#: How the CSV spells each outcome, and how the report says it in French.
_OUTCOMES = {
    "correct": ("examen résolu", CALM),
    "clarified": ("question posée, attendue", ACCENT),
    "withheld": ("question posée", "#94a3b8"),
    "premature": ("résolu trop tôt", WARN),
    "wrong": ("examen faux", "#be123c"),
}


def figure_exam_outcomes() -> None:
    """Outcome mix per test set. Source: reports/exam_eval.csv.

    Per set rather than per modality: `expected` holds exam identifiers, not
    modalities, so a per-modality split would need the catalogue joined in —
    and `exam_eval.md` already carries that table. What a figure adds here is
    the *shape* of the answer, and the shape is the finding: the red band is
    absent from T2, T3 and T4 entirely.
    """
    rows = read_csv("exam_eval.csv")
    if rows is None:
        return

    tally: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        tier = (row.get("tier") or "").strip()
        outcome = (row.get("outcome") or "").strip()
        if tier and outcome:
            tally[tier][outcome] += 1

    if not tally:
        print("  skipped: exam_eval.csv has no tier/outcome pairs")
        return

    labels = [t for t in ("T1", "T2", "T3", "T4") if t in tally]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    bottom = [0.0] * len(labels)
    for kind, (french, colour) in _OUTCOMES.items():
        heights = [tally[t].get(kind, 0) for t in labels]
        if not any(heights):
            continue
        ax.barh(labels, heights, left=bottom, label=french, color=colour, height=0.6)
        bottom = [b + h for b, h in zip(bottom, heights)]
    ax.set_xlabel("nombre de demandes")
    ax.set_title("Issue de l'identification d'examen, par jeu (gazetteer seul)")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
    save(fig, "exam_issues_par_jeu.pdf")


def main() -> int:
    print(f"figures -> {FIGURES.relative_to(ROOT)}")
    for build in (figure_stt_wer, figure_frustration_separation,
                  figure_exam_outcomes):
        print(f"{build.__name__}:")
        try:
            build()
        except Exception as exc:  # noqa: BLE001 - one bad figure is not fatal
            print(f"  FAILED: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
