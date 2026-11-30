"""Gradio bench for the call line.

Not a demo page — a bench. Every stage shows its working, so a turn that goes
wrong can be traced to the stage that did it rather than guessed at: the
quality gate's verdict and SNR, what Whisper actually heard and how confident
it was, which intent rule fired, what the FAQ retrieved and at what score, and
the reply Piper speaks.

Five tabs:

- **Appel complet** — dialogue multi-tour avec rendez-vous et réponses audio.
- **Tour d'appel** — an audio file or the microphone goes in, a spoken reply
  comes out, and every panel in between is visible.
- **Texte** — the same routing without speaking, for debugging retrieval.
- **Examens** — inspect exam identification, clarification and transfer.
- **Voix** — type a line and hear it, with the text expansion shown, because
  a reference code read as a word is a failure you can only hear.

The complete-call tab uses the pipeline. The other tabs expose individual stages.

    python app/gradio_app.py
"""

from __future__ import annotations

import sqlite3
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402

from hermes import pipeline  # noqa: E402
from hermes.book import agenda  # noqa: E402
from hermes.listen import audio_quality, lexicon, stt  # noqa: E402
from hermes.infra import embeddings, llm  # noqa: E402
from hermes.guard import escalation  # noqa: E402
from hermes.understand import exam_bot, faq_rag, intent_gate  # noqa: E402
from hermes.speak import tts  # noqa: E402
from hermes.config import get_settings  # noqa: E402
from hermes.state import DialogueState  # noqa: E402
from hermes.understand.intent_gate import Action, Intent  # noqa: E402

#: What the agent says when the intent is one the pipeline cannot serve yet.
NOT_BUILT_YET = {
    Intent.NEW_APPOINTMENT: (
        "J'ai bien compris que vous voulez un rendez-vous. La prise de "
        "rendez-vous se fait dans l'onglet Appel complet."
    ),
    Intent.EXISTING_APPOINTMENT: (
        "Pour modifier ou annuler un rendez-vous, ouvrez l'onglet Appel complet."
    ),
}


@dataclass
class Stage:
    """One stage's timing and its panel."""

    name: str
    seconds: float
    panel: str


@dataclass
class TurnReport:
    """Everything one turn produced, for the panels."""

    reply: str = ""
    audio: str | None = None
    stages: list[Stage] = field(default_factory=list)
    error: str = ""

    def add(self, name: str, seconds: float, panel: str) -> None:
        self.stages.append(Stage(name, seconds, panel))

    @property
    def total(self) -> float:
        return sum(s.seconds for s in self.stages)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def _bar(value: float, maximum: float = 1.0, width: int = 18) -> str:
    filled = int(round(max(0.0, min(value / maximum, 1.0)) * width))
    return "█" * filled + "·" * (width - filled)


def render_gate(report: audio_quality.AudioReport) -> str:
    """The quality gate's panel."""
    verdict = "✅ ok" if report.is_acceptable else f"🔁 repeat — {report.reason}"
    return (
        f"**{verdict}**\n\n"
        f"| | |\n|---|---|\n"
        f"| SNR estimé | {report.snr_db:.1f} dB `{_bar(report.snr_db, 40)}` |\n"
        f"| durée | {report.duration_s:.2f} s |\n"
        f"| niveau RMS | {audio_quality.dbfs(report.rms):.1f} dBFS |\n"
        f"| crête | {report.peak:.3f} |\n"
        f"| saturation | {report.clipping_ratio:.2%} |\n"
        f"| parole | {report.speech_ratio:.0%} |\n\n"
        f"_seuil configuré : {get_settings().min_snr_db} dB_"
    )


def render_stt(result: Any) -> str:
    """What Whisper heard, and how sure it was."""
    settings = get_settings()
    confident = result.confidence >= settings.min_confidence
    mark = "✅" if confident else "⚠️"
    return (
        f"### « {result.text} »\n\n"
        f"| | |\n|---|---|\n"
        f"| confiance | {mark} {result.confidence:.3f} "
        f"`{_bar(result.confidence)}` |\n"
        f"| no_speech | {result.no_speech_prob:.3f} |\n"
        f"| audio | {result.duration_s:.2f} s |\n"
        f"| décodage | {result.latency_s:.2f} s "
        f"({result.latency_s / max(result.duration_s, 1e-6):.2f}× temps réel) |\n"
        f"| modèle | {settings.stt_model_size} / {settings.stt_device}"
        f"/{settings.stt_compute_type} |\n\n"
        f"_seuil de confiance : {settings.min_confidence}_"
    )


def render_repair(result: Any) -> str:
    """What the lexicon changed, and what it suspects.

    Shown even when it did nothing, because "the transcript was clean" is
    information: it tells you the next stage saw exactly what Whisper wrote.
    """
    if not result.changed and not result.safety_flags:
        return "**lexique** — rien à corriger, aucun signalement"

    lines = ["**lexique**\n"]
    if result.changed:
        lines.append(f"> {result.repaired}\n")
        lines.append("| corrigé | → | score | règle |\n|---|---|---|---|")
        for edit in result.edits:
            lines.append(
                f"| `{edit.original}` | `{edit.replacement}` | "
                f"{edit.score:.2f} | {edit.rule} |"
            )
    if result.safety_flags:
        lines.append("\n⚠️ **termes de sécurité suspectés**\n")
        lines.append("| terme | entendu | score | source |\n|---|---|---|---|")
        for flag in result.safety_flags:
            lines.append(
                f"| {flag.term} | `{flag.matched}` | {flag.score:.2f} | "
                f"{flag.source} |"
            )
    return "\n".join(lines)


def render_intent(decision: intent_gate.IntentDecision) -> str:
    """Which layer decided, and on what numbers."""
    icons = {
        Action.ROUTE: "➡️",
        Action.CLARIFY: "❓",
        Action.REPHRASE: "🔁",
        Action.DECLINE: "🚫",
        Action.TRANSFER: "📞",
    }
    # A rule that fires before retrieval leaves no similarity and no
    # probability. Printing 0.000 would read as "scored zero" rather than
    # "never scored", which is the opposite of what the bench is for.
    short_circuited = not decision.neighbours and not decision.probabilities
    unscored = "_non évalué — décidé avant le classifieur_"

    lines = [
        f"### {icons.get(decision.action, '')} `{decision.intent.value}`"
        f" — {decision.action.value}",
        f"\n**règle déclenchée :** `{decision.reason}`\n",
        f"| | |\n|---|---|",
    ]
    if short_circuited:
        lines.append(f"| similarité (portée) | {unscored} |")
        lines.append(f"| probabilité (intention) | {unscored} |")
    else:
        lines.append(
            f"| similarité (portée) | {decision.score:.3f} "
            f"`{_bar(decision.score)}` |"
        )
        lines.append(
            f"| probabilité (intention) | {decision.probability:.3f} "
            f"`{_bar(decision.probability)}` |"
        )
        lines.append(f"| marge | {decision.margin:.3f} |")

    if decision.probabilities:
        lines.append("\n**probabilités du classifieur**\n")
        lines.append("| intention | p |\n|---|---|")
        for intent, p in sorted(
            decision.probabilities.items(), key=lambda kv: -kv[1]
        ):
            flag = " ⚠️" if (
                intent is Intent.MEDICAL_QUESTION
                and p >= get_settings().medical_probability_floor
            ) else ""
            lines.append(f"| {intent.value}{flag} | {p:.3f} `{_bar(p)}` |")

    if decision.neighbours:
        lines.append("\n**exemples les plus proches**\n")
        lines.append("| sim | intention | exemple |\n|---|---|---|")
        for n in decision.neighbours[:5]:
            lines.append(f"| {n.score:.3f} | {n.intent.value} | {n.text[:58]} |")

    return "\n".join(lines)


def render_faq(hits: list[faq_rag.Retrieved], accepted: bool) -> str:
    """What the FAQ returned, and whether it cleared the threshold."""
    settings = get_settings()
    if not hits:
        return "_aucune recherche FAQ pour cette intention_"

    header = (
        f"**{'✅ réponse retenue' if accepted else '❌ sous le seuil — transfert'}**"
        f"  _(seuil {settings.faq_accept_threshold})_\n\n"
        "| score | entrée | question indexée |\n|---|---|---|"
    )
    rows = [
        f"| {h.score:.3f} `{_bar(h.score)}` | `{h.faq_id}` | {h.entry.question[:52]} |"
        for h in hits
    ]
    body = "\n".join([header, *rows])
    if accepted:
        body += f"\n\n> {hits[0].entry.answer}"
    return body


def render_timing(report: TurnReport) -> str:
    """Where the seconds went, against the brief's 5-second budget."""
    budget = 5.0
    lines = [
        f"### {report.total:.2f} s au total "
        f"{'✅' if report.total <= budget else '⚠️ au-dessus du budget'}"
        f" _(cible : {budget:g} s)_\n",
        "| étape | durée |\n|---|---|",
    ]
    for stage in report.stages:
        share = stage.seconds / max(report.total, 1e-6)
        lines.append(
            f"| {stage.name} | {stage.seconds:.2f} s `{_bar(share)}` "
            f"{share:.0%} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The turn
# --------------------------------------------------------------------------

def route_and_reply(text: str, report: TurnReport) -> tuple[str, str, str]:
    """Run the gate and the FAQ on a transcript, returning the panels.

    The server is **not** checked up front. The medical rules and the length
    guard decide before anything touches the index, and that independence is
    worth keeping: a pacemaker question must still reach a human when the
    vector store is down. So the call is made first and a connection failure
    is translated afterwards, instead of being pre-empted.
    """
    started = time.perf_counter()
    try:
        decision = intent_gate.classify(text)
    except Exception as exc:  # noqa: BLE001 — translate, do not swallow
        from hermes.infra import vector_store

        if not vector_store.ping(force=True):
            settings = get_settings()
            raise RuntimeError(
                f"Qdrant ne répond pas sur {settings.qdrant_host}:"
                f"{settings.qdrant_port}. Démarrez-le :\n"
                "    docker compose up -d"
            ) from exc
        raise
    report.add("intention", time.perf_counter() - started, "")

    reply = intent_gate.reply_for(decision)
    hits: list[faq_rag.Retrieved] = []
    accepted = False

    if decision.action is Action.ROUTE and decision.intent is Intent.INFO:
        started = time.perf_counter()
        hits = faq_rag.search(text)
        report.add("FAQ", time.perf_counter() - started, "")

        started = time.perf_counter()
        spoken, source = faq_rag.spoken_answer(text)
        report.add(f"réponse ({source})", time.perf_counter() - started, "")
        accepted = spoken is not None
        reply = spoken or (
            "Je n'ai pas la réponse à cette question. Je vous passe "
            "quelqu'un qui pourra vous renseigner."
        )
    elif decision.action is Action.ROUTE:
        reply = NOT_BUILT_YET.get(decision.intent, "")

    return reply, render_intent(decision), render_faq(hits, accepted)


def on_audio(audio_path: str | None, enforce_gate: bool, speak: bool):
    """Run one full audio turn and fill every panel."""
    blank = ("", None, "", "", "", "")
    if not audio_path:
        return ("_déposez un fichier audio ou enregistrez un tour_",
                None, "", "", "", "")

    report = TurnReport()
    try:
        started = time.perf_counter()
        samples, rate = audio_quality.load_audio(audio_path)
        quality = audio_quality.check_samples(samples, rate)
        report.add("qualité", time.perf_counter() - started, "")
        gate_panel = render_gate(quality)

        if enforce_gate and not quality.is_acceptable:
            reply = audio_quality.retry_prompt(quality)
            audio = tts.synthesise(reply).path if speak else None
            return (
                f"**{reply}**\n\n_(le portier a arrêté le tour ici)_",
                str(audio) if audio else None,
                gate_panel,
                "_non transcrit : le portier a rejeté l'audio_",
                "", render_timing(report),
            )

        # load_model() caches by (backend, size). Constructing STT() here
        # instead would reload the weights on every single turn and bill the
        # load to the transcription timing — which is exactly what the first
        # run of this bench did: 10.3 s for 4.3 s of audio, against the 2.5 s
        # the evaluation measured.
        engine = stt.load_model()
        started = time.perf_counter()
        transcript = engine.transcribe_full(samples, rate)
        report.add("transcription", time.perf_counter() - started, "")

        # Repair sits between the transcriber and everything that reads it.
        # The WER figures are computed on `transcript.text`, never on this.
        started = time.perf_counter()
        fixed = lexicon.repair(transcript.text)
        report.add("lexique", time.perf_counter() - started, "")
        stt_panel = render_stt(transcript) + "\n\n" + render_repair(fixed)

        # A safety flag means a word was probably a safety term heard wrong.
        # It transfers, and the confirmation question explains why rather than
        # asserting the agent knows what was said.
        if fixed.safety_flags:
            reply = (
                lexicon.confirmation_question(fixed.safety_flags)
                + " Je vous passe quelqu'un pour vérifier."
            )
            audio = tts.synthesise(reply).path if speak else None
            return (
                f"**{reply}**",
                str(audio) if audio else None,
                gate_panel, stt_panel,
                "_arrêté par un signalement du lexique, avant le routage_",
                render_timing(report),
            )

        reply, intent_panel, faq_panel = route_and_reply(fixed.repaired, report)

        audio = None
        if speak and reply:
            started = time.perf_counter()
            audio = tts.synthesise(reply).path
            report.add("synthèse", time.perf_counter() - started, "")

        return (
            f"**{reply}**",
            str(audio) if audio else None,
            gate_panel, stt_panel, intent_panel + "\n\n---\n\n" + faq_panel,
            render_timing(report),
        )
    except Exception as exc:  # noqa: BLE001 — a bench shows the failure
        return (
            f"**Erreur : {type(exc).__name__}**\n\n```\n{exc}\n```\n\n"
            f"<details><summary>trace</summary>\n\n```\n"
            f"{traceback.format_exc()}\n```\n</details>",
            *blank[1:],
        )


def on_text(text: str, speak: bool):
    """Route a typed sentence, with no audio in."""
    if not (text or "").strip():
        return "_écrivez une phrase_", None, "", ""

    report = TurnReport()
    try:
        fixed = lexicon.repair(text)
        rule = escalation.check_transcript(text, fixed.repaired, fixed.safety_flags)
        reply, intent_panel, faq_panel = route_and_reply(fixed.repaired, report)
        intent_panel = render_repair(fixed) + "\n\n---\n\n" + intent_panel

        audio = None
        if speak and reply:
            started = time.perf_counter()
            audio = tts.synthesise(reply).path
            report.add("synthèse", time.perf_counter() - started, "")

        banner = (
            f"> ⚠️ règle médicale déterministe déclenchée : `{rule}`\n\n"
            if rule else ""
        )
        return (
            f"{banner}**{reply}**",
            str(audio) if audio else None,
            intent_panel + "\n\n---\n\n" + faq_panel,
            render_timing(report),
        )
    except Exception as exc:  # noqa: BLE001
        return (f"**Erreur : {type(exc).__name__}**\n\n```\n{exc}\n```",
                None, "", "")


def on_speak(text: str):
    """Synthesise a line and show what the voice was actually given."""
    if not (text or "").strip():
        return None, "_écrivez une phrase_"
    try:
        started = time.perf_counter()
        speech = tts.synthesise(text, use_cache=False)
        elapsed = time.perf_counter() - started
        return str(speech.path), (
            f"**écrit**\n\n```\n{text}\n```\n\n"
            f"**prononcé** _(après expansion)_\n\n```\n{speech.text}\n```\n\n"
            f"| | |\n|---|---|\n"
            f"| durée | {speech.duration_s:.2f} s |\n"
            f"| synthèse | {elapsed:.2f} s |\n"
            f"| moteur | {speech.backend} |\n"
            f"| fréquence | {speech.sample_rate} Hz |"
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"**Erreur : {type(exc).__name__}**\n\n```\n{exc}\n```"


def on_exam(text: str, use_llm: bool) -> tuple[str, list[list[str | float]], str, str]:
    """Show one exam decision, along with the evidence used by the matcher."""
    if not (text or "").strip():
        return "_Écrivez une demande d'examen._", [], "", ""

    started = time.perf_counter()
    try:
        index = exam_bot.get_index()
        result = exam_bot.identify(text, index=index, use_llm=use_llm)
    except RuntimeError as exc:
        return "**Impossible d'identifier l'examen.**", [], "", str(exc)

    elapsed = time.perf_counter() - started
    labels = {
        exam_bot.Status.MATCHED: "Examen identifié",
        exam_bot.Status.CLARIFY: "Précision nécessaire",
        exam_bot.Status.TRANSFER: "Transfert au secrétariat",
        exam_bot.Status.NOT_FOUND: "Examen introuvable",
    }
    summary = [f"### {labels[result.status]}"]
    if result.exam_id:
        summary.append(f"**{index.exams[result.exam_id].name}** (`{result.exam_id}`)")
    if result.question:
        summary.append(result.question)
    llm_status = "non sollicité" if use_llm else "désactivé"
    if result.used_llm:
        llm_status = "utilisé"
    summary.append(
        f"Motif `{result.reason.value}` · Score {result.score:.1f} · "
        f"Marge {result.margin:.1f} · LLM {llm_status} · {elapsed:.3f} s"
    )
    candidates = [
        [candidate.display, ", ".join(candidate.exam_ids), round(candidate.score, 1)]
        for candidate in result.candidates
    ]
    return "\n\n".join(summary), candidates, result.repaired, "\n".join(result.trace)


# --------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------

EXAMPLES_TEXT = [
    "Je voudrais un rendez-vous pour une IRM du genou droit.",
    "Vous êtes ouverts jusqu'à quelle heure le samedi ?",
    "J'ai un pacemaker, je peux faire l'IRM ?",
    "Est-ce que mon résultat est normal ?",
    "Comment récupérer mes résultats ?",
    "Je veux parler à quelqu'un.",
    "Je veux m'inscrire à la salle de sport.",
    "Je dois être à jeun pour l'échographie abdominale ?",
]

EXAMPLES_TTS = [
    "C'est confirmé. Votre IRM est le 2026-11-26 à 14h30. "
    "Votre code de référence est K7M2PQ.",
    "Il y a beaucoup de bruit autour de vous. Pouvez-vous répéter ?",
    "Je ne peux pas répondre aux questions médicales. Je vous passe quelqu'un.",
]

EXAMPLES_EXAM = [
    "IRM du genou droit",
    "IRM du genou",
    "Radiographie du rachis cervical ou radiographie du rachis cervical dynamique",
    "Coroscanner",
    "Je dois passer une radio des poumons",
]


#: The order the pipeline runs its stages in, which is the order they are
#: worth reading in. A stage missing from a turn's trace is simply skipped —
#: an audio-free turn has no `audio_quality`, a declined turn never reaches
#: `model`, and that absence is itself informative.
TRACE_STAGES: tuple[tuple[str, str], ...] = (
    ("audio_quality", "1 · Portier qualité"),
    ("stt", "2 · Transcription"),
    ("repair", "3 · Réparation lexicale"),
    ("safety", "4 · Règles médicales (avant le modèle)"),
    ("intent_gate", "5 · Portier d'intention"),
    ("final_routing", "5b · Routage retenu"),
    ("frustration", "6 · Frustration"),
    ("faq", "7 · Recherche FAQ"),
    ("exam", "8 · Identification d'examen"),
    ("model", "9 · Appel au modèle"),
    ("proposal", "10 · Proposition du modèle"),
    ("proposal_safety", "11 · Règles médicales (après le modèle)"),
    ("appointment_lookup", "12 · Recherche de rendez-vous"),
    ("agenda", "13 · Agenda — validé puis appliqué"),
    ("agenda_rejection", "13 · Agenda — refusé par Python"),
    ("agenda_refresh", "13b · Agenda — nouvelles disponibilités"),
    ("result", "14 · Résultat du tour"),
)

#: Fields long enough to deserve a code fence rather than a table row.
_TRACE_BLOCKS = ("system", "prompt", "raw_response", "reply", "text", "repaired")


def _trace_scalar(value: Any) -> str:
    """One trace value as a single line."""
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(_trace_scalar(item) for item in value) if value else "—"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_trace_scalar(v)}" for k, v in value.items()) or "—"
    if value is None or value == "":
        return "—"
    return str(value)


def _trace_section(title: str, data: Any) -> list[str]:
    """Render one stage: scalars as a list, long strings as fenced blocks."""
    lines = [f"#### {title}", ""]
    if not isinstance(data, dict):
        lines += [f"`{_trace_scalar(data)}`", ""]
        return lines

    blocks: list[tuple[str, str]] = []
    for key, value in data.items():
        if key in _TRACE_BLOCKS and isinstance(value, str) and value.strip():
            blocks.append((key, value))
        elif key == "hits" and isinstance(value, list):
            if not value:
                lines.append("- `hits` — aucun passage retenu")
                continue
            lines.append(f"- `hits` — {len(value)} passage(s)")
            for hit in value:
                entry = hit if isinstance(hit, dict) else {"value": hit}
                faq_id = entry.get("faq_id") or entry.get("entry", {}).get("faq_id", "?")
                score = entry.get("score")
                shown = f"{score:.3f}" if isinstance(score, float) else _trace_scalar(score)
                lines.append(f"    - `{faq_id}` {shown}")
        elif key in ("candidates", "edits", "safety_flags") and isinstance(value, list):
            lines.append(f"- `{key}` — {len(value)}")
            for item in value[:5]:
                lines.append(f"    - {_trace_scalar(item)}")
        else:
            lines.append(f"- `{key}` — {_trace_scalar(value)}")

    for key, value in blocks:
        lines += ["", f"**{key}** ({len(value)} caractères)", "", "```text",
                  value.strip(), "```"]
    lines.append("")
    return lines


def render_turn_trace(trace: dict[str, Any] | None) -> str:
    """The whole turn, stage by stage, as the pipeline saw it.

    Shown in the browser and **never written to disk**: the prompt contains the
    caller's own words, and Rule 3 keeps those out of files and logs. Enabling
    the trace changes nothing about how the turn runs — the pipeline records it
    only when asked, so a demo without the box ticked carries no cost.
    """
    if not trace:
        return "_Cochez « Tracer le tour » puis renvoyez un message._"

    lines: list[str] = ["### Trace du tour", ""]

    model = trace.get("model") or {}
    if model:
        outcome = model.get("outcome", "—")
        lines += [
            f"**Le modèle a répondu :** `{outcome}`"
            + (f" · {model.get('model', '')}" if model.get("model") else "")
            + (f" · budget {model['timeout_s']:g}s" if model.get("timeout_s") else ""),
            "",
        ]
    else:
        lines += ["**Le modèle n'a pas été appelé pour ce tour.**", ""]

    for key, title in TRACE_STAGES:
        if key in trace:
            lines += _trace_section(title, trace[key])

    before = trace.get("booking_before")
    after = trace.get("booking_after")
    if before is not None or after is not None:
        lines += ["#### Effets sur l'agenda", ""]
        if before == after:
            lines += ["- rien n'a changé dans la base", ""]
        else:
            lines += [f"- avant — {_trace_scalar(before)}",
                      f"- après — {_trace_scalar(after)}", ""]

    unseen = [k for k in trace if k not in dict(TRACE_STAGES)
              and k not in ("booking_before", "booking_after")]
    if unseen:
        lines += ["#### Autres étapes", ""]
        for key in unseen:
            lines += _trace_section(key, trace[key])

    return "\n".join(lines)


def _call_messages(state: DialogueState) -> list[dict[str, str]]:
    return [
        {"role": "user" if turn.role == "caller" else "assistant", "content": turn.text}
        for turn in state.turns
    ]


def _release_session(state: DialogueState | None) -> None:
    if state is not None and not state.closed:
        pipeline.end_call(state, outcome="session_closed")
        # Nothing is spoken after this, so no turn will flush the summary.
        pipeline.flush_call_log(state)


def start_demo_call(state: DialogueState | None) -> tuple:
    try:
        _release_session(state)
    except (OSError, RuntimeError, sqlite3.Error):
        return (state, gr.skip(), gr.skip(), "Impossible de fermer l'appel précédent.",
                gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    state = pipeline.start_call()
    return (state, _call_messages(state), None, "Appel en cours", "", "", "",
            render_turn_trace(None), "", None)


def submit_demo_turn(
    text: str, audio: str | None, speak: bool, use_llm: bool, trace_on: bool,
    state: DialogueState | None,
) -> tuple:
    if state is not None and (state.closed or state.escalated):
        return (state, gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), gr.skip(), gr.skip(), "", None)
    text = (text or "").strip()
    if bool(text) == bool(audio):
        return (state, gr.skip(), gr.skip(), "Envoyez un texte ou un enregistrement.",
                gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
    state = state or pipeline.start_call()
    result = (pipeline.run_turn(audio, state, speak=speak, use_llm=use_llm,
                                trace_enabled=trace_on) if audio
              else pipeline.run_text_turn(text, state, speak=speak, use_llm=use_llm,
                                          trace_enabled=trace_on))
    status = "Appel en cours"
    if result.escalation:
        status = "Transfert demandé. Cliquez sur **Nouvel appel** pour reprendre."
    elif result.end_call:
        status = "Appel terminé. Cliquez sur **Nouvel appel** pour reprendre."
    if result.error == "qdrant_unavailable":
        status = "Qdrant ne répond pas. Démarrez-le avec `docker compose up -d`, puis cliquez sur **Nouvel appel**."
    elif result.error == "qdrant_collection_missing":
        status = "L’index Qdrant est manquant. Construisez les index d’intentions et de FAQ, puis cliquez sur **Nouvel appel**."
    elif result.error:
        status += f" · {result.error}"
    timing = "\n".join(f"- `{stage}` {value:.0f} ms" for stage, value in result.timings_ms.items())
    return (
        state, _call_messages(state), str(result.reply_audio.path) if result.reply_audio else None,
        status, timing, render_gate(result.audio_report) if result.audio_report else "",
        render_stt(result.transcript) if result.transcript else "",
        render_turn_trace(result.trace), "", None,
    )


def build_ui() -> gr.Blocks:
    """Assemble the bench."""
    settings = get_settings()

    with gr.Blocks(title="hermes-voice — banc d'essai") as ui:
        gr.Markdown(
            "# hermes-voice — banc d'essai\n"
            "Chaque étape montre ce qu'elle a décidé : qualité audio, "
            "transcription, routage, FAQ, identification d’examen, réponse parlée."
        )

        with gr.Tab("Appel complet"):
            call_state = gr.State(value=None, time_to_live=1800, delete_callback=_release_session)
            conversation = gr.Chatbot(
                value=[{"role": "assistant", "content": pipeline.greeting()}],
                label="Conversation", render_markdown=False, height=340,
            )
            status = gr.Markdown("Envoyez un premier message pour commencer.")
            with gr.Row():
                call_text = gr.Textbox(label="Message", placeholder="Je voudrais prendre rendez-vous…")
                call_audio = gr.Audio(
                    sources=["upload", "microphone"], type="filepath", label="Message audio",
                )
            with gr.Row():
                call_speak = gr.Checkbox(value=False, label="Répondre en audio")
                call_llm = gr.Checkbox(value=True, label="Utiliser le modèle")
                call_trace = gr.Checkbox(
                    value=False, label="Tracer le tour",
                    info="Montre le prompt envoyé, la réponse brute et ce que "
                         "chaque étape a décidé. Rien n'est écrit sur le disque.",
                )
                call_send = gr.Button("Envoyer", variant="primary")
                call_reset = gr.Button("Nouvel appel")
            call_reply = gr.Audio(label="Réponse audio", type="filepath")
            with gr.Accordion("Détails du dernier tour", open=False):
                call_timing = gr.Markdown(label="Durées")
                call_quality = gr.Markdown(label="Qualité")
                call_transcript = gr.Markdown(label="Transcription")
            with gr.Accordion("Trace du tour — tout ce qui s'est passé", open=False):
                call_trace_panel = gr.Markdown(render_turn_trace(None))
            outputs = [call_state, conversation, call_reply, status, call_timing,
                       call_quality, call_transcript, call_trace_panel,
                       call_text, call_audio]
            inputs = [call_text, call_audio, call_speak, call_llm, call_trace, call_state]
            for event in (call_send.click, call_text.submit):
                event(submit_demo_turn, inputs=inputs, outputs=outputs, concurrency_id="wp6-call")
            call_reset.click(start_demo_call, inputs=[call_state], outputs=outputs,
                             concurrency_id="wp6-call")

        with gr.Tab("Tour d'appel"):
            with gr.Row():
                with gr.Column(scale=1):
                    audio_in = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Audio du patient (fichier ou micro)",
                    )
                    enforce = gr.Checkbox(
                        value=True,
                        label="Appliquer le portier qualité "
                              "(sinon transcrire quand même)",
                    )
                    speak_audio = gr.Checkbox(value=True, label="Répondre en audio")
                    run_audio = gr.Button("Lancer le tour", variant="primary")
                    reply_audio = gr.Audio(label="Réponse de l'agent", type="filepath")
                    reply_text = gr.Markdown(label="Réponse")
                with gr.Column(scale=1):
                    timing_panel = gr.Markdown()
            with gr.Row():
                gate_panel = gr.Markdown(label="Qualité")
                stt_panel = gr.Markdown(label="Transcription")
            routing_panel = gr.Markdown(label="Routage")

            run_audio.click(
                on_audio,
                inputs=[audio_in, enforce, speak_audio],
                outputs=[reply_text, reply_audio, gate_panel, stt_panel,
                         routing_panel, timing_panel],
            )

        with gr.Tab("Texte"):
            with gr.Row():
                text_in = gr.Textbox(
                    label="Phrase du patient", lines=2,
                    placeholder="Je voudrais un rendez-vous pour une IRM…",
                )
            speak_text = gr.Checkbox(value=False, label="Répondre en audio")
            run_text = gr.Button("Router", variant="primary")
            gr.Examples(EXAMPLES_TEXT, inputs=text_in, label="Exemples")
            text_reply = gr.Markdown()
            text_audio = gr.Audio(label="Réponse de l'agent", type="filepath")
            text_routing = gr.Markdown()
            text_timing = gr.Markdown()

            run_text.click(
                on_text,
                inputs=[text_in, speak_text],
                outputs=[text_reply, text_audio, text_routing, text_timing],
            )

        with gr.Tab("Examens"):
            exam_in = gr.Textbox(
                label="Demande d’examen", lines=2, placeholder="IRM du genou droit",
            )
            exam_llm = gr.Checkbox(value=False, label="Autoriser le recours au LLM")
            exam_run = gr.Button("Identifier l’examen", variant="primary")
            gr.Examples(EXAMPLES_EXAM, inputs=exam_in, label="Exemples")
            exam_result = gr.Markdown()
            exam_candidates = gr.Dataframe(
                headers=["Examen candidat", "IDs du groupe", "Score"],
                datatype=["str", "str", "number"], value=[], interactive=False,
                label="Candidats classés",
            )
            repaired_exam = gr.Textbox(label="Texte après correction", interactive=False)
            with gr.Accordion("Trace de décision", open=False):
                exam_trace = gr.Textbox(show_label=False, lines=8, interactive=False)
            exam_run.click(
                on_exam,
                inputs=[exam_in, exam_llm],
                outputs=[exam_result, exam_candidates, repaired_exam, exam_trace],
                api_name="identify_exam",
            )

        with gr.Tab("Voix"):
            gr.Markdown(
                "Le texte est développé avant d'atteindre la voix : un code "
                "de référence est épelé, une heure est dite en toutes lettres. "
                "C'est la seule façon d'entendre si ça marche."
            )
            tts_in = gr.Textbox(label="Texte à prononcer", lines=3)
            run_tts = gr.Button("Prononcer", variant="primary")
            gr.Examples(EXAMPLES_TTS, inputs=tts_in, label="Exemples")
            tts_audio = gr.Audio(label="Sortie Piper", type="filepath")
            tts_panel = gr.Markdown()

            run_tts.click(on_speak, inputs=[tts_in], outputs=[tts_audio, tts_panel])

        gr.Markdown(
            f"---\n`{settings.stt_model_size}` {settings.stt_device}/"
            f"{settings.stt_compute_type} · SNR ≥ {settings.min_snr_db} dB · "
            f"τ intention {settings.intent_accept_threshold} · "
            f"τ FAQ {settings.faq_accept_threshold} · "
            f"plancher médical {settings.medical_probability_floor}"
        )
    return ui


def main() -> int:
    """Check what the bench needs, then launch it."""
    from hermes.infra import vector_store

    settings = get_settings()
    print("hermes-voice bench")
    agenda.init_db()

    if not vector_store.ping():
        print("  ! Qdrant is not answering — run: docker compose up -d")
    else:
        print(f"  Qdrant: {vector_store.describe()}")

    model = settings.paths.models / settings.intent_model_file
    if not model.exists():
        print("  ! no intent classifier — run: "
              "uv run python scripts/intent/train_intent_classifier.py")

    if tts.find_voice_file() is None:
        print(f"  ! no Piper voice in {settings.paths.models / 'piper'}")

    # Load Whisper before the first turn rather than during it. Otherwise the
    # first latency reading carries the model load and reads about four times
    # the real cost, which is worse than a slow start: it is a wrong number on
    # the panel that exists to show the number.
    # Everything that loads lazily, loaded now. Each of these has been
    # measured billing itself to the first caller's turn: Whisper ~2.4 s, the
    # google-genai import ~14 s, the sentence-transformer ~10 s. A panel that
    # reports latency has to report the turn, not the cold start.
    print(f"  loading {settings.stt_model_size} on {settings.stt_device}...")
    started = time.perf_counter()
    stt.load_model().model
    print(f"  ready in {time.perf_counter() - started:.1f} s")

    started = time.perf_counter()
    embeddings.load_model()
    print(f"  embeddings ready in {time.perf_counter() - started:.1f} s")

    started = time.perf_counter()
    if llm.warm():
        print(f"  LLM ready in {time.perf_counter() - started:.1f} s "
              f"({settings.gemini_model}, budgets: FAQ "
              f"{settings.llm_timeout_faq_s:g}s, exam "
              f"{settings.llm_timeout_exam_s:g}s)")
    else:
        print("  ! LLM unavailable — the stored FAQ answers will be used")

    build_ui().launch(inbrowser=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
