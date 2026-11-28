# Migration: flat package → role-based layout

**For whoever executes this move.** It is mechanical, but the order matters and
two of the risks are specific to this repo and this machine. Read the
*Do not* section before touching anything.

**Goal.** `src/hermes/` is eighteen flat modules and nothing tells a reader
which one is the entry point. After this move, three files at the top level are
the brain and the folders are the organs.

**Nothing changes behaviour.** No logic is edited, no threshold moves, no
public name is renamed. If the test count changes, something went wrong.

## Target layout

```
src/hermes/
    __init__.py          the map (rewritten — see below)
    config.py            every threshold and path. STAYS FLAT.

    pipeline.py          ◄── THE ORCHESTRATOR: one turn, start to finish
    state.py             DialogueState, the state machine, the counters   [NEW, WP6]
    agent.py             the single LLM call: prompt, schema, parse, fallback

    listen/              caller → text
        __init__.py
        audio_quality.py   is this clip usable? SNR, clipping, speech ratio
        stt.py             faster-whisper, confidence, WER normalisation
        lexicon.py         repair what Whisper mangled; flag safety terms
    understand/          text → meaning
        __init__.py
        intent_gate.py     which of six intents, and the medical rules first
        exam_bot.py        which of 173 exams; gazetteer + fuzzy + LLM fallback
        faq_rag.py         retrieve the centre's own answers, speak one
        frustration.py     is the caller losing patience
        mlp.py             the torch ensemble behind frustration
    book/                the appointment book
        __init__.py
        agenda.py          find, hold, confirm, change, cancel
        dates.py           "jeudi matin" → a validated date               [NEW, WP6]
    speak/
        __init__.py
        tts.py             Piper, the cache, reading a booking aloud
    guard/
        __init__.py
        escalation.py      the rules that outrank the model
    infra/               shared machinery, no domain logic
        __init__.py
        llm.py             the only module that talks to a model provider
        embeddings.py      the sentence encoder
        vector_store.py    Qdrant
        logging_utils.py   anonymised turn logs
```

### Why `config.py` stays flat

CLAUDE.md Rule 4: *"All configuration, paths and thresholds come from
`src/hermes/config.py`."* Every module imports it and it belongs to no single
role. Moving it would also be the single largest import rewrite in the repo —
**43 of the 74 dotted import sites are `config`** — for no gain.

### Why `agent.py`, `pipeline.py`, `state.py` stay flat

They are the orchestration. Putting them in a folder would bury the thing the
move exists to expose.

## The scale, measured

| | count |
|---|---|
| `from hermes.<module> import …` (dotted) | 74 |
| of those, `config` — **unchanged** | 43 |
| of those, `agent` — **unchanged** (stays flat) | 2 |
| **dotted sites that must be rewritten** | **29** |
| `from hermes import <module>` (bare) | 46 |
| **total edits** | **~75** |

Spread across `src/hermes/`, `scripts/` (24 files), `tests/` (17 files) and
`app/gradio_app.py`.

## Step 1 — move the files

`git mv` preserves history. Run from the repo root.

```
git mv src/hermes/audio_quality.py  src/hermes/listen/audio_quality.py
git mv src/hermes/stt.py            src/hermes/listen/stt.py
git mv src/hermes/lexicon.py        src/hermes/listen/lexicon.py

git mv src/hermes/intent_gate.py    src/hermes/understand/intent_gate.py
git mv src/hermes/exam_bot.py       src/hermes/understand/exam_bot.py
git mv src/hermes/faq_rag.py        src/hermes/understand/faq_rag.py
git mv src/hermes/frustration.py    src/hermes/understand/frustration.py
git mv src/hermes/mlp.py            src/hermes/understand/mlp.py

git mv src/hermes/agenda.py         src/hermes/book/agenda.py
git mv src/hermes/tts.py            src/hermes/speak/tts.py
git mv src/hermes/escalation.py     src/hermes/guard/escalation.py

git mv src/hermes/llm.py            src/hermes/infra/llm.py
git mv src/hermes/embeddings.py     src/hermes/infra/embeddings.py
git mv src/hermes/vector_store.py   src/hermes/infra/vector_store.py
git mv src/hermes/logging_utils.py  src/hermes/infra/logging_utils.py
```

Create the directories first if `git mv` complains. Then add an `__init__.py`
to each of the six new packages — a one-line docstring naming the role is
enough, and they must exist or `setuptools` will not find the subpackages.

## Step 2 — rewrite the imports

The mapping is total. Every occurrence of the left becomes the right.

| from | to |
|---|---|
| `hermes.audio_quality` | `hermes.listen.audio_quality` |
| `hermes.stt` | `hermes.listen.stt` |
| `hermes.lexicon` | `hermes.listen.lexicon` |
| `hermes.intent_gate` | `hermes.understand.intent_gate` |
| `hermes.exam_bot` | `hermes.understand.exam_bot` |
| `hermes.faq_rag` | `hermes.understand.faq_rag` |
| `hermes.frustration` | `hermes.understand.frustration` |
| `hermes.mlp` | `hermes.understand.mlp` |
| `hermes.agenda` | `hermes.book.agenda` |
| `hermes.tts` | `hermes.speak.tts` |
| `hermes.escalation` | `hermes.guard.escalation` |
| `hermes.llm` | `hermes.infra.llm` |
| `hermes.embeddings` | `hermes.infra.embeddings` |
| `hermes.vector_store` | `hermes.infra.vector_store` |
| `hermes.logging_utils` | `hermes.infra.logging_utils` |

**`hermes.config`, `hermes.agent`, `hermes.pipeline` are NOT in this table.**

Two syntaxes need handling, and the bare one is the easy trap:

```python
# dotted — rewrite the path
from hermes.stt import Transcript        →  from hermes.listen.stt import Transcript

# bare — rewrite to the subpackage
from hermes import stt, tts              →  from hermes.listen import stt
                                            from hermes.speak import tts
from hermes import embeddings, vector_store
                                         →  from hermes.infra import embeddings, vector_store
```

A bare import naming modules from **two different** subpackages has to be split
into two lines. `from hermes import stt, tts` in `scripts/lexicon/build_lexicon.py:157`
and `from hermes import exam_bot, llm` in `scripts/exams/eval_exam_llm.py:44` are two
such cases; there are a handful more.

**Do not add re-export shims to `hermes/__init__.py`.** A lazy `__getattr__`
would make all 46 bare sites work untouched, and it would defeat the purpose:
after this move `from hermes import stt` should fail, because the point is that
the path tells you where the thing lives. It would also reintroduce eager
imports of torch and sentence-transformers at `import hermes`, which the
current lazy-import-inside-functions style exists to avoid.

## Step 3 — rewrite `__init__.py`

The current one is a bare list of modules. Replace it with a map: the pipeline
order, the orchestrator marked, one line per module, and the two rules that
outrank everything (CLAUDE.md Rule 2 on scope, Rule 4 on config). No imports —
keep it a docstring plus `__all__` if anything, so `import hermes` stays free.

## Step 4 — verify

```
uv run python -m pytest -q
```

**Expected: 337 passed, 58 skipped** — identical to before the move. Docker
being down accounts for 18 of those skips (`test_faq_rag`, `test_intent_gate`);
if Qdrant is up expect 355 passed, 40 skipped.

Then the things pytest does not cover:

```
uv run python -c "import hermes, hermes.pipeline, hermes.agent, hermes.config"
uv run python scripts/exams/build_exam_index.py
uv run python scripts/frustration/eval_frustration.py --baseline-only
uv run python -c "from hermes.book import agenda; print(agenda.counts_by_status())"
```

Every one of the 24 scripts in `scripts/` imports from `hermes`, and **pytest
exercises almost none of them**. At minimum smoke-run `build_exam_index.py`,
`build_lexicon.py --no-whisper --no-llm`, `train_frustration.py --dry-run` and
`eval_frustration.py --baseline-only`. A missed import in a script is the most
likely way this move leaves something broken and green.

## Risks

**A script breaks silently.** The highest-probability failure, for the reason
above. Mitigation: the smoke-run list.

**`tests/understand/test_exam_bot.py` does `from scripts.exams.build_exam_index import …`**
and there is **no `scripts/__init__.py`** — it works through pytest's rootdir
insertion. The move does not touch it, but if that import starts failing, the
cause is `sys.path`, not the migration.

**Model and data paths are unaffected**, and must stay that way. `models/`,
`data/processed/`, `reports/` and every `.gitignore` rule are keyed on
filenames from `config.py`, not on module locations. If a `.pt`, `.joblib` or
`.json` artefact stops loading after the move, something was hardcoded that
should have come from config — fix it in config, not with a path literal.

**Public names must not change.** `FrustrationScore` is imported by `agent`,
`guard.escalation`, `pipeline` and `infra.logging_utils`. `MatchResult` is an
alias of `ExamMatch` kept alive for `agent`. Renaming either while moving files
turns one mechanical change into two entangled ones.

**`pyproject.toml` needs no edit.** `[tool.setuptools.packages.find] where =
["src"]` recurses, so the subpackages are picked up — *provided every one has an
`__init__.py`*.

**Docs will have stale paths.** `docs/*.md` reference modules as
`src/hermes/stt.py` in prose and markdown links. Sweep them after the suite is
green; a broken doc link is cosmetic and should not block the move.

## Do not

**Do not rewrite files with PowerShell `Get-Content -Raw | Set-Content`.** On
PowerShell 5.1 `Get-Content` reads with the system ANSI codepage (cp1252 here)
and `Set-Content -Encoding utf8` writes UTF-8 with a BOM, so every accented
character is double-encoded: `côté` becomes `cÃ´tÃ©`. This corrupted
`exam_bot.py`, `pipeline.py` and `test_frustration.py` during development —
twice. The files are full of French strings the agent speaks aloud, so the
damage is silent until a caller hears it.

Use Python, `sed`, or an editor's find-and-replace. Verify afterwards:

```
uv run python -c "import pathlib,glob; [print(p) for p in glob.glob('src/hermes/**/*.py',recursive=True) if any(b in pathlib.Path(p).read_text(encoding='utf-8') for b in ('Ã','Â','â€'))] or print('clean')"
```

**Do not reformat, reorder or 'tidy' anything while moving.** A diff that is
purely `git mv` plus import lines is reviewable in minutes. One that also
reflows docstrings is not, and the measurements recorded in those comments are
the project's primary record.

**Do not move `config.py`, `agent.py` or `pipeline.py`.**

**Do not create `state.py` or `dates.py` as part of this.** They are WP6's, and
they are listed above only so they land in the right place when written.

## Suggested commit shape

Two commits, because mixing them makes the diff unreadable:

```
refactor: move modules into role-based subpackages
refactor: rewrite imports for the new layout
```

The first will not pass the tests on its own — that is expected and fine, since
the pair is what gets pushed. If you would rather keep every commit green, do
it as one.
