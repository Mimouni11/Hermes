# WP6 — Agent level 2, booking, and dialogue state

**Status:** draft, not started. This page exists to hold the things WP2, WP3
and WP4 deliberately deferred, so they are not rediscovered late.

> **Handed over from WP5 — the escalation policy.** `frustration.detect()`
> returns a level and takes no action; `pipeline.score_frustration()` records
> it in the turn and branches on nothing. Deciding what a level *means* is
> WP6's, because it needs the dialogue state WP6 owns.
>
> The policy combines **three** inputs, and the frustration level is only one:
>
> - `hard` → transfer immediately
> - **two consecutive `soft` hits** → transfer (this is why `soft` can afford
>   recall 0.91 at precision 0.94 — a single false alarm costs one apologetic
>   sentence, not a handover)
> - the **repeat / clarify / audio-retry counters** → transfer on their own
>
> So the hard level's recall of 0.78 is not the handover rate. A caller the
> model misses still reaches a human by the other two paths, which is what
> makes a precision-first hard threshold defensible.
>
> The counters are the four fields deleted from WP5's `TurnFeatures` stub —
> `turn_index`, `repeated_question`, `failed_matches`, `audio_retries`. They
> were never model features: the frustration corpus is 476 standalone
> sentences with no dialogue, so none of them could be computed from it. They
> belong here, beside the state that can produce them.

> **Raised in WP4, owned by WP7:** the exam selection call sends the caller's
> repaired utterance to Gemini, as the FAQ answer call has since WP3. The model
> cannot choose among five candidates without the words, so this is a question
> about what may leave the building on a live call rather than a prompt to
> redact. It belongs with WP7's anonymised logging, next to the decision about
> what a transcript keeps.

**Done when:** a caller books, moves or cancels an appointment end to end, in
one LLM call per turn, with the exam re-checked against the gazetteer before
anything is written to the agenda.

## Scope

One LLM call per turn, returning JSON — the plan's form is `exam`,
`preferred_day`, `preferred_time`, `choice`, `confirmation`. The model never
touches the database: Python searches, holds and books, and every rule is
enforced in `agenda.py`, which is already built and tested.

## What is already built

Almost everything except the orchestration. WP6 is mostly wiring, and the one
genuine design decision below.

| module | state |
|---|---|
| `agenda.py` | **done**, 59 tests — `find_slots`, `hold_slot`, `confirm_booking`, `change_appointment`, `cancel_appointment`, holds carrying `call_id`, fasting and modality rules |
| `intent_gate.py` | **done** — `classify()` → route / clarify / rephrase / decline / transfer |
| `exam_bot.py` | **done** — `identify()` → `ExamMatch`, 0 wrong exams on every hand-written set |
| `faq_rag.py` | **done** — `spoken_answer()`, already one LLM call per info turn |
| `frustration.py` | **done** — `detect()` → `none`/`soft`/`hard` |
| `stt.py`, `tts.py`, `audio_quality.py`, `llm.py`, `lexicon.py` | **done** |
| `escalation.py` | rules **done**; `check()`, `route()`, `safety_script()` are WP7 |
| `agent.py` | **stub** — dataclasses defined, 7 empty bodies |
| `pipeline.py` | **stub** — every body empty bar `score_frustration()` |
| `logging_utils.py` | **stub** — WP7 |

`tests/test_agent.py` and `tests/test_pipeline.py` hold 18 named-but-skipped
tests that between them describe the contract WP6 has to satisfy.

## The one real decision: how much does the model decide?

`AgentDecision` carries `action`, `slots` *and* `reply`. Whether the model
chooses the action or only writes the sentence is the choice everything else
follows from, and it is not obvious from the plan.

**Option A — the model orchestrates.** It returns the action and the slots,
Python executes. Closest to the plan's wording and the least Python. But every
action still has to be re-validated: `agenda.py` enforces fasting, modality,
contiguous slots and hold ownership regardless, and this document's own
done-when requires the exam to be re-checked against the gazetteer before
anything is written. So the model's choice gets overruled often, and when it
does there is no deterministic answer to fall back on.

**Option B — Python orchestrates, the model speaks.** A state machine over the
dialogue state picks the action from `intent_gate` plus what slots are filled;
the model extracts slots from the utterance and writes the French. Every action
is then reachable without the model, which matters more here than it sounds —
measured, the FAQ call timed out on **44–62 %** of attempts at a 2 s budget and
the exam call on **13 %** at 3.5 s. Under Option A a timeout means no action at
all.

**Option C — split the schema.** The model returns slots and a reply but also a
*proposed* action, and Python treats it as advice: it executes its own
state-machine action and logs any disagreement. The disagreement log is free
evidence about whether Option A would have worked.

**Recommendation: B, with C's disagreement logging.** It matches how every
earlier package turned out — the deterministic layer beat or guarded the model
in WP3's medical rules, WP4's gazetteer and WP5's lexicon arm — and it is the
only option where a timeout degrades to a correct action rather than to
nothing. Logging the model's preference costs one schema field and tells us,
with data, whether the stricter design was necessary.

## The booking flow, and where the model sits

`agenda.py` already shapes this: a booking is find → offer → hold → confirm,
and the hold carries `call_id` and `held_until` so two callers cannot be
offered the same slot.

```
caller: "je voudrais une IRM du genou droit"
  exam_bot.identify  -> EX034            Python
  agenda.find_slots  -> 3 offers         Python
  model              -> reply naming them, slots {exam, day}
caller: "le deuxième"
  state has the offers; "le deuxième" is an index   Python
  agenda.hold_slot   -> held, 10 min      Python
  model              -> reply reading it back for confirmation
caller: "oui"
  agenda.confirm_booking -> ref code      Python
  model              -> reply with the code and the preparation
```

The model never sees a slot id and never decides availability. It reads things
out and extracts what the caller said.

## Dates: deterministic, with the model for the irregular phrasings

`book/dates.py`, new in WP6. The division of labour matters because **a
hallucinated date must never become a booked appointment.**

**Why the model is needed at all.** "jeudi matin" is unresolvable without
knowing today's date, and the model has no clock. So the prompt carries it:

```
Aujourd'hui : samedi 28 novembre 2026
```

Now "jeudi matin", "la semaine prochaine", "après-demain" and "le 3" all have
answers. The model returns **ISO, never prose**:

```json
{"day": "2026-12-03", "period": "matin"}
```

**Python then refuses to trust it.** `dates.py` validates every field before
anything reaches `agenda.find_slots`:

- is it a real calendar date
- is it in the future
- is it inside the booking horizon
- is the centre open that day, in that period
- did the model echo today's date back when the caller said "demain"

Anything that fails becomes a question to the caller, never a booking.

**And `dates.py` parses the common cases itself.** Measured, the model's call
times out 13–60 % of the time depending on the budget, so the frequent
phrasings are hardcoded and run when nothing comes back: `demain`,
`après-demain`, a bare weekday, `la semaine prochaine`, `cet après-midi`,
`ce matin`, `le <n>`, `<n> <month>`. These are regular enough to be worth a
regex, and between them they cover most of what a caller actually says.

So: **deterministic validation always, deterministic parsing as the fallback,
the model only for what the regexes miss — and it never gets the last word on
what day it is.**

Tested without a model: a frozen "today", a table of phrasings, the expected
ISO date. Plus the adversarial ones — a date in the past, 31 February, a
Sunday, a date two years out — each of which must be refused rather than
clamped.

## Dialogue state: what it has to carry

The stub has `turns`, `slots`, `pending_action`, `failed_matches`,
`audio_retries`, `escalated`. Three additions the carried-forward debts
require:

- **the outstanding question** — so `intent_gate.is_too_short()` can be told a
  reply is expected. Today "oui" and "le deuxième" are rejected before
  embedding, which is right at the start of a call and wrong mid-booking.
- **the live offers** — so "le deuxième" resolves to a slot id without the
  model being trusted to remember one.
- **a soft-hit counter** — WP5's escalation policy needs two *consecutive* soft
  frustration hits, which means remembering the last one.

## Fallbacks are not optional here

Every action needs a deterministic answer for when the one call fails, because
on this key it fails often. The pattern is already established in `faq_rag`:
`complete_or()` with a hard wall-clock budget and the centre's own text as the
fallback.

| situation | fallback |
|---|---|
| timeout while offering slots | read the offers with a fixed template |
| timeout while confirming | read the held slot back with a fixed template |
| timeout on an info turn | the stored FAQ answer, verbatim |
| malformed JSON | `fallback_decision()` → ask the caller to repeat, once |
| second failure in a row | transfer |

## Plan of work

1. **`state.py`: `DialogueState` and the state machine.** Pure Python, no
   model, no network. The action for a turn is a function of intent, filled
   slots and the outstanding question. Testable on its own, and it is the part
   that must not be wrong.
2. **`book/dates.py`.** The regex parser, the validators, a frozen clock in
   the tests. No model involved, so it is finished before the prompt exists.
3. **The repeat counter and `MIN_CONFIDENCE`.** Both carried forward from WP3:
   count rephrase requests, enforce the confidence floor after transcription,
   and transfer on the second failure. One counter serves the audio gate too.
4. **Teach `intent_gate.classify()` about an outstanding question** so short
   replies are read in context instead of being rejected.
5. **The schema and the prompt.** One JSON object: `reply`, `slots`,
   `proposed_action`, `answerable`, `used_faq_ids`, `end_call`, with today's
   date in the prompt. Includes the FAQ merge — the top-3 passages become
   grounding in the same prompt, keeping the relevance check
   (`answerable: false`) and the verbatim fallback.
6. **`decide()` and `parse_response()`** with the fallback table above.
7. **`run_turn()` and `run_text_turn()`** in `pipeline.py`, wiring the stages
   in the fixed order and recording timings.
8. **`scripts/dialogues/eval_dialogues.py`** and the two fixture sets.
9. **Tests**, starting from the 18 already named in the stubs.
10. **The Gradio tab**: a whole call rather than one turn.

Steps 1 to 4 need no LLM at all and close three WP3 debts. Worth doing first
for that reason alone — they are also what makes everything after them
testable. Step 2 in particular can be finished and verified before a single
prompt is written.

## Scripted dialogues: the fixture WP6 needs

Every test corpus in this project is **one sentence with one right answer**.
`exam_test_t3.csv` is 42 standalone requests; the frustration corpus is 180
standalone utterances. A booking is not one sentence:

```
caller: je voudrais une IRM du genou droit
agent:  j'ai jeudi 3 à 9h, jeudi 3 à 14h, ou vendredi 4 à 10h
caller: le deuxième
agent:  jeudi 3 décembre à 14h, je confirme ?
caller: oui
agent:  c'est noté, référence HRM-4821
```

**"le deuxième" has no meaning as a standalone utterance.** It means something
only as turn three, given what the agent said in turn two. No single-utterance
set can test that, which is why this is a new kind of fixture rather than more
rows in an old one.

### Two sources, and the split is the point

| set | who writes it | how many | used for |
|---|---|---|---|
| `dialogues_synthetic.csv` | generated with an LLM | 30–60 calls | **development** — building, debugging, iterating |
| `dialogues_user.csv` | written by hand | 10–15 calls | **held out** — scored once, never iterated against |

Same structure as WP4's T2/T3, and for the same reason. The synthetic set is
cheap and plentiful, so it is what you develop against. The hand-written set is
the only one whose number can be quoted, because it is the only one not shaped
by the thing it measures.

**Two rules that make the split worth having:**

- The synthetic set is generated from *this document's* description of the
  flow, **not** from reading `agent.py` or `pipeline.py`. Generated from the
  implementation it would test what was built rather than what should happen.
- The hand-written set is written **before** seeing any results, and if it
  fails, the implementation changes — not the fixture. The moment a held-out
  row gets edited to pass, it rejoins the development set and stops counting.

WP4 is the cautionary tale: exam-name stripping scored **100 % on a
catalogue-derived test and 62.5 % on the hand-written one.** A circular fixture
does not merely flatter the score, it points the work in the wrong direction.

### Format

CSV, one row per **caller** turn, grouped by `call_id` — hand-editable in a
spreadsheet, no new dependency, consistent with every other corpus here.

```
call_id,turn,caller,expect_action,end_state,expect_ref,note
D001,1,"je voudrais une IRM du genou droit",offer_slots,,,
D001,2,"le deuxième",confirm,,,
D001,3,"oui",book,booked,yes,happy path
D002,1,"je veux une IRM du genou",ask,,,side never named
D002,2,"gauche",offer_slots,,,
...
```

- `caller` — what the caller says. The only required column.
- `expect_action` — optional, and only where it is the point of the row. Left
  blank it asserts nothing, which keeps the fixture from encoding incidental
  implementation detail.
- `end_state` — on the **last** row only: `booked`, `rescheduled`,
  `cancelled`, `transferred`, `declined`, `abandoned`.
- `expect_ref` — `yes` when a reference code must exist afterwards. Checked
  against `agenda.get_appointment()`, so the assertion is against the database
  rather than against the agent's wording.
- `note` — why this call exists. For the reader, not the runner.

The agent's replies are deliberately **not** in the fixture. Asserting exact
French would make every wording change a test failure; what matters is the
action taken and the state left behind.

### What the sets should cover

Both sets want the same shapes, the hand-written one at least once each:

| shape | what it tests |
|---|---|
| happy path | find → offer → hold → confirm → ref code |
| side never named | the clarify loop, then recovery |
| caller changes their mind mid-booking | the hold is released, not leaked |
| "le deuxième" / "le premier" | ordinal resolution against live offers |
| an info question mid-booking | the merged FAQ path without losing the booking |
| a medical question mid-booking | WP3's rules outrank the flow, transfer |
| the caller gets frustrated | WP5's levels, and two soft hits transferring |
| reschedule by reference code | `change_appointment` |
| cancel by reference code | `cancel_appointment` |
| caller asks for an exam the centre does not do | decline, do not transfer |
| an `escalate` exam | transfer after resolution |
| nothing intelligible, twice | the repeat counter, then a human |

### Running them

`scripts/dialogues/eval_dialogues.py` replays a set against a **temporary agenda
database** seeded from `build_agenda.py`, so a run cannot touch real data and
two runs cannot collide. Per call it reports the end state against the expected
one; per set, counts by shape, and every divergence with the turn it happened
on. The held-out set is scored at the end and never in a loop.

A replay also needs a frozen clock — "jeudi" has to mean the same day in
January as it did in November, or the fixture rots. The runner pins today's
date, which is the same mechanism `dates.py` is tested with.

## Settled

1. **Option B with C's logging.** Python orchestrates through a state machine;
   the model extracts slots and writes the French, and also returns a
   `proposed_action` that Python treats as advice — it executes its own and
   logs any disagreement. The log is free evidence about whether Option A
   would have worked.
2. **Dates: deterministic validation always**, deterministic parsing as the
   fallback, the model only for irregular phrasings, with today's date in the
   prompt. See the dates section above.
3. **`info` turns merge into the agent**, one prompt and one schema, keeping
   the relevance check (`answerable: false`) and the verbatim fallback.
4. **Dialogues: two sets.** 30–60 LLM-generated for development, 10–15
   hand-written and held out. Generated from this document's description of the
   flow, not from the implementation.

## Open questions

1. **Does the state machine or the model own the ordinal** — "le deuxième"?
   Python can resolve it from the live offers without the model being involved
   at all, which is the Option B answer and almost certainly right. Worth
   confirming it is not more robust to let the model echo the slot back and
   have Python match it.
2. **How long a hold lasts, and what happens when it expires mid-call.**
   `agenda.hold_slot` already carries `held_until`; the policy for a caller who
   goes quiet for eleven minutes is not written anywhere.
3. **Whether `escalation.check()` lands in WP6 or WP7.** The rules are built
   and the signature exists; it needs `DialogueState`, which WP6 creates. The
   fixed safety script and the anonymised logs around it are clearly WP7.

## Carried forward from WP3

### Dialogue state

The plan lists this under WP3. It was deferred because a short reply is only
meaningful as the answer to a question the agent asked, and nothing asked one
until the booking branch existed.

**The concrete consequence:** `intent_gate.is_too_short()` rejects "oui" and
"le deuxième" before anything is embedded, which is right at the start of a
call and wrong in the middle of a booking. Measured: "oui", "hmm", "euh..."
and "allô ?" all retrieve "Opérateur !" at about 0.78, higher than almost any
genuine in-scope example, so they cannot be routed by similarity at all.

WP6 needs to give `classify()` a way to know a question is outstanding and
read the reply in that context rather than routing it from scratch.

### Counting the repeats

The plan says "ask to rephrase once, then human". Right now every rephrase is
a first rephrase, because nothing counts them. The same counter serves the
audio gate, which has the same rule.

### `min_confidence` is not enforced

`MIN_CONFIDENCE = 0.62` is calibrated and read, and nothing acts on it. It
gates *after* transcription, so the check belongs here, next to the repeat
counter.

### The FAQ answer call is the agent's info path, built early

`faq_rag.spoken_answer()` already makes one LLM call per `info` turn: it hands
the top-3 retrieved passages to the model and gets back one spoken sentence.

**This is not a second LLM call, and it does not break the one-call-per-turn
rule.** Info turns never reach the agent today, so no turn makes two calls.
What it is, is the agent's info path implemented ahead of the agent.

When the agent lands, the two merge into **one prompt and one JSON schema**,
not two calls stacked. The agent receives the same top-3 passages as grounding
and returns its usual object — `reply`, `answerable`, `used_faq_ids`,
`safety_mentions` — with the reply coming from the passages rather than from
the model's own knowledge.

Two properties must survive the merge:

- **The relevance check.** The model refusing when the passages do not fit is
  what turns a confidently wrong answer into a safe one, and no retrieval
  threshold can replace it (see below). `answerable: false` is how the merged
  schema carries it.
- **The verbatim fallback on timeout.** 33% of calls timed out at a 2-second
  budget on the free tier. When the call fails, the stored FAQ answer is
  spoken unchanged. The merged path needs the same escape hatch, because the
  centre's own text is always a correct thing to say.

Do not refactor this before the agent exists. Merging into a schema that has
not been designed would mean designing it twice.

### `safety_mentions` on the agent's JSON

The lexicon raises safety flags — a word in the transcript that is probably a
misheard implant, allergy or pregnancy term. Today a flag transfers
immediately. When the agent exists, its JSON should carry a `safety_mentions`
field so the model can confirm aloud ("vous avez mentionné des broches,
c'est-à-dire un implant métallique ?") before the handover, rather than the
handover arriving unexplained.

The post-LLM escalation check still runs on the result, as CLAUDE.md requires.
The field informs the conversation; it is not permitted to end it.

## Future work carried from the lexicon layer

### Context-aware repair thresholds

Domain repair currently uses one fixed similarity bar plus a French-word
guard. Safety flagging already uses context — a loose match is only believed
when the sentence is about imaging — because the measurement forced it:

| pair | ratio | |
|---|---|---|
| `brosses` ~ `broches` | 0.71 | must flag |
| `brioche` ~ `broches` | 0.86 | must not |
| `brioches` ~ `broches` | 0.93 | must not |

No single threshold separates those. Domain repair has not been given the same
treatment, and probably should: "erem aki lombaire" is "IRM rachis lombaire"
and nothing in the current design can know it, because the character
similarity is near zero and only the surrounding words carry the meaning.

### A second lexicon pass after the agent

The repair runs once, before routing. A second pass could use what the agent
has established — the exam already confirmed, the body region already
discussed — to resolve manglings the first pass had no context for.

## What already exists and should be reused

| piece | state |
|---|---|
| `agenda.py` | **done** — slots, multi-slot exams, holds with owners, 59 tests |
| `intent_gate.py` | **done** — routing, scope, three medical layers |
| `faq_rag.py` | **done** — retrieval with a calibrated threshold |
| `lexicon.py` | **done** — repair and safety flags between STT and routing |
| `escalation.py` | **partial** — the medical rules are built and measured; `check()`, the scripts and the transfer routing are not |
| `agent.py` | stub |
| `pipeline.py` | stub — the orchestration all of this plugs into |

The bench in `app/gradio_app.py` wires the stages by hand precisely because
`pipeline.run_turn` does not exist. When it does, the bench should call it and
keep its panels.

## Risks

**The latency budget is already tight.** Measured on a warm process: quality
gate negligible, STT 2.4 s, lexicon repair negligible, TTS 0.1–1.0 s and free
when cached. That leaves roughly 1.5 s for the LLM call against the brief's
5-second target. Gemini free-tier latency is not yet measured, and the plan's
own risk table flags rate limits.

**The agent must never see the whole FAQ or the whole catalogue.** The plan is
explicit: the model sees candidate exams only, and the JSON is re-checked
against the gazetteer before booking. That constraint is what keeps an
invented exam out of the database.
