# WP7 — Escalation, the fixed safety script, and anonymised logs

**Status:** done, 30 November 2026. Last of the seven packages.

All five steps shipped. The suite went 546 → 654 passing with no failures, and
the eight anonymisation tests that had been skipped since WP1 are now 28
passing. Three of this page's own decisions were corrected while implementing
them, and each correction is recorded inline where the decision is, rather than
tidied away: Decision 2 on reading the emergency number from the corpus,
Decision 3 on what a post-LLM check should examine, and Decision 6 on reusing
`book/dates.py`.

> **Handed over from WP3 — the safety script.** `docs/WP3.md:18` routes every
> medical question to a human and names "the fixed safety script (WP7)" as the
> thing that is supposed to say so. It was never written, so the wording lives
> inline at eight call sites instead.

> **Handed over from WP5 — wiring the detector into the guard.**
> `docs/WP5.md:51` lists "wiring into `escalation.check()`" as out of scope,
> and `docs/WP5.md:54` lists "the handover wording (WP7's fixed script)". WP6
> built the *policy* — hard transfers, two soft hits transfer, the retry
> counters transfer — and it works. What it does not do is route through
> `escalation.check()`, because that function is a stub.

> **Handed over from WP4 and WP6 — what may leave the building.**
> `docs/WP6.md:29` and `docs/WP4.md:773` both park the same question here: the
> exam call and the FAQ call send the caller's repaired utterance to Gemini.
> That is a question about a live call, not a prompt to redact, and it belongs
> next to the decision about what a transcript keeps.

> **New, from WP6's testing (29–30 November).** Bookings now carry the
> caller's name — `state.patient_name`, written to `appointments.patient_alias`.
> That is the first piece of real personal data the system holds, and it
> arrived *after* the logging layer was specified. Decision 4 below exists
> because of it.

**Done when:** every handover reads from one place, the medical rules run after
the LLM on every turn rather than only on booking turns, and a call writes a
JSONL record that contains no name, phone number, date of birth, email, address
or social security number — demonstrated by the eight anonymisation tests that
are currently skipped.

## Scope

Three things, in this order of value:

1. **The fixed safety script.** One module owns every word the agent says while
   handing over, keyed by reason, with a priority and a destination.
2. **`escalation.check()` as the post-LLM pass.** Rule 2 of `CLAUDE.md` says the
   medical checks run after the LLM so the model cannot talk past them. Today
   that is true only for booking proposals (see Decision 3).
3. **Anonymised logging.** The scrubber, the salted caller reference, and the
   JSONL turn and call records. This is the package that makes Rule 3 real
   rather than vacuous.

Out of scope: a real telephony transfer. `route()` returns a queue name as a
string; nothing dials it. The project is a call-line simulation and the
handover is where its responsibility ends.

## What is already built

The deterministic rules, and they are the part that matters. `guard/escalation.py`
holds `URGENCY_PATTERNS`, `ADVICE_PATTERNS`, `RESULTS_LOGISTICS_PATTERNS`, plus
`detect_urgency`, `detect_advice_request`, `wears_removable_metal`,
`has_metal_in_body`, `is_absolute`, `medical_rule_hit` and `check_transcript`.
`tests/guard/test_escalation.py` has 14 tests over them and they pass.

These rules caught every medical case in two days of scenario testing, including
the two that mattered: a symptom raised mid-booking with three offers live, and
a pacemaker mentioned after a booking had already succeeded. Neither reached the
model's judgement.

`Reason` has 11 members, `Priority` has 3, and the `Escalation` dataclass is
defined with the `transfer_to` and `end_call` fields WP7 needs.

`config.Paths` already carries `call_log` (`config.py:51`), so the log location
is settled and needs no new key.

## What is stubbed

Five functions in `guard/escalation.py`, lines 399–427:

```
emergency_script()      safety_script(reason)      route(reason)
check(text, state, decision, intent, frustration)   no_escalation()
```

And all twelve in `infra/logging_utils.py`. The two record types — `TurnRecord`
and `CallRecord` — are fully defined; only the behaviour is missing:

```
get_logger()  setup_logging()
scrub()  scrub_phone()  scrub_names()  scrub_dates()  caller_ref()
new_call_id()  log_turn()  log_call()  log_event()
read_turns()  read_calls()
```

Ten skipped tests belong to this package: the eight in
`tests/infra/test_logging_utils.py`, plus `test_every_turn_is_logged` and
`test_stage_timings_are_recorded` in `tests/test_pipeline.py`. The other seven
skips in that file are audio end-to-end and are not WP7's.

## Decision 1 — one wording source, and *not* one control-flow rewrite

The handover wording is currently spread over eight sites:

| Where | What it says |
|---|---|
| `intent_gate.py:664` | `TRANSFER_REPLIES` — medical question, human request |
| `intent_gate.py:672` | `DEFAULT_TRANSFER_REPLY` — "Je vous passe un collègue." |
| `intent_gate.py:712` | `reply_for()` falls back to the default |
| `pipeline.py:217` | the audio-retry handover |
| `pipeline.py:295` | the `transfer()` closure's default argument |
| `pipeline.py:377` | hardcoded "Je vous passe immédiatement un collègue." |
| `pipeline.py:546` | the exam bot's question, or the default |
| `pipeline.py:702` | "Je n'ai pas la réponse à cette question." + the default |
| `exam_bot.py:1042` | "Je vous passe le secrétariat." |

Eleven reasons, two scripted replies. Nine reasons currently speak the same
generic sentence, and `Escalation.transfer_to` is `None` at every single one —
`pipeline.py:304` constructs it that way unconditionally.

**The decision:** `safety_script(reason)` and `route(reason)` become the only
source of handover words and destinations, and the existing `transfer()` closure
calls them. The twelve inline escalation points keep their control flow.

**Why not route them all through `check()`,** which is what the stub's signature
invites: those paths were stabilised over two days of measured fixes — the
medical floor suppression, the `c'est bon` discrimination, the tier A/B ordering,
the post-LLM proposal check. A control-flow rewrite risks all of it for a gain
that is structural rather than behavioural. Consolidating the *wording* is
low-risk and immediately visible; consolidating the *branching* is neither.

`check()` still gets built, for the job in Decision 3 that nothing currently
does.

## Decision 2 — eleven reasons need eleven scripts, a priority, and a route

Proposed, to be reviewed before implementation. The wording rule is: say what
is happening, do not apologise twice, and never explain the internal reason.

| Reason | Priority | Script (proposed) | Route |
|---|---|---|---|
| `MEDICAL_URGENCY` | immediate | the emergency script — call 15, transferring now | `urgence` |
| `MEDICAL_ADVICE` | high | can't answer medical questions, passing you to someone who can | `secretariat_medical` |
| `RESULTS_REQUEST` | high | results are given by the radiologist, passing you on | `secretariat_medical` |
| `CALLER_REQUEST` | normal | of course, putting you through | `accueil` |
| `AGENT_REQUEST` | normal | passing you to a colleague | `accueil` |
| `FRUSTRATION` | high | apology, then putting you through to a person | `accueil` |
| `REPEATED_FAILURE` | normal | not managing to help, passing you on | `accueil` |
| `TURN_LIMIT` | normal | passing you on so this gets sorted | `accueil` |
| `OUT_OF_SCOPE` | normal | don't have the answer, passing you on | `accueil` |
| `AUDIO_QUALITY` | normal | can't hear well enough, passing you on | `accueil` |
| `SYSTEM_ERROR` | normal | technical problem, passing you on | `accueil` |

`emergency_script()` stays a separate function rather than a row in this table.
It is the one piece of wording that is not allowed to vary, it is the only one
that names an external emergency number, and keeping it apart means a careless
edit to the table cannot reach it.

### The emergency number, and a defect already written into the stub

The script does not need inventing. `data/raw/faq.csv`, id `urgence`, already
carries the centre's own wording in French and in Darija:

> Le centre n'est pas un service d'urgence. En cas d'urgence, appelez le SAMU au
> **190** ou rendez-vous aux urgences les plus proches. Je vous transfère aussi
> à un membre de l'équipe.

190 is SAMU in Tunisia. **The stub's docstring at `escalation.py:400` says
"call 15, transferring now"** — the French number, in a Tunisian centre's fixed
safety script. Nobody has shipped it, because the function body is `...`, but it
is written down as the specification and would have been implemented as written.

Two things follow:

- `emergency_script()` returns the FAQ's wording, not a new sentence, and the
  docstring gets corrected in the same commit. A test asserts the string
  contains `190` and does not contain `15`.
- The FAQ entry and the safety script must not be allowed to drift apart.

**Reversed during step 1.** This section first proposed reading the number out
of the `urgence` FAQ row at call time, so the two could not drift. That was the
wrong trade and the implementation does not do it. `emergency_script()` is the
one code path in the project that must never raise, never block on I/O and
never return an empty string, and `data/raw/faq.csv` is gitignored — on a fresh
clone the row is not there at all. A fixed safety script that can fail to load
is not a fixed safety script.

So the number is a constant, `handover.EMERGENCY_NUMBER`, and the drift guard
is a **test** that compares it against the corpus and skips when the corpus is
absent. Same protection, in CI instead of on a call.

## Decision 3 — the post-LLM check only covers booking turns

This is a genuine gap, found while writing this plan. `pipeline.py:731`:

```python
if proposed.action in allowed:
    with _timed(result, "proposal_safety"):
        rule = escalation.check_transcript(text, repaired=routed_text)
```

The re-check is inside the branch that applies a booking action. A turn ending
in `ANSWER`, `ASK` or `REFUSE` is never re-checked after the model has spoken —
including the grounded FAQ answer path added on 29 November, which returns
directly.

The pre-LLM check at the top of the turn still runs on every turn, so nothing is
unguarded. But Rule 2's wording is *"run after the LLM call so the model cannot
talk its way past them"*, and for two thirds of the action space that is
currently not what happens.

**The decision:** `check()` is where this gets fixed. It runs once, immediately
before the reply is spoken, on every turn regardless of action.

### Corrected during step 2 — the gap was worse, and the fix was different

Two things in the paragraphs above are wrong, and step 2 only works because
both were checked before anything was built.

**The old post-LLM check could not fire at all.** It is not merely narrow. It
calls `check_transcript(text, repaired=routed_text)` — the same function, on
the same two strings, that already ran at the top of the turn, and *without*
the `safety_flags` the earlier call passes. It is strictly weaker than the
check before it, so it can never catch anything that one missed. Rule 2's
post-LLM guarantee was satisfied in letter and empty in substance.

**Re-checking the model's reply would guard nothing.** The claim above — that
a model can give medical advice in its own sentence — is true, and irrelevant:
those words are never spoken. `decision.reply` is spoken at exactly one site
in `pipeline.py`, the `fallback_reason` branch, and on that branch the reply is
`fallback_decision()`'s fixed "Pouvez-vous répéter, s'il vous plaît ?" — not
model text. Every reply a caller hears is built by Python: a template, a FAQ
answer taken verbatim from the corpus, or that sentence. The model's words
reach `state.turns` and the trace and nothing else.

This also retires the risk logged at the bottom of this page about a post-check
firing on the centre's own FAQ wording. Nothing reads replies, so `grossesse`
and `claustrophobie` are never in scope.

**What is genuinely new after the model runs is `safety_mentions`** — the field
the agent schema already asks for, which `agent.py` parses into
`AgentDecision.safety_mentions` and nothing reads. That is the post-LLM check.

The value is specific and measured. The rules read the transcript, and the
transcript is whatever Whisper heard. `METAL_IN_BODY_PATTERNS` says so in its
own comment: a list of implant nouns "cannot be what a safety net depends on
when the transcriber mangles exactly these words". Measured, all four missed by
every transcript rule:

```
j'ai un pass maker                 -> no rule hit
j'ai un pass-maker, je peux … ?    -> no rule hit
عندي بيسمايكر                       -> no rule hit
andi stimulateur fi qalbi          -> no rule hit
```

The model sees the repaired text and the whole history, and normalises what it
understood into a French term. Run that term back through the rules and the net
catches what the transcript lost.

**The model does not get to escalate.** It reports a term; the term still has
to match a deterministic rule. That is this page's own constraint on the field
— *"it informs the conversation; it is not permitted to end it"* — and it is
the architecture in one function: the model widens what the rules can **see**,
never what they **decide**.

`WEAK_ADVICE_PATTERNS` is excluded from the mention path. Those phrasings are
medical only in context — "résultat", "compte-rendu" — and a bare term carries
none. Measured: eight ordinary terms a model might plausibly list
(`résultats`, `compte-rendu`, `ordonnance`, `genou`, `IRM`, `jeun`,
`accompagnant`, `""`) produce no hit.

**Placement.** The gate lives in `pipeline.finish()`, not at the twelve
escalation sites: every return path goes through `finish`, so "after the model,
before the reply is spoken" is that one line. A guard on `result.escalation`
stops `transfer()` — which calls `finish` itself — from recursing. The
pre-write check in the booking branch **stays**: it runs before `apply_action`
and its job is to stop an appointment being written, which is a different job
from stopping a reply being spoken. The booking case needs both.

## Decision 4 — scrub the name by its known value, not by guessing

`scrub_names()`'s docstring says "Replace detected person names with `[NAME]`".
Detection is the hard way, and in French it is a gazetteer or an NER model, both
of which miss Tunisian names and both of which flag `Genou` and `Thorax`.

Since 30 November the system *knows* the name: the caller gives it, Python
reads it with `state.resolve_patient_name`, and it is stored on
`state.patient_name` and nowhere else. Exact-value redaction of a string you
already hold is not a detection problem.

**The decision:** `scrub_names(text, known=...)` replaces the known name and its
parts, case-insensitively, and does not attempt open-ended detection. A general
detector can be added later as a second pass; it is not what makes the log safe.

**Added in step 3:** announcement frames, for a name a caller gives without
being asked. "Je m'appelle X", "au nom de X", "Monsieur X" announce a name
*structurally*, so the frame is the detector and whatever follows it goes.
That is still not a gazetteer and still not NER — it keys on our own
vocabulary, not on a list of names — so it inherits none of the problems
above.

Two consequences worth writing down:

- The agent's own read-back contains the name — *"au nom de Mohamed Ben Salah.
  Vous confirmez ?"* — so `TurnRecord.reply` needs scrubbing exactly as much as
  `TurnRecord.transcript` does. It would be easy to scrub only the caller side.
- The name is in the Gemini prompt for the rest of the call, via that same
  read-back in `history`. Scrubbing the log does not change that. See
  *Carried forward* below; it is a limitation to state, not a bug to fix.

## Decision 5 — a default salt is not anonymisation

`caller_ref(identifier, salt=None)` hashes a caller identifier. Tunisian mobile
numbers are eight digits: 10⁸ candidates. An unsalted SHA-256 of one is
recovered by exhaustive search in seconds on a laptop, and so is a hash with a
salt that ships in the repository.

**The decision:** the salt comes from `.env` through `config.py`, like every
other secret, and is never committed. If it is missing, `caller_ref` raises
rather than falling back to a default — a log that looks anonymised and is not
is worse than a log with an empty caller column.

`new_call_id()` is unrelated to this and needs no salt; it is a fresh
identifier per call, which is what `state.call_id` already is.

## Decision 6 — a date of birth and an appointment date look identical

`scrub_dates()`'s docstring sets the requirement: `[DOB]`, "leaving appointment
dates alone". Both are dates in French free text and nothing about their form
separates them.

What separates them is *when*. An appointment is inside the booking horizon —
`agenda.last_bookable_day()`, days ahead. A date of birth is decades behind.

**The decision:** a parsed date more than two years before today becomes
`[DOB]`; a date from today to the booking horizon is kept; anything between is
replaced, because the project has no use for it and the cost of keeping it is
unbounded.

**Corrected during step 3 — `book/dates.py` could not be reused.** This
section said to reuse it rather than write a second parser. `dates._DATE`
recognises the forms a caller uses for an *appointment* — ISO, "demain", a
weekday, "3 décembre" — and has no slash format and no "né le" at all, which
are the two forms a birth date actually arrives in. The year-threshold *rule*
carried over; the parser did not, and `logging_utils` has its own three
patterns.

The threshold also caught the first implementation's worst bug. An optional
separator in the phone pattern let `\d{2}\d{2}` read "2026" as two digit
groups, so `2026-12-03` matched as an eight-digit number and **every
appointment date in the log became `[PHONE]`**. Requiring a separator inside
each grouped alternative fixes it: a four-digit year can no longer start a
group.

## Decision 7 — what a logged turn is allowed to keep

`TurnRecord` has `transcript` and `reply` fields, so the specification already
assumes text is logged. The alternative — log only intents, scores, actions and
timings — is safer and makes the evaluation chapter much weaker, because no
failure can be read back and understood.

**The decision:** keep the text, scrubbed, and make the scrubbing the thing that
is tested hardest. `test_logged_turn_contains_no_raw_transcript` already exists
as a skipped test and is the right shape: it asserts on what reached the file,
not on what the scrubber returned.

`log_event()` takes no text at all — a backend failure, a cache miss, a retry —
so it needs no scrubbing and can be built first and used immediately.

## Carried forward — the provider prompt

Stated, not solved, as `docs/WP6.md:29` anticipated.

Every turn sends the caller's repaired utterance to Gemini as `caller`, and the
dialogue history with it. From 30 November that history can contain the
patient's name, in the agent's own read-back. The name is not sent as a
structured field — it lives on `state.patient_name`, not in `slots`, so it never
appears in `known_slots` — but it is in the prompt text.

This is not fixable without breaking the thing that makes the agent work: a
model cannot resolve "le droit je crois" or choose among five exam candidates
from a redacted utterance. The options are to accept it and say so, or to run
the agent against a local model (`use_local_llm` and `ollama_model` already
exist in `config.py`) so nothing leaves the machine at all.

**Recommendation:** accept it, document it in the report as a stated limitation
with this reasoning, and note the local-model path as the mitigation the
architecture already allows. A school project on simulated calls does not need
to solve data residency; it does need to show it knows the question exists.

## Plan of work

Five steps, each independently shippable and each leaving the suite green.

**Step 1 — the scripts and the routes. Done, 30 November.**
`emergency_script()`, `safety_script()`, `route()`, `priority_for()`,
`escalate_for()`, `no_escalation()`, all in a new leaf module
`guard/handover.py`.

The leaf module was not in the plan and is the only structural surprise. The
wording has to be reachable from both `intent_gate` and `escalation`, and
`escalation` already imports `intent_gate` for `IntentDecision`, so putting the
tables in `escalation` would have made the import circular. `handover.py`
imports nothing from `hermes`; `escalation` re-exports `Reason`, `Priority`,
`Escalation` and the functions, so every existing `escalation.Reason` caller is
untouched.

What changed behaviourally:

- All 11 reasons have distinct wording. Nine of them previously spoke the same
  generic "Je vous passe un collègue".
- `Escalation.transfer_to` is filled from `route()` and is no longer `None` on
  every escalation. `pipeline.py` built it as `None` unconditionally.
- `Priority.HIGH` is used for the first time — the two clinical queues and
  `FRUSTRATION`.
- A suspected emergency now reads the full script with SAMU **190**. It
  previously said "Je vous passe immédiatement un collègue." and named no
  number at all.
- No handover sentence is constructed outside `guard/`. `intent_gate`'s
  `TRANSFER_REPLIES` is derived from `safety_script()`, and `exam_bot`'s
  clinical-review line now ends with `handover.TRANSFER_CLAUSE`.

Tests: `tests/guard/test_handover.py`, 105 cases. Suite went 546 → 600, no
failures, no control flow changed.

**Step 2 — `check()` and the post-LLM gap. Done, 30 November.**
`check()` and `mentions_rule_hit()` in `guard/escalation.py`, called from
`pipeline.finish()` on every turn that reached the model.

Not what this page first specified: the model's *reply* is never spoken, so
checking it guards nothing, and the old post-LLM check was a strictly weaker
re-run of the pre-LLM one. The real post-LLM input is `safety_mentions`, which
was parsed and discarded. See the correction under Decision 3.

`intent` and `frustration` stay in `check()`'s signature, unused on purpose:
WP6 owns the frustration and retry policy in `DialogueState.record_frustration`
and `record_retry`, it works, and re-deciding it here would give one policy two
owners.

Tests: 24 more, across `tests/guard/test_escalation.py` and
`tests/test_text_pipeline.py`, including the end-to-end case — transcript
"pass maker", model reports `pacemaker`, call transfers to
`secretariat_medical` and no appointment is written. Suite 600 → 624.

**Step 3 — `scrub()` and `caller_ref()`. Done, 30 November.** The scrubbers,
the salted hash, and `LOG_SALT` in `config.py` and `.env.example`.
`tests/infra/test_logging_utils.py` went from 8 skipped to 21 passing, with
the two writer tests left for step 4. Suite 624 → 645.

Phone numbers are matched in the groupings people actually write — 2-3-3 for
Tunisia, 2-2-2-2(-2) for France, 3-3-2, and unbroken 8- and 10-digit runs,
with an optional `+216` / `00216`. Separators inside a group are **required**,
which is what keeps `2026-12-03` out of the pattern.

**One asymmetry came out of measuring, and it is now a rule.** Sweeping the
full scrubber across the FAQ corpus and every template the agent can speak —
82 strings — produced exactly one false positive:

```
Le centre se trouve au 12 avenue de la Liberté, Tunis …
Le centre se trouve au [ADDRESS], Tunis …
```

The centre's own address, from the `adresse` entry. Public information the
agent reads out, and redacting it costs readability for no privacy gain. So
`scrub_reply()` exists alongside `scrub()` and does **names only**. The reason
is structural, not a carve-out for one row: every reply a caller hears is
built by Python from the corpus or a template, so the only personal data that
can reach one is the patient's name in the read-back — a value the system
holds, removed by exact match. A caller can say anything, so the transcript
side gets everything.

Names use the two mechanisms from Decision 4 — known values, plus
announcement frames ("je m'appelle X", "au nom de X", "Monsieur X") for a name
given without being asked. No gazetteer, no NER.

**Step 4 — the writers. Done, 30 November.** All twelve functions, plus the
wiring in `pipeline.py`: one record per turn from `_finish_turn`, one summary
per call. `tests/infra/test_logging_utils.py` is 28 passing and 0 skipped — it
began the package with 8 skipped. Suite 645 → 654.

Three things worth keeping:

- **`log_turn` scrubs again on the way out**, although the pipeline already
  scrubbed on the way in. The scrubbers are idempotent, the cost is two regex
  passes on two short strings, and what it buys is that no future call site
  can forget. For the one rule in this project that must not fail quietly,
  that is the right trade.
- **A write never raises.** A full disk or a read-only mount is an operational
  problem; none of them is a reason to stop talking to a caller mid-booking,
  so the failure goes to the logger and the turn continues.
- **`caller_id` finally has somewhere to go.** `start_call` accepted it and
  discarded it, which is what left `patient_alias` as a per-call uuid4 in WP6.
  It now lives on the state for the length of the call and is written only as
  `caller_ref()`. Without `LOG_SALT` the column is empty and the logger warns
  — Decision 5's documented degradation, not a fake hash.

**A bug introduced and fixed inside the step.** The first wiring had
`end_call` write the summary. On a transfer, `end_call` runs *before* the
closing turn is appended — a transfer releases its hold, then speaks — so the
summary recorded `turns=0` for a call that had one, and landed in the file
above the turn it summarised. `end_call` now records the outcome and
`_finish_turn` flushes it once the last turn exists. The two paths that close a
call without speaking again, `run_call`'s `finally` and the Gradio session
release, call `flush_call_log` explicitly.

**`LOG_CALLS`** turns the whole thing off, and an autouse fixture in
`tests/conftest.py` uses it so the suite keeps that file's own promise to
"leave no artefacts". Verified: a full run writes no
`data/processed/calls.jsonl`.

**Step 5 — `get_logger()` / `setup_logging()`, and the docs. Done,
30 November.** `setup_logging` attaches to the `hermes` logger rather than the
root one, so importing the package does not reconfigure logging for whatever
else is in the process, and it is idempotent so repeated `get_logger` calls do
not stack handlers.

`docs/README.md` now says WP6 and WP7 are done and the test count is 654
rather than 139, and lists `data/processed/` with the call log beside the
agenda database.

Steps 1 and 2 are the ones a marker can see working. Step 3 is the one Rule 3
requires. Step 4 is what the evaluation chapter needs. If time runs out, it runs
out at Step 5.

## Acceptance criteria

All met except one, which was retired rather than met.

- [x] All 11 `Reason` values return a distinct script, and no handover sentence
  is constructed anywhere outside `guard/`.
- [x] `Escalation.transfer_to` is non-`None` on every escalation.
- [x] The medical rules run after the LLM on every turn, not only on booking
  turns. ~~and on the model's reply~~ — retired: no reply a caller hears is
  the model's, so the post-LLM input is `safety_mentions` instead. See
  Decision 3.
- [x] The eight anonymisation tests pass, unskipped — 28 now.
- [x] A logged call contains no name, phone number, date of birth, email,
  address or social security number, asserted against the file.
- [x] `caller_ref` raises without a configured salt.
- [x] An appointment date survives scrubbing; a date of birth does not.
- [x] Every log line parses as standalone JSON.
- [x] `docs/README.md` reflects reality.

## Open questions

1. ~~**The emergency number.**~~ Resolved while writing this plan: SAMU **190**,
   from `data/raw/faq.csv` id `urgence`. The stub's docstring says 15 and is
   wrong; see Decision 2.
2. **Does `FRUSTRATION` deserve `HIGH`?** `Priority.HIGH` is currently unused by
   anything. A frustrated caller is not a clinical priority, but they are the
   caller most likely to hang up.
3. **Retention.** Nothing says how long `call_log` is kept or who deletes it.
   For a school project the answer can be "the repository is the retention
   policy, and it is gitignored", but that should be a sentence somewhere
   rather than an omission.
4. ~~**Whether `read_turns`/`read_calls` are needed at all.**~~ Resolved in
   step 4: they earn their place as test infrastructure rather than as
   notebook helpers. A round trip through `log_turn` and back is the only way
   to assert on what *reached the file* instead of on what the scrubber
   returned, which is the distinction
   `test_logged_turn_contains_no_raw_transcript` is built on.

## Risks

**The wording consolidation touches every escalation path.** Eight sites, and
the escalation paths are the ones with the least test coverage relative to how
much they matter — 14 rule tests, and almost nothing on what gets *said*. Step 1
should add the missing assertions before it moves the strings, not after.

~~**`check()` re-checking the model's reply will fire on replies built from the
FAQ.**~~ Retired in step 2. Nothing reads replies, because no reply a caller
hears is the model's — so `claustrophobie` and `grossesse` were never in
scope. The risk was real for the design this page originally proposed; it
stopped existing when that design turned out to be guarding text nobody
speaks.

**The scrubber will be tested on invented data, not real data.** Rule 3 forbids
real caller data in a fixture, so every anonymisation test is written against
names and numbers someone made up. That is the correct trade, and it means the
tests prove the scrubber does what it was told, not that it is sufficient. Say
so in the report.
