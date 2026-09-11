# Interview prep

Thirty questions this submission invites, with a short answer and the file, function or
document that backs it. Every answer should be checkable live, in the repository, in under a
minute. Three live-modification exercises follow at the end.

## Data and framing

**1. Why SpotifyCares and not the biggest brand in the dataset?**
Because the criterion is whether the brand's replies contain real resolution steps, not volume.
`scripts/survey_brands.py` measures pair count, median reply length, deflection share, resolution
step share and non-English share for the top twelve brands. SpotifyCares has 43,092 pairs, 17.5%
resolution-step share and 0.8% non-English customer traffic. AmazonHelp has four times the volume
but 10.1% resolution steps and 7.9% non-English. The first pass picked AmazonHelp on a narrower
metric and was revised. Backed by `docs/decision_log.md` entry 1, which keeps both passes.

**2. Why pairs and not whole threads?**
The agent answers one incoming message, and the brand's first reply to that message is the closest
thing in the data to a ground-truth resolution. `build_pairs` in
`src/support_agent/data/build_pairs.py` deduplicates by customer tweet id so only the first reply
counts. `turn_index` still records thread depth as metadata, so multi-turn is available later
without being required now.

**3. Why split by calendar day instead of randomly?**
A random split can put two replies from the same thread, or the same day's boilerplate, on both
sides. A retrieval agent would then find a near-twin of the message it is being scored on.
`time_split` in `build_pairs.py` floors timestamps to the day and cuts at 75%, so
`corpus.created_at.max() < holdout.created_at.min()`. Decision log entry 3.

**4. How did you arrive at the taxonomy?**
`scripts/explore_intents.py` runs TF-IDF plus KMeans over first-turn corpus messages and prints
cluster terms with samples. The clusters did not map onto intents, because KMeans cuts on
vocabulary while the taxonomy has to cut on what is broken and who can fix it. So the
song/album/playlist clusters were split three ways and the account blob three ways. Derivation is
in `docs/intent_taxonomy.md`, cost in decision log entry 4.

**5. Why nine intents plus `other`?**
Nine is where every intent still clears roughly 3% of first-turn traffic and still has a
resolution pattern no other intent shares. A tenth candidate either fell under 3% or duplicated
another intent's resolution. `INTENTS` in `src/support_agent/intents.py`;
`tests/test_intents.py::test_taxonomy_shape` pins the range at 8 to 10.

**6. `other` is 32% of first-turn traffic. Is that not too much?**
About half of it is genuinely unactionable, which is praise, jokes and job pitches. The other half
is weak-labeller recall failing on messages with no keyword. That distinction matters because
`other` here is the weak label, not the hand label: on the golden set `other` is 12.5%. Decision
log entry 4 and the distribution table in `docs/golden_set_notes.md` section 3.

## The agent

**7. Why one LLM call and not three?**
The module docstring at the top of `src/support_agent/agent.py` says it: the Groq free tier gives
roughly 200K tokens per day per model, three calls per message across a 200-example evaluation
does not fit, and intent, draft and escalation all condition on the same evidence anyway. The cost
is that a bad intent contaminates the draft in the same response.

**8. Why put rules around the model at all?**
Because a model's judgement about its own confidence is not evidence, and the escalation decision
has to be auditable. The docstring in `src/support_agent/rules.py` states this. In
`SupportAgent.handle`, `escalate = bool(hits) or llm_escalate`, so a rule can force an escalation
the model did not want, and the model can ask for one no rule caught. Neither side can silently
auto-handle.

**9. Walk me through `handle()`.**
`src/support_agent/agent.py`, about fifteen lines. Run `pre_check` on the raw message; retrieve
top-3 evidence; build the prompt and make one JSON-mode call; parse; coerce an unknown intent to
`other`, a non-numeric confidence to 0.0, and an unparseable response to escalate-with-reason;
run `post_check` with the top retrieval score; the union of pre and post hits plus the model's own
flag decides escalation; join the reasons.

**10. What happens if the model returns markdown fences or prose around the JSON?**
`parse_llm_json` strips fences, then falls back to the first balanced-looking `{...}` in the text,
then gives up and returns `{}`. An empty dict is treated as confidence 0, escalate true, reason
"Model returned unparseable output". Covered by
`tests/test_agent.py::test_parse_llm_json_tolerates_fences_and_garbage`.

**11. Why TF-IDF and not embeddings or a vector database?**
Stated in the `src/support_agent/retrieve.py` docstring. Groq has no embedding endpoint, so
embeddings would have meant a second provider or a local model, and a laptop-only TF-IDF fit over
8000 rows keeps reproduction inside the fifteen-minute budget. The cost is lexical matching only:
a paraphrase with no shared vocabulary retrieves nothing useful, which shows up as a low top score
and, correctly, as an escalation.

**12. What is the retrieval score actually used for?**
Two things. It ranks the evidence put into the prompt, and its top value is an evidence-strength
signal. `post_check` raises `weak_evidence` when the best match is below `RETRIEVAL_THRESHOLD`.
So "the brand has never seen anything like this" becomes a reason to involve a human rather than a
reason to improvise.

**13. Where did 0.0 and 0.3 come from?**
`src/support_agent/eval/tune.py` grid-searches six confidence values against six retrieval values
on `data/golden/dev_set.csv` and picks the pair with the lowest cost-weighted error, breaking ties
towards higher automation. It calls the agent once per dev message with both thresholds at zero
and re-applies `post_check` post hoc, so the whole grid costs one pass of LLM calls. It picked
`conf_threshold=0.0, retr_threshold=0.3` (weighted error 0.25, escalation recall 0.963, automation
rate 0.225) and those are what `config.py` ships. Two caveats I would raise before anyone leaned on
them, both in decision log entry 7. First, **the confidence axis is inert**: all six confidence
values produce byte-identical metrics at every retrieval value, so 0.0 is the first of six tied
candidates under the tie-break, not a measured optimum. The agent is confident almost everywhere
(median 0.97) and the few low-confidence rows already escalate for an independent reason, so the
gate changes no decision on this slice. Shipping 0.0 says that plainly; shipping 0.6 would have
implied a gate that was doing work. Second, **`retr=0.3` is the top of the grid and it won by one
dev row** — recall 25 → 26 of 27 true escalations, paid for with four more unnecessary escalations
and a third of the remaining automation. The search stopped at its own edge on a 40-row slice, so
the right next step is to widen the grid, not to trust the third decimal.

**14. Why is `other` never auto-handled?**
Because `other` means "I could not tell what this is". A reply written without knowing the intent
is exactly the reply that should not go out unreviewed. `auto_handle_allowed=False` on `other` in
`intents.py`, enforced by `tests/test_intents.py::test_other_is_never_auto_handled`, and read by
the `intent_not_auto_handleable` branch of `post_check`.

**15. Why are account, billing and subscription always escalated?**
Measured, not assumed. For each weak-labelled intent, decision log entry 4 counts how often the
brand's own first reply deflects to DM instead of giving a step in-thread. Those three intents
deflect in 74.6% to 88.2% of replies; the six auto-handle intents in 8.9% to 23.1%
(`how_to_question`, the weakest call, at 39.0%). Reproduce with `scripts/intent_deflection.py`. That line
coincides with the account-access, money-movement, policy-exception rule.

## Evaluation

**16. How was the golden set built?**
`src/support_agent/data/sample_golden.py` samples first turns of the held-out slice, stratified by
the keyword weak label with at least 8 rows per stratum for golden and 2 for dev, seeds 42 and 43,
dev excluding every golden `pair_id`. Then 200 rows were hand-labelled in five batches of 40
against `data/golden/labeling_guide.md`, reading each message and the brand's real reply, with a
written note on every row. Full record in `docs/golden_set_notes.md`.

**17. Why stratify, and what does that cost you?**
Without it, 160 random rows would have been mostly `other` and catalogue questions, and
`feature_request` and `how_to_question` would have been unmeasurable. The cost is that the golden
set's intent distribution is stratify-then-relabel and is not a prevalence estimate.
`content_availability` at 20.0% and `feature_request` at 16.3% are artefacts of sampling, not
facts about Spotify's inbox. Golden notes sections 1 and 5.

**18. What does `should_escalate` mean, exactly?**
Not "the brand sent a DM". It means a correct, safe reply cannot be composed in public without a
human. Four triggers: account access, money movement, a safety, legal, abuse or PII flag or an
explicit request for a person, and too little information to answer at all. Section (b) of
`data/golden/labeling_guide.md`. One consequence worth owning: where the brand's own first reply
was a bare "DM us your email" with no step, the brand itself judged the message to need a human,
and six rows turn on that rule.

**19. One person labelled the golden set, with AI assistance. Why should I trust it?**
You should not trust it unconditionally, and the repository says so in the provenance note at the
top of `docs/golden_set_notes.md`. What is offered instead of trust is auditability: every row
carries a written justification, the guide was fixed before labelling started, the nine rows
changed in the review round are listed with the reason, and `tests/test_golden_integrity.py`
checks the label contract on every test run. The missing piece is a second annotator and an
inter-annotator agreement figure, and it is listed as a limitation, not glossed over.

**20. What are the baselines and why those?**
Two per task, as the assignment asks. Intent: majority class, and TF-IDF plus logistic regression.
Reply: one canned deflection, and the nearest historical reply returned verbatim. Escalation:
escalate everything, and the rules layer with no model. The trivial ones show what a number means
when nothing is learned; the simple ones show what the LLM adds over cheap classical methods.
`src/support_agent/baselines/`. The escalate-everything baseline is the honest one: it gets 100%
recall and 0% automation, which is the trade-off the whole project is about.

**21. Why is the logistic-regression baseline trained on weak labels?**
`TfidfLogRegIntent.fit_weak` trains on keyword weak labels over the corpus, so no hand label is
ever used for training and the golden set stays purely an evaluation set. It also keeps the
baseline honest: it is what you would have without any labelling effort.

**22. How is the judge blinded?**
`build_judge_messages` in `src/support_agent/eval/judge.py` passes exactly four things: the
customer message, the reference reply, the evidence, and the unlabelled candidate. The system
prompt names only the brand. `tests/test_judge.py::test_judge_prompt_is_blind_to_system_identity`
lowercases the built prompt and asserts that none of `baseline`, `llm`, `gpt`, `nearest`,
`canned`, `system a` or `system b` appear anywhere in it.

**23. How do you know the judge is any good?**
Two pieces of evidence, both in `docs/judge_agreement.md`. Quadratic-weighted kappa between the
judge's `overall` and sixty human-scored replies is 0.561 [0.350, 0.711], Spearman 0.591 [0.372,
0.760], computed by `eval/agreement.py`. `scripts/judge_consistency.py` re-scores forty replies at
temperature 0.0 and 0.7 and finds self-agreement kappa 0.704. The verdict came out as expected: the
judge is usable for ranking systems (exact agreement 0.38) and not for scoring individual replies.
Known biases, including length preference, self-preference and reference anchoring, are listed in
`docs/judge_rubric.md` section 4; reference anchoring shows up concretely in the five disagreements
walked through in `docs/judge_agreement.md`.

**24. Why quadratic-weighted kappa rather than accuracy?**
Because a 4-versus-5 disagreement on a 1-5 rubric is nearly agreement and a 1-versus-5 is a
complete failure, and accuracy treats them the same. Quadratic weighting penalises by squared
distance. `weighted_kappa` in `src/support_agent/eval/agreement.py`, which also returns 0.0 rather
than NaN when one rater's scores have no variance, the conservative reading.

**25. Why is a missed escalation five times an unnecessary one?**
It is a stated assumption, not a measured fact, and the docstring of
`src/support_agent/eval/metrics.py` says so in those words. The two errors are not symmetric:
auto-handling something that needed a human can harm the customer and is invisible until they
complain, while an unnecessary escalation costs an agent a minute. Five is a round number chosen
to encode the asymmetry. Sensitivity to it belongs in the report.

## Engineering

**26. How does a grader reproduce this without an API key?**
`make reproduce` sets `LLM_OFFLINE=1`. `LLMClient.chat` hashes model, messages, temperature, JSON
mode and max tokens into a cache key and serves the committed
`data/cache/llm_cache.jsonl`. A prompt that is not in the cache raises `CacheMissError` rather
than calling out, so the offline run either reproduces exactly or fails loudly.

**27. What happens when Groq's daily cap is hit mid-run?**
`_groq_transport` inspects the 429 text and raises `DailyLimitError` when it mentions a per-day,
TPD or RPD cap. `eval/run.py` catches it, prints how many rows completed, and stops. Everything
already answered is in the cache, so re-running tomorrow continues from there rather than starting
over. Per-minute 429s are different: those are retried with backoff, preferring the `Retry-After`
header.

**28. What would break in production?**
Short version: multi-turn context, because the agent is single-turn by construction; drift, since
the corpus is a frozen 2017 snapshot and a lexical retriever inherits its vocabulary; and the
escalation queue, since nothing here measures what happens after a human gets the ticket. The full
list, with what is misleading about the headline number, is section 7 of `docs/report.md`.

**29. What did you deliberately not build?**
Multi-turn dialogue state, sending replies, fine-tuning, embeddings and a vector database,
multi-brand routing, a UI, and the Banking77 secondary dataset. Section 13 of the design spec, and
section 1 of the report, each with a line of reasoning.

**30. Show me a live modification.**
Section 3 of `docs/code_walkthrough.md` has the recipes, and the three exercises below are the
ones worth having practised.

## Live-modification exercises

Practise these end to end, on a timer, until each one runs and the suite is green.

### Exercise A: add an intent

Say the interviewer asks for `ads_complaint`, covering free-tier users complaining about ad
frequency or volume.

- Edit `src/support_agent/intents.py`. Add an `Intent` to `INTENTS` before `other`, with a
  definition ending in a full stop, at least two examples, `auto_handle_allowed`, and keywords.
  Placement matters: earlier entries win ties in `weak_label`.
- Raise the upper bound in `tests/test_intents.py::test_taxonomy_shape` from 10 to 11, and, if the
  new definition pushes the prompt block over 1150 characters, raise the cap in
  `test_definitions_block_is_compact_and_complete` with a comment saying why.
- Add the intent to `docs/intent_taxonomy.md` and `data/golden/labeling_guide.md`, including its
  two borderline rulings.
- Say out loud what this costs: no golden row carries the new label, so per-class metrics for it
  are undefined until the affected rows are re-read. That answer matters more than the code.

### Exercise B: make the PII rule stricter

The current `pii` pattern in `src/support_agent/rules.py` catches card-like digit groups, email
addresses and phone numbers. Suppose the interviewer wants IBAN-shaped strings and long digit runs
caught too.

- Edit the `pii` entry in `_PRE`. Keep it one compiled regex and keep the reason string accurate,
  because that string is what a human reads in the escalation queue.
- Add two tests to `tests/test_rules.py`: one message that must now fire, and one that must not.
  The second matters more. `test_routine_complaints_are_not_abusive_or_pii` exists precisely
  because an over-broad PII rule escalates everything and then looks excellent on recall.
- Note the knock-on effect: `pre_check` is also the `RulesOnlyEscalation` baseline, so a stricter
  rule moves the baseline's numbers as well as the agent's. Re-run
  `.venv/bin/python -m support_agent.eval.run --skip-judge --out results_tmp` before quoting anything.

### Exercise C: add a metric

Say the interviewer wants the share of auto-handled replies that exceed the character cap, or a
false-alarm ratio alongside the existing escalation numbers.

- Add the computation to `escalation_metrics` in `src/support_agent/eval/metrics.py`, returning it
  as a new key in the same dictionary.
- Add a hand-computed case to `tests/test_metrics.py`. The existing tests deliberately use inputs
  small enough to verify on paper.
- Add a column to the escalation table in `_summary_md` in `src/support_agent/eval/run.py`.
  `metrics.json` picks up new keys with no change, because it serialises the whole dictionary.
- Re-run `make reproduce`. A new metric over existing predictions costs no API calls, which is the
  point of caching predictions to CSV rather than recomputing them.
