# AI customer-support agent for SpotifyCares

An AI support agent for one Twitter brand, built on the Customer Support on Twitter dataset. It
takes a single incoming customer message, retrieves similar historical exchanges from the brand's
own reply history, makes one structured LLM call that classifies the intent and drafts a reply,
and then decides whether the draft can be sent or a human must take over. The escalation decision
is the point of the project: deterministic rules run before and after the model, the model's own
request for a human is one input rather than the final word, and every escalation carries a reason
a human can act on. The whole thing is evaluated against 160 hand-labelled held-out messages, with
two baselines on each of the three tasks, an LLM judge for reply quality, and an agreement study
that says how far that judge can be trusted.

Brand: **SpotifyCares**, chosen by a measured survey of the twelve highest-volume brands
(`docs/decision_log.md` entry 1). Inference: Groq's free tier. Retrieval: TF-IDF over 8,000
historical pairs.

## Headline results

n = 160 hand-labelled held-out messages. Tables are `results/summary.md` verbatim; the full
write-up is [`docs/report.md`](docs/report.md) and the cases behind it are `results/failures.md`.

### Intent
| system | accuracy | macro-F1 |
|---|---|---|
| majority | 0.125 | 0.022 |
| logreg | 0.463 | 0.463 |
| agent | 0.744 | 0.685 |

### Escalation (positive = escalate)
| system | precision | recall | missed-esc rate | unnecessary-esc rate | automation rate | weighted error |
|---|---|---|---|---|---|---|
| always | 0.487 | 1.000 | 0.000 | 0.512 | 0.000 | 0.512 |
| rules_only | 1.000 | 0.026 | 0.475 | 0.000 | 0.988 | 2.375 |
| agent | 0.639 | 0.885 | 0.056 | 0.244 | 0.325 | 0.525 |

### Reply quality (LLM judge, 1-5)
| system | n | grounded | correct | tone | actionable | overall | share overall>=4 | parse fail |
|---|---|---|---|---|---|---|---|---|
| agent | 160 | 3.24 | 3.27 | 4.51 | 3.33 | 3.07 | 0.46 | 0 |
| canned | 40 | 2.85 | 2.10 | 3.83 | 2.27 | 2.12 | 0.15 | 0 |
| nn | 160 | 4.95 | 2.64 | 4.38 | 2.96 | 2.66 | 0.38 | 0 |

On the three tasks the agent leads every baseline on intent (0.744 accuracy vs 0.463 for TF-IDF
logistic regression) and on judged reply quality (3.07 overall vs 2.66 for nearest-neighbour),
and it automates 32.5% of messages. **On the cost-weighted escalation metric it is 0.013 worse
than simply escalating everything** (0.525 vs 0.512), because it misses 9 of the 78 true
escalations; always-escalate has no misses but automates nothing. The report treats that
trade-off in full.

The evaluation has been run live against Groq: `results/` holds the artifacts and
`data/cache/llm_cache.jsonl` is committed so `make reproduce` replays them offline with no key.
The escalation thresholds in `src/support_agent/config.py` were tuned on the 40-row dev slice,
never on the golden set — `docs/decision_log.md` entry 7 records the grid, the recall/automation
trade-off it bought, and the two caveats worth knowing (the confidence gate turned out inert, and
the dev slice contains no `app_bug` row). The judge model id is verified against the live
`/models` list in entry 5.

## Quickstart

```bash
make setup       # creates .venv and installs the package with its dev extras
make reproduce   # offline replay of the committed LLM cache; no API key needed
make test        # 62 tests, all offline, no network calls
make demo MSG="my playlist vanished after the update"   # one message, needs a key
```

`make reproduce` sets `LLM_OFFLINE=1`, which makes any prompt that is not already in
`data/cache/llm_cache.jsonl` raise `CacheMissError` instead of calling out. The run either
reproduces exactly or fails loudly. It rewrites `results/` in place, and the cache hit/miss
counter in `metrics.json` is the only value that changes. It replays all 520 cached responses in **about 5.5 seconds**,
so the whole check is under a minute after `make setup`, against an assignment budget of 15
minutes. Its `summary.md` is byte-identical to the committed one.

`make demo` calls the live API, so it needs a key. Everything else in the quickstart is offline.

## Running it live

A live run needs a Groq API key. The free tier is enough, but it is a real constraint.

```bash
cp .env.example .env      # then paste your key into GROQ_API_KEY
make data                 # download twcs.csv and rebuild corpus.csv + holdout.csv (~30s)
make golden               # re-sample the unlabelled golden/dev sheets (labels are committed)
make eval                 # full evaluation: agent, six baselines, blinded judge -> results/
```

Useful flags on the harness itself:

```bash
.venv/bin/python -m support_agent.eval.run --skip-judge --out results_tmp   # metrics, no judge calls
.venv/bin/python -m support_agent.eval.run --limit 20 --out results_smoke
.venv/bin/python -m support_agent.eval.tune                             # thresholds, dev slice only
```

**`--limit` writes to the same output directory and overwrites whatever is there.** A twenty-row
smoke run started with `--out results` will replace a full `results/`. `--skip-judge` does the same
damage more quietly: pointed at `results/` it overwrites the committed reply-quality table with a
judge-less one. Pass a different `--out`,
as above, when you want to keep the full results.

**Daily budget.** Groq's free tier caps tokens per day per model, in the region of 200K. A full
golden run is 160 agent calls plus roughly 360 judge calls, and the judge model has its own
separate budget. Three things follow, and all three are built in. Every response is cached by a
hash of its exact inputs, so nothing is ever paid for twice. Calls are spaced by a fixed minimum
interval for the per-minute limit. A per-day 429 raises `DailyLimitError`, which the harness
catches to stop cleanly, keeping every row it already has, so re-running tomorrow continues from
the cache instead of starting over. Expect a first full run to need two sittings.

## How the golden set was built

200 messages were sampled from the **time-held-out** slice only, so nothing the agent is scored on
is in the index it searches. The corpus is the earlier 75% of calendar days and the holdout is the
later 25%, split by day rather than randomly so no thread or same-day boilerplate straddles the
line. Sampling takes first turns only and stratifies by a keyword weak label, with a floor per
stratum, because a uniform sample would have been dominated by two intents and would have left the
rare ones unmeasurable.

Every row was then labelled by hand against `data/golden/labeling_guide.md`, a guide fixed before
labelling started, reading both the customer message and the brand's real reply, in batches of 40,
with a written justification on every one of the 200 rows. The weak label was wrong on 45.6% of
golden rows, which is the point of labelling by hand. The result is `golden_set.csv` (160 rows,
the evaluation ground truth) and `dev_set.csv` (40 rows, disjoint by `pair_id`, the only slice
thresholds may be tuned on).

Two things to know before quoting any number from it. The intent distribution is
stratify-then-relabel and is **not** a prevalence estimate. And the labels come from a single
AI-assisted labeller with no inter-annotator agreement figure. Both are stated plainly, with
everything else worth distrusting, in `docs/golden_set_notes.md`.

## Repository layout

```text
README.md                     this file
Makefile                      setup / data / golden / eval / reproduce / test / demo
pyproject.toml                dependencies and package metadata
.env.example                  template; only GROQ_API_KEY is required, and only for live runs

src/support_agent/
  config.py                   paths, model ids, thresholds, seeds; reads .env
  intents.py                  9 intents + other, keywords, weak labeller, prompt block
  rules.py                    pre_check on the message, post_check on the model output
  retrieve.py                 TF-IDF retriever over the corpus, cosine top-k
  llm.py                      the only module that calls an LLM; cache, rate spacer, daily cap
  agent.py                    prompt, JSON parsing, AgentDecision, SupportAgent.handle
  cli.py                      python -m support_agent.cli demo "message"
  data/                       download.py, build_pairs.py, sample_golden.py
  baselines/                  intent.py, reply.py, escalation.py (trivial + simple, each task)
  eval/                       metrics.py, judge.py, agreement.py, run.py, tune.py, failures.py

scripts/                      survey_brands.py, explore_intents.py, intent_deflection.py, judge_consistency.py
tests/                        16 test files, all offline
data/processed/SpotifyCares/  corpus.csv (8,000 pairs), holdout.csv (23,429 pairs)
data/golden/                  golden_set.csv (160), dev_set.csv (40), labeling_guide.md
data/cache/                   llm_cache.jsonl, committed so reproduction needs no key
results/                      written by make eval / make reproduce; failures.md by eval.failures
docs/                         see docs/README.md for the index
```

## Documents

`docs/README.md` is the full index. The ones a reviewer usually wants:

- [`docs/report.md`](docs/report.md): the write-up, with results against baselines, the top five
  failure modes, and what is misleading about the headline number.
- [`docs/architecture.md`](docs/architecture.md): both diagrams and one paragraph per component.
- [`docs/code_walkthrough.md`](docs/code_walkthrough.md): every file, a reading order, and "how to
  change X" recipes.
- [`docs/decision_log.md`](docs/decision_log.md): the non-obvious decisions, each with its cost.
- [`docs/intent_taxonomy.md`](docs/intent_taxonomy.md): the taxonomy and why each auto-handle flag
  is what it is.
- [`docs/golden_set_notes.md`](docs/golden_set_notes.md): sampling, labelling, distribution,
  hardest calls, limitations.
- [`docs/judge_rubric.md`](docs/judge_rubric.md): the rubric, the blinding, the known biases.
- [`docs/judge_agreement.md`](docs/judge_agreement.md): judge versus human agreement and the
  verdict on trusting the judge.
- [`docs/interview_prep.md`](docs/interview_prep.md): thirty questions with the file that backs
  each answer.
- [`docs/citations.md`](docs/citations.md): dataset, models, libraries, papers, AI assistance.

## Submission checklist

| Assignment deliverable | Where it is |
|---|---|
| A repository with a runnable pipeline, reproducible in under 15 minutes | `make setup && make reproduce`, driven by `Makefile` and `src/support_agent/eval/run.py`, replaying `data/cache/llm_cache.jsonl` with no API key |
| Golden evaluation set of 150-250 hand-labelled examples | `data/golden/golden_set.csv` (160 rows) plus `data/golden/dev_set.csv` (40 rows), 200 hand-labelled in total |
| A note on how it was sampled and labelled | `docs/golden_set_notes.md`, with the rules in `data/golden/labeling_guide.md` and the sampler in `src/support_agent/data/sample_golden.py` |
| Evaluation harness with automated metrics | `src/support_agent/eval/run.py` and `src/support_agent/eval/metrics.py`; output in `results/summary.md`, `results/metrics.json`, `results/intent_confusion.md` |
| LLM-as-judge with a rubric | `src/support_agent/eval/judge.py`, documented in `docs/judge_rubric.md`; scores in `results/judge_scores.csv` |
| Judge-versus-human agreement evidence | `src/support_agent/eval/agreement.py` and `scripts/judge_consistency.py`; write-up in `docs/judge_agreement.md` |
| Two baselines per task | `src/support_agent/baselines/intent.py`, `reply.py`, `escalation.py`: trivial and simple for intent, reply and escalation |
| Report, at most 6 pages | `docs/report.md` |
| Problem framing | `docs/report.md` section 1; the constraints it follows from are in `docs/superpowers/specs/2026-09-11-support-agent-design.md` |
| Results against the baselines | `docs/report.md` section 4, from `results/summary.md` |
| Top-five failure analysis | `docs/report.md` section 6, from `results/failures.md` (regenerate with `python -m support_agent.eval.failures`) |
| "What is misleading about my headline number" | `docs/report.md` section 7 |
| What one more week would buy | `docs/report.md` section 8 |
| Decision log of 10-15 non-obvious decisions | `docs/decision_log.md`, 15 entries |
