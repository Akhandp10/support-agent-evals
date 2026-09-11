# Design: AI Support Agent for one Twitter brand (Hiver SDE Intern assignment)

Date: 2026-09-11
Status: approved

## 1. Goal

Build, for one brand from the Kaggle "Customer Support on Twitter" dataset, an agent that for each
incoming customer message:

1. classifies it into a small intent set defined from the data,
2. drafts a reply grounded in how the brand historically resolved similar issues,
3. decides auto-handle vs escalate-to-human, with a stated reason,

and then **proves** it is trustworthy with a hand-labelled golden set, an evaluation harness
(automated metrics + LLM judge with human-agreement evidence), two baselines, a failure analysis,
and an honest "what is misleading about the headline number" section.

The proof is the primary deliverable. The agent is secondary.

## 2. Constraints

| Constraint | Consequence |
|---|---|
| Graders must reproduce headline results in < 15 minutes | Committed per-brand corpus + committed LLM response cache. `make reproduce` never needs a key. |
| LLM = Groq free tier (30 RPM, ~8K TPM, ~200K TPD per model) | One structured call per message. Persistent cache. Resumable runs. Small prompts. |
| Groq has no embeddings endpoint | Retrieval is local TF-IDF cosine similarity (scikit-learn). No embedding model download. |
| Python 3.14 on the dev machine | Pin deps that publish 3.14 wheels; fall back to 3.12 venv if a wheel is missing. |
| Candidate will be asked to explain and modify code live | Small, single-purpose modules; `docs/code_walkthrough.md`; `docs/interview_prep.md`. |
| Commits by repo-local identity only, no push | `git config --local` already set. No co-author trailers. |

## 3. Brand selection

Selected after download by a scripted survey (`scripts/survey_brands.py`) over all brands:

- number of customer→brand reply pairs (want ≥ 10K),
- median brand-reply length and fraction of replies that are only "DM us" boilerplate (want substantive replies),
- rough intent diversity (keyword cluster count).

Candidates: SpotifyCares, AppleSupport, AmazonHelp, Delta. The final choice and the numbers go into
the decision log. Everything downstream reads the brand from `config.py`.

## 4. Data pipeline

```
data/raw/twcs.csv (gitignored, ~500 MB)                  <- download.py (Kaggle zip, no auth; HF mirror fallback)
   └─ build_pairs.py: thread reconstruction via in_response_to_tweet_id / response_tweet_id
        └─ data/processed/<brand>/pairs.parquet          (customer_text, brand_reply, ts, thread_id, turn_index)
             ├─ time split: first 75% of days -> corpus (retrieval + baseline training)
             └─ last 25% of days -> holdout pool -> golden set sampling
```

Cleaning: strip @mentions of the brand, collapse whitespace, drop empty/URL-only messages, keep
emojis. Only the **first customer message** of a thread is an "incoming message" for the agent;
later turns are kept for context display only.

Committed artifacts: `data/processed/<brand>/corpus.csv` (≤ 10 MB, capped at ~8K pairs if needed)
and `data/golden/golden_set.csv`. Raw data is never committed.

## 5. Intent taxonomy

Derived from the corpus (keyword clustering + manual reading of ~300 messages), 7–9 intents plus
`other`. Each intent is a dataclass in `intents.py` with: name, definition, 3 examples,
`auto_handle_allowed: bool`, and typical resolution pattern. The taxonomy doc lives in
`docs/intent_taxonomy.md` and is the labelling guide's source of truth.

## 6. Agent

```
message
  → rules.pre_check()      hard escalation triggers: explicit human request, legal/safety words,
                            account takeover / fraud / unauthorized charge, PII (card/phone/email), abusive language
  → retrieve.top_k(k=3)    TF-IDF over corpus customer_text; returns (customer_text, brand_reply, score)
  → llm.structured_call()  one JSON response: intent, confidence (0–1), draft_reply, escalate (bool), reason
  → rules.post_check()     force escalate if: confidence < τ_c, max retrieval score < τ_r,
                            intent.auto_handle_allowed is False, draft contains forbidden promises
                            (refund amounts, delivery dates, "guaranteed"), draft > 280 chars
  → AgentDecision          {intent, confidence, draft_reply, escalate, reason, evidence: [pair ids], rule_hits}
```

Prompt: brand persona + intent definitions + 3 retrieved exchanges + output schema. Temperature 0.
Thresholds τ_c, τ_r live in config and are tuned on a 40-example dev slice, never on the golden set.

CLI: `python -m support_agent.cli demo "my playlist disappeared"` prints the decision.

## 7. LLM layer

- `llm.py`: OpenAI-compatible client pointed at Groq. `chat(model, messages, json_mode) -> str`.
- Cache: `data/cache/llm_cache.jsonl`, key = sha256(model + json(messages) + params). Read-through,
  append-on-miss, committed to git. `LLM_OFFLINE=1` makes a cache miss raise instead of calling.
- Rate limiting: token bucket at 25 RPM; on HTTP 429 sleep for `retry-after` (or exponential backoff),
  on daily-cap 429 exit cleanly with a resume message. All runners are idempotent and resumable.
- Models (config, overridable by env): agent = `openai/gpt-oss-120b`; judge = `qwen/qwen3.x-27b`
  or `llama-3.3-70b-versatile` (different family from the agent); simple-classifier baseline uses no LLM.
  Implementer verifies IDs against `GET /openai/v1/models` when the key is present.

## 8. Golden set

- Size: 150–200 first-turn customer messages from the holdout pool.
- Sampling: stratified by keyword-cluster so rare intents get ≥ 8 examples; remainder random;
  seed fixed; the sampling script is committed.
- Labels per row: `intent`, `should_escalate` (bool), `escalation_reason` (enum: none, needs_account_access,
  billing_dispute, safety_legal, abusive, ambiguous, out_of_scope), `reference_reply` (real brand reply),
  `notes`.
- `docs/golden_set_notes.md`: sampling method, labelling rules, edge-case rulings, known ambiguity,
  and an explicit note that the labels were produced with AI assistance and then reviewed by the candidate.
- A 40-example dev slice is sampled separately from the holdout pool for threshold tuning.

## 9. Baselines

| Task | Trivial | Simple | Agent |
|---|---|---|---|
| Intent | majority class | TF-IDF + logistic regression trained on weakly-labelled corpus (keyword rules) | LLM |
| Reply | fixed canned template | nearest-neighbour: return historical brand reply verbatim | LLM RAG draft |
| Escalation | always escalate | rules layer only | rules + LLM |

## 10. Evaluation harness

`python -m support_agent.eval.run --golden data/golden/golden_set.csv --out results/`

- Intent: accuracy, macro-F1, per-class F1, confusion matrix (markdown).
- Escalation: precision, recall, F1 for the "escalate" class; missed-escalation rate; and
  cost-weighted error with a missed escalation costing 5× an unnecessary one (justified in report).
- Reply quality (LLM judge): rubric 1–5 on groundedness (uses only facts present in retrieved evidence),
  correctness vs reference reply, tone (brand-appropriate), actionability. Judge sees message,
  reference reply, evidence, candidate reply; not which system produced it. Position/identity blinding.
- Judge agreement: 60 candidate replies (mixed systems) with human 1–5 overall scores in
  `data/golden/human_judge_labels.csv`; report quadratic-weighted Cohen's κ, Spearman ρ, and
  exact/±1 agreement. Judge self-consistency: two judge runs at temperature 0 vs 0.7, report κ.
- Outputs: `results/metrics.json`, `results/*.md` tables, `results/failures.md` (worst 25 examples
  auto-extracted for the failure analysis), `results/predictions.csv`.

Headline number: agent vs baselines on all three tasks in one table.

## 11. Repository layout

```
README.md                      quickstart, headline results table, link to report
Makefile                       setup / data / golden / eval / reproduce / test / demo
pyproject.toml                 deps: pandas, pyarrow, scikit-learn, openai, python-dotenv, pydantic, pytest, tabulate
.env.example
src/support_agent/
  config.py  intents.py  rules.py  retrieve.py  llm.py  agent.py  cli.py
  data/download.py  data/build_pairs.py  data/sample_golden.py
  baselines/intent.py  baselines/reply.py  baselines/escalation.py
  eval/metrics.py  eval/judge.py  eval/agreement.py  eval/run.py
scripts/survey_brands.py
data/processed/<brand>/corpus.csv   data/golden/*.csv   data/cache/llm_cache.jsonl
results/
tests/
docs/
  report.md  decision_log.md  architecture.md  code_walkthrough.md  intent_taxonomy.md
  golden_set_notes.md  judge_agreement.md  interview_prep.md  citations.md
```

## 12. Testing

pytest, offline only: thread reconstruction on a toy CSV; rules pre/post checks; cache hit/miss and
offline mode; metric functions on hand-computed cases; agreement statistics vs known values; agent
pipeline with a fake LLM.

## 13. Out of scope (stated in report)

Multi-turn dialogue state, sending replies, fine-tuning, embeddings/vector DB, multi-brand routing,
UI, Banking77 secondary dataset (mentioned as a not-taken option with reasoning).
