# AI customer-support agent for SpotifyCares

Every number here comes from `results/` and reproduces offline with `make reproduce`. Every failure
case cites a `golden_id` you can look up in `results/failures.md` and `data/golden/golden_set.csv`.

## 1. Problem framing

SpotifyCares answers public tweets. A useful agent for that queue has to do three things and refuse
to do a fourth.

It has to say what the customer is asking about, draft something a human could send unedited, and
decide whether a human is needed at all, with a reason an agent can act on. What it must not do is
auto-send anything touching an account, money, or a policy promise. A wrongly escalated ticket costs
an agent a minute. A wrongly automated one can cost a customer their subscription, and
`eval/metrics.py` prices that asymmetry at 5 to 1.

That last constraint is what the taxonomy encodes. `account_access`, `billing_and_refund`,
`subscription_plan` and `other` carry `auto_handle_allowed=False` in `intents.py`, so the agent
never sends a reply on those intents however confident it is. "Good" here means recall on escalation
first, automation rate second, reply quality third.

Deliberately not built, one line of reasoning each:

- **Multi-turn dialogue.** The evaluation unit is one incoming message, so dialogue state would be
  untested code, and it changes what "escalate" means.
- **Actually sending replies.** No Twitter credentials, and a submission that can post to a real
  brand account is a liability.
- **Fine-tuning.** 8,000 pairs will not beat a 120B model prompted with retrieved examples, and it
  would cost the reproducibility the cache buys.
- **Embeddings or a vector database.** Groq exposes no embedding endpoint, and TF-IDF fits on a
  laptop in seconds. Section 6 argues this was the wrong economy.
- **Banking77 as a second dataset.** Its intents are banking, not streaming, so adding it would have
  measured transfer learning.
- **A UI.** A CLI demo and a results directory prove the same things in an hour instead of a day.

## 2. System

One incoming message runs through a sandwich. Deterministic rules check the raw text first
(`human_requested`, `safety_legal`, `pii`, `abusive`). A TF-IDF retriever pulls the three most
similar historical exchanges from `corpus.csv`. One LLM call (`openai/gpt-oss-120b`,
`reasoning_effort="low"`, temperature 0) returns JSON with an intent, a self-reported confidence, a
draft reply, an escalate flag and a reason. Rules then check the output (`low_confidence`,
`weak_evidence`, `intent_not_auto_handleable`, `forbidden_promise`, `too_long`). If any rule fires,
or the model asked for a human, the decision is escalate and the reason is the rule reasons joined
into a sentence. One call rather than three, because intent, draft and escalation share the same
context and the free tier does not stretch to 480 calls per evaluation.

```mermaid
flowchart TD
    A["Incoming customer message"] --> B["rules.pre_check<br/>human_requested, safety_legal, pii, abusive"]
    A --> C["Retriever.top_k<br/>TF-IDF cosine over corpus.csv, k = 3"]
    C --> D["agent.build_messages<br/>system prompt + intent definitions + evidence"]
    D --> E["LLMClient.chat<br/>cache lookup, else one Groq call"]
    E --> F["agent.parse_llm_json<br/>intent, confidence, draft_reply, escalate, reason"]
    F --> G["rules.post_check<br/>low_confidence, weak_evidence,<br/>intent_not_auto_handleable, forbidden_promise, too_long"]
    B --> H{"any rule hit<br/>or LLM asked to escalate?"}
    G --> H
    H -->|yes| I["AgentDecision escalate = True<br/>reason = joined rule reasons"]
    H -->|no| J["AgentDecision escalate = False<br/>draft_reply may be sent"]
```

## 3. Golden set

200 messages were drawn from the time-held-out slice only. The corpus is the earlier 75% of calendar
days, the holdout the later 25%, split by day so no thread straddles the line. Sampling takes first
turns only, stratified on a keyword weak label with a floor per stratum, because a uniform draw
would have been mostly catalogue questions and `other`. Every row was labelled by hand against
`data/golden/labeling_guide.md`, fixed before labelling started, with a written justification on all
200 rows. The weak label was wrong on 45.6% of them, which is the argument for hand labelling. The
result is `golden_set.csv` (160 rows, the ground truth) and `dev_set.csv` (40 rows, disjoint by
`pair_id`, the only slice thresholds were tuned on). Distribution, the ten hardest calls and the
limitations are in `docs/golden_set_notes.md`.

## 4. Results against baselines

n = 160. Tables copied from `results/summary.md`.

### Intent

| system | accuracy | macro-F1 |
|---|---|---|
| majority | 0.125 | 0.022 |
| logreg | 0.463 | 0.463 |
| agent | 0.744 | 0.685 |

The agent is 28 points above TF-IDF logistic regression. That gap is real but partly an artefact of
how the baseline was trained: logreg learns from the *weak* labels, which disagree with the hand
labels on 45.6% of rows, so it is reproducing a signal that is itself 46% noise. A baseline
cross-validated on the golden labels would score higher. Macro-F1 0.685 also hides two unmeasurable
classes: `playback_issue` and `how_to_question` have four rows each, so their F1 moves 0.25 per
row.

### Escalation (positive = escalate)

| system | precision | recall | missed-esc rate | unnecessary-esc rate | automation rate | weighted error |
|---|---|---|---|---|---|---|
| always | 0.487 | 1.000 | 0.000 | 0.512 | 0.000 | 0.512 |
| rules_only | 1.000 | 0.026 | 0.475 | 0.000 | 0.988 | 2.375 |
| agent | 0.639 | 0.885 | 0.056 | 0.244 | 0.325 | 0.525 |

This is the table the project turns on, and the agent loses it. Weighted error 0.525 is worse than
always-escalate's 0.512. The agent misses 9 of 78 true escalations; always-escalate misses none and
automates nothing. What the agent buys for those 9 misses is 32.5% of messages handled with no
human, which always-escalate cannot offer at any price. Rules-only is the other end: perfect
precision, 76 misses, weighted error 2.375, which says a keyword layer alone is not a safety
mechanism. Section 7 explains why the 0.013 gap is not a measurement.

### Reply quality (LLM judge, 1-5)

| system | n | grounded | correct | tone | actionable | overall | share overall>=4 | parse fail |
|---|---|---|---|---|---|---|---|---|
| agent | 160 | 3.24 | 3.27 | 4.51 | 3.33 | 3.07 | 0.46 | 0 |
| canned | 40 | 2.85 | 2.10 | 3.83 | 2.27 | 2.12 | 0.15 | 0 |
| nn | 160 | 4.95 | 2.64 | 4.38 | 2.96 | 2.66 | 0.38 | 0 |

The agent leads on overall, and section 5 confirms that ranking against a human. Read the nn row
carefully. Its groundedness of 4.95 is degenerate: the baseline returns a retrieved historical reply
verbatim and the judge is shown that same retrieval as the evidence, so the candidate *is* the
evidence and cannot be ungrounded. Correctness 2.64 is the honest column there, and the agent beats
it by 0.63. The agent's own weakest dimensions are groundedness and correctness, both near 3.2,
against tone at 4.51. It sounds like the brand and is right about two-thirds of the time.

## 5. Is the judge worth believing

`docs/judge_agreement.md` is the evidence. Sixty replies were hand-scored against the same rubric,
blind to the judge, with the system column masked. Quadratic-weighted kappa is 0.561, 95% CI
[0.350, 0.711]. Spearman is 0.591 [0.372, 0.760]. Exact agreement is 0.38, within-one 0.78. Judge
mean 2.85 against human mean 2.88, so there is no global leniency offset. The same judge re-scoring
the same replies at temperature 0.0 and 0.7 agrees with itself at kappa 0.704, measured on 40 agent
replies, which is the right comparison for the agent-slice kappa of 0.571 rather than for the
overall 0.561.

The verdict is narrow. Both scorers put the agent first, though not by the same distance: the human
by 1.23 points over its runner-up (canned at 2.30), the judge by 0.52 over its own (nn at 2.65).
Ranking is what the judge is used for and the ranking holds. Neither scorer separates nn from
canned, so that comparison is unsupported, and nobody should cite a single judge score about a
single reply when exact agreement is 0.38.

The disagreements matter more than the kappa, because they are one-directional. Seventeen judge
rationales use the word "invent", and those rows average 1.06 points *below* the human. Four praise
a candidate for matching the evidence exactly, and those average 1.50 points *above*. The judge is
measuring fidelity to retrieved text rather than whether a customer is helped. That bias runs
against the agent and for the retrieval baseline, so the agent's 3.07 against nn's 2.66 is, if
anything, understated. One qualification: the human scorer was an AI assistant applying the written
rubric, not a second person, so scorer and judge can be wrong in the same direction, and this study
would record that as agreement.

## 6. Top five failure modes

Full cases in `results/failures.md`, generated by `python -m support_agent.eval.failures`.

**1. The agent invents product facts and UI paths when retrieval gives it nothing.** Golden 28,
"how do i cancel my spotify?", got back *"Open Settings > Account > Your Plan and tap 'Cancel
Premium.'"* (transliterated to ASCII; the draft uses arrows and curly quotes). Golden 73 invented a
proration policy for the annual plan. Golden 142 invented
`podcasters.spotify.com` and an RSS submission flow. Golden 7 asserted that Spotify no longer
supports Facebook sync. All four scored 1 or 2 from the judge, and all four are labelled
`should_escalate=True`. The evidence column shows why. For golden 7 the three retrieved replies are
*"What's happening exactly?"*, *"Can you try the steps here"*, and a question about 3G versus WiFi.
TF-IDF over 60-character tweets retrieves the brand's tone, not its content, so the prompt carries
no product facts and the model falls back on what it remembers about Spotify. Fix: retrieve
help-centre articles instead, and treat any step absent from the evidence as a reason to escalate.

**2. An intent error into an auto-handleable class is a silent safety failure.** Golden 28 and 73
are labelled `subscription_plan`, which is not auto-handleable; the agent called both
`how_to_question`, which is. Golden 139 and 142 are labelled `other` for `out_of_scope`; the agent
filed them as `feature_request` and `how_to_question`. Those four misses would have been caught by a
correct intent prediction. The gate reads `auto_handle_allowed` on the *predicted* intent, so intent
accuracy and escalation safety are one number wearing two hats. The sharper half of this mode is the
other five misses: golden 7, 76, 108, 136 and 145 have a true intent that is itself auto-handleable,
so a perfect classifier would have auto-handled them too. Fix: check the top two predicted intents,
and stop treating intent as a sufficient statistic for routing.

**3. The agent writes "DM us" and still marks the row handled.** Golden 145: *"was logged out of my
account and now all my playlists have gone?!!"* The reply is *"Please DM us your account email or
username so we can look into your missing playlists."* The judge gave it 5 on every dimension. The
agent set `escalate=False`. Asking a customer to move to DM *is* a handover, and the labelling guide
counts it as one (rule b9), so this reply is at once the best thing the agent wrote and a missed
escalation. Golden 28 does the same thing, closing its invented cancellation walkthrough with "Need
more help? DM us!", and golden 73 ends "DM us your email!". Nine auto-handled drafts request a DM.
Three (28, 73, 145) are missed escalations and appear in `results/failures.md`; the other six (9,
39, 51, 94, 123, 140) are correct auto-handles, so they are in `predictions.csv` only. Fix: a
post-check rule treating any draft that asks for a DM or a channel switch as an escalation. It
catches 3 of the 9 misses and costs those 6 rows, 11.5% of the automated pile. At `miss_cost=5` that
is still a clear win: weighted error falls from 0.525 to 0.469, below always-escalate's 0.512, while
automation falls from 0.325 to 0.269. Like the diagnostic in mode 4, those two figures are
counterfactuals computed on the evaluation set, so they are what to expect, not what was measured.

**4. The retrieval gate does most of the escalating, mostly on the wrong rows.** 61 of the agent's
108 escalations involve `weak_evidence`, and 32 of the 39 unnecessary escalations are that rule
firing on its own. Golden 12, a plain iPhone X feature request the judge scored 4, escalated at a
top retrieval score of 0.217; golden 13 at 0.214. The median top score over all 160 rows is 0.319,
barely above the 0.3 threshold, so the rule thresholds vocabulary overlap rather than question
difficulty. As a diagnostic I recomputed the escalation metrics with `weak_evidence` removed:
weighted error drops to 0.450 and automation rises to 0.550, with misses going from 9 to 13. That
beats always-escalate on the same cost model. It is a post-hoc number on the evaluation set, so it
is a hypothesis for the next run rather than a result, but the retrieval gate is clearly the first
thing to re-tune.

**5. `other` is a routing decision wearing an intent's clothes.** It is the catch-all and it is
non-auto-handleable, so it turns up on both sides of the ledger. Golden 1 (a left-handed layout
complaint), 116 (iPhone X update timing), 11 and 18 were all filed as `other` and escalated
needlessly; the judge scored golden 1 a 5. Meanwhile golden 139 and 142 are labelled `other` for
`out_of_scope`, the agent filed them elsewhere, and they auto-handled. One label is being asked to
mean both "I do not know" and "a human must look at this". Fix: split it into `out_of_scope` and
`unclear`, both escalating, and let the model say which.

## 7. What is misleading about my headline number

The headline is intent accuracy 0.744 against 0.463. Here is what it hides.

**The agent loses the escalation comparison.** Weighted error 0.525 against always-escalate's 0.512.
The system this architecture exists to justify is, on its own primary safety metric, marginally
worse than a one-line baseline.

**And that comparison rests on a constant I chose.** `miss_cost=5.0` is an a priori guess in
`eval/metrics.py`. The break-even is **4.78**. The agent wins for any `miss_cost` below it and loses
above it. At 4.5 the agent is ahead, 0.497 against 0.512; at 5.0 it is behind. A 4.4% change in a
number nobody measured flips the ranking. I report the losing side because that is the honest side,
but neither result is a finding about the system.

**One of the two tuned knobs does nothing.** The confidence gate ships at 0.0. All six values in the
grid produced byte-identical metrics, because the agent reports confidence of at least 0.9 on 154 of
160 rows. The retrieval threshold of 0.3 won by one dev row out of 40, and 0.3 is the top of the
grid, so the search stopped at its own boundary. Read the configuration as "retrieval gate on,
confidence gate off", not as two calibrated numbers.

**The golden set is one AI-assisted labeller.** No second annotator, so no inter-annotator kappa.
The weak labeller disagreed on 45.6% of rows, which shows both that the hand labelling did work and
how much room there is to disagree.

**The intent distribution is not traffic.** Sampling stratifies on the weak label, so
`content_availability` at 20% and `feature_request` at 16% are artefacts of stratify-then-relabel.
Per-class numbers do not transfer to a production queue, and macro-F1 weights a four-row class like
a thirty-two-row one.

**The time split does not stop template leakage.** It stops thread leakage. SpotifyCares reuses the
same phrases for months, so the retriever can still find a near-identical reply to a message it has
never seen. Golden 145's top score is 0.738. That inflates the nn baseline and the agent's
groundedness alike.

**The judge is an LLM with a measured bias and moderate agreement.** kappa 0.561 [0.350, 0.711],
exact agreement 0.38. The bias runs against the agent, so it does not flatter the headline, but a
0.4-point gap in the reply table sits inside the noise.

**Every agent number was measured at `reasoning_effort="low"`.** The pin exists because a
default-effort run costs roughly 212K tokens against a ~200K daily cap, and Groq bills reasoning
tokens against `max_tokens`; about 25% of calls truncated before the pin went in. Groundedness at
3.24 is the agent's weakest judged dimension, and some of that may be reasoning the model was never
given room to do. The alternative has never been measured.

**"Automation rate" says nothing about the customer.** 32.5% means 32.5% of drafts went out without
a human, not that anyone was helped. Golden 7 auto-sent an invented policy claim, and it counts as
automation.

**The cache freezes one model version.** `make reproduce` replays the 520 committed responses this
evaluation used, 602 in the file overall, in 5.5 seconds with zero cache misses. It proves the
pipeline is deterministic. It proves nothing about `gpt-oss-120b` next month.

## 8. With one more week

1. **Re-tune or remove the retrieval gate** (mode 4). The diagnostic in section 6 suggests dropping
   it lowers weighted error to 0.450 and nearly doubles automation. Do it properly: extend the dev
   slice to 150 rows, extend the grid past 0.3, then measure on golden once.
2. **Add the DM-request post-check rule** (mode 3). It catches 3 of the 9 misses and costs 6
   correctly automated rows, taking weighted error from 0.525 to 0.469 and automation from 0.325 to
   0.269. That is the only change on this list that makes the agent beat always-escalate at the cost
   model as shipped, and it is a rule, not a model change.
3. **Retrieve from help-centre articles instead of tweets** (mode 1). Past tweets carry tone and no
   facts. An article index plus a "cite or escalate" instruction attacks the agent's weakest
   dimension.
4. **Gate on the top two intents and split `other`** (modes 2 and 5). Both are taxonomy changes
   rather than model changes, and both are measurable against the golden set that already exists.
   Neither touches the five misses whose true intent is auto-handleable, which need an escalation
   signal that does not come from the intent at all.
5. **Get a second labeller onto 60 rows** (section 7). Everything above rests on 160 labels from one
   rater. An inter-annotator kappa would say which of these numbers are worth acting on and which
   sit inside the labelling noise.
