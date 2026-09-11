# Documentation index

Every document in this repository, with one line on what it answers. Items marked *forthcoming*
are produced by a later step and need the live evaluation run first.

## Start here

| Document | What it answers |
|---|---|
| [`../README.md`](../README.md) | What this is, how to run it, where every deliverable lives. |
| [`report.md`](report.md) | *Forthcoming.* The write-up: problem framing, system, results against two baselines per task, top-five failure analysis, what is misleading about the headline number, and what one more week would buy. |
| [`architecture.md`](architecture.md) | The runtime path and the offline pipeline as diagrams, plus one paragraph per component: responsibility, inputs, outputs, and why it exists. |
| [`code_walkthrough.md`](code_walkthrough.md) | A table of every file, a reading order for a newcomer, and recipes for adding an intent, adding a rule, swapping the model, changing thresholds, adding a metric, re-running part of the evaluation, re-labelling a golden row, and running offline versus live. |

## Decisions and design

| Document | What it answers |
|---|---|
| [`decision_log.md`](decision_log.md) | The non-obvious decisions in the order they were made, each with what was chosen, why, and what it cost. Includes the brand survey table and the decisions that were revised. |
| [`intent_taxonomy.md`](intent_taxonomy.md) | The nine intents plus `other`: definitions, the boundary rules for the three close pairs, why each `auto_handle_allowed` flag is what it is, how the taxonomy was derived from the corpus, and its known weaknesses. |
| [`superpowers/specs/2026-09-11-support-agent-design.md`](superpowers/specs/2026-09-11-support-agent-design.md) | The design written before the code: goal, constraints, data pipeline, agent, evaluation harness, repository layout, and what was ruled out of scope. |
| [`superpowers/plans/2026-09-11-support-agent-implementation.md`](superpowers/plans/2026-09-11-support-agent-implementation.md) | The task-by-task implementation plan the repository was built against. |

## Evaluation

| Document | What it answers |
|---|---|
| [`golden_set_notes.md`](golden_set_notes.md) | How the 160 golden and 40 dev rows were sampled and hand-labelled, the label distribution, the ten hardest calls with the ruling on each, and the limitations, including single-labeller provenance. |
| [`../data/golden/labeling_guide.md`](../data/golden/labeling_guide.md) | The rules the labels were written against, fixed before labelling started: per-intent borderline rulings, the escalation rules, the tie-breaks, and how to treat the brand's own reply. |
| [`judge_rubric.md`](judge_rubric.md) | The LLM judge's rubric verbatim, how blinding is enforced and tested, why `overall` is the score compared against humans, and the judge biases a reader should discount for. |
| [`judge_agreement.md`](judge_agreement.md) | *Forthcoming.* Judge versus human agreement on sixty replies: kappa, Spearman, exact and within-one agreement, per-system breakdown, judge self-consistency, concrete disagreements, and a verdict on what the judge can and cannot be trusted to do. |

## Reference

| Document | What it answers |
|---|---|
| [`interview_prep.md`](interview_prep.md) | Thirty questions this submission invites, each with a short answer and the file or function that backs it, plus three live-modification exercises to practise. |
| [`citations.md`](citations.md) | The dataset, the models, the libraries and the papers this project relies on, and a plain statement about AI assistance. |
