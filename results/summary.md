# Evaluation summary
n = 160 golden examples

## Intent
| system | accuracy | macro-F1 |
|---|---|---|
| majority | 0.125 | 0.022 |
| logreg | 0.463 | 0.463 |
| agent | 0.744 | 0.685 |

## Escalation (positive = escalate)
| system | precision | recall | missed-esc rate | unnecessary-esc rate | automation rate | weighted error |
|---|---|---|---|---|---|---|
| always | 0.487 | 1.000 | 0.000 | 0.512 | 0.000 | 0.512 |
| rules_only | 1.000 | 0.026 | 0.475 | 0.000 | 0.988 | 2.375 |
| agent | 0.639 | 0.885 | 0.056 | 0.244 | 0.325 | 0.525 |

## Reply quality (LLM judge, 1-5)
| system | n | grounded | correct | tone | actionable | overall | share overall>=4 | parse fail |
|---|---|---|---|---|---|---|---|---|
| agent | 160 | 3.24 | 3.27 | 4.51 | 3.33 | 3.07 | 0.46 | 0 |
| canned | 40 | 2.85 | 2.10 | 3.83 | 2.27 | 2.12 | 0.15 | 0 |
| nn | 160 | 4.95 | 2.64 | 4.38 | 2.96 | 2.66 | 0.38 | 0 |
