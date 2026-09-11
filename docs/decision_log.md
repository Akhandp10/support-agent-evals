# Decision log

Non-obvious decisions, in the order they were made. Each entry: what, why, what it cost.

## 1. Brand: AmazonHelp
- **What:** Build the agent for AmazonHelp only.
- **Why:** 168,814 customer→brand pairs (far more than enough for retrieval + a held-out golden set), only 0.6% of replies are "DM us" boilerplate (so almost all historical replies contain actual in-thread resolutions to ground on, not hand-offs to a private channel), median reply 123 chars. AmazonHelp clears all three selection rules (pairs ≥ 10,000; lowest DM-boilerplate share of the top 15 brands; median reply chars ≥ 90) outright, and was the top choice by rule (2) rather than a runner-up.
- **Rejected:** AppleSupport (106,646 pairs, but 52.5% DM boilerplate — over half of replies just redirect to a private channel instead of resolving in-thread); SpotifyCares (43,092 pairs, 30.8% DM boilerplate); TMobileHelp (34,215 pairs, 81.8% DM boilerplate — worst of the top 15); comcastcares (32,921 pairs, 71.3% DM boilerplate). Note: the brief's working assumption was that the winner would be SpotifyCares or AppleSupport, on the expectation that Amazon pushes users to DM; the survey shows the opposite (AmazonHelp resolves inline, asking for order numbers publicly), so the survey numbers were followed over that expectation.
- **Survey table:**

| brand           |   reply_tweets |   customer_pairs |   median_reply_chars |   dm_boilerplate_share |
|:----------------|---------------:|-----------------:|---------------------:|-----------------------:|
| AmazonHelp      |         169840 |           168814 |                  123 |                  0.006 |
| AppleSupport    |         106860 |           106646 |                  129 |                  0.525 |
| Uber_Support    |          56270 |            56160 |                  104 |                  0.358 |
| SpotifyCares    |          43265 |            43092 |                  131 |                  0.308 |
| Delta           |          42253 |            42114 |                  102 |                  0.163 |
| Tesco           |          38573 |            38468 |                  134 |                  0.267 |
| AmericanAir     |          36764 |            36531 |                  107 |                  0.168 |
| TMobileHelp     |          34317 |            34215 |                  126 |                  0.818 |
| comcastcares    |          33031 |            32921 |                  127 |                  0.713 |
| British_Airways |          29361 |            29290 |                  124 |                  0.14  |
| SouthwestAir    |          28977 |            28828 |                  118 |                  0.169 |
| VirginTrains    |          27817 |            27416 |                   79 |                  0.026 |
| Ask_Spectrum    |          25860 |            25617 |                  147 |                  0.46  |
| XboxSupport     |          24557 |            23235 |                  115 |                  0.209 |
| sprintcare      |          22381 |            22209 |                  117 |                  0.471 |
