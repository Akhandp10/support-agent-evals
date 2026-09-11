"""Judge self-consistency check (Step 6.4): re-scores the agent reply for the first 40 golden
rows at temperature 0.0 (as used everywhere else) and 0.7, and reports how much the judge's
'overall' score moves when nothing about the input changed except sampling temperature. High
agreement here is what lets us trust a single temperature-0.0 judge pass elsewhere."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from support_agent import config
from support_agent.eval.agreement import agreement_report
from support_agent.eval.judge import ReplyJudge
from support_agent.llm import DailyLimitError, LLMClient


def main() -> None:
    golden = pd.read_csv(config.GOLDEN_DIR / "golden_set.csv")
    preds = pd.read_csv(config.RESULTS_DIR / "predictions.csv")
    merged = preds.merge(golden[["golden_id", "reference_reply"]], on="golden_id").head(40)

    llm = LLMClient()
    judge = ReplyJudge(llm)
    rows = []
    for _, r in merged.iterrows():
        ev = [e for e in str(r.agent_evidence).split(" || ") if e]
        try:
            s0 = judge.score(r.customer_text, r.reference_reply, ev, str(r.agent_reply), temperature=0.0)
            s07 = judge.score(r.customer_text, r.reference_reply, ev, str(r.agent_reply), temperature=0.7)
        except DailyLimitError as e:
            print(f"\nDaily cap hit after {len(rows)} rows: {e}\nRe-run later; cached rows are kept.", file=sys.stderr)
            break
        rows.append({"golden_id": r.golden_id, "overall_t0": s0.overall, "overall_t07": s07.overall})
        print(f"\r  judge_consistency {len(rows)}/{len(merged)}", end="", file=sys.stderr)
    print(file=sys.stderr)

    out = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.RESULTS_DIR / "judge_consistency.csv", index=False)

    report = agreement_report(list(out.overall_t0), list(out.overall_t07))
    (config.RESULTS_DIR / "judge_consistency.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
