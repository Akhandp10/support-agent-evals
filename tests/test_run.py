import json

import pandas as pd

from support_agent import intents
from support_agent.eval.run import run_eval
from support_agent.llm import LLMClient


def test_run_eval_end_to_end(tmp_path, monkeypatch):
    auto_ok = next(i.name for i in intents.INTENTS if i.auto_handle_allowed)
    golden = pd.DataFrame({"golden_id": [0, 1], "pair_id": [100, 101], "customer_tweet_id": [1, 2],
                           "customer_text": ["my playlist disappeared", "I will sue you"],
                           "reference_reply": ["Try logging out.", "Please DM us."],
                           "intent": [auto_ok, intents.OTHER], "should_escalate": [False, True],
                           "escalation_reason": ["none", "safety_legal"], "notes": ["", ""]})
    gp = tmp_path / "golden.csv"; golden.to_csv(gp, index=False)
    corpus = pd.DataFrame({"pair_id": [0], "customer_text": ["playlist disappeared"], "brand_reply": ["Try logging out."]})
    cp = tmp_path / "corpus.csv"; corpus.to_csv(cp, index=False)

    def transport(model, messages, temperature, json_mode, max_tokens):
        if "quality reviewer" in messages[0]["content"]:
            return json.dumps({"groundedness": 4, "correctness": 4, "tone": 4, "actionability": 4, "overall": 4, "rationale": "ok"})
        return json.dumps({"intent": auto_ok, "confidence": 0.9, "draft_reply": "Try logging out.", "escalate": False, "reason": "std"})

    llm = LLMClient(tmp_path / "c.jsonl", offline=False, transport=transport, rpm=100000)
    m = run_eval(gp, tmp_path / "out", corpus_path=cp, llm=llm)
    assert (tmp_path / "out" / "metrics.json").exists() and (tmp_path / "out" / "summary.md").exists()
    assert m["intent"]["agent"]["accuracy"] == 0.5 and m["escalation"]["agent"]["recall"] == 1.0
    preds = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert set(preds.columns) >= {"golden_id", "agent_intent", "agent_escalate", "agent_reply", "nn_reply", "canned_reply"}
