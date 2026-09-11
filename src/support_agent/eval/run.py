"""End-to-end evaluation on the golden set: agent + baselines for all three tasks, blinded LLM
judge on replies, and markdown/JSON outputs the report embeds. Resumable: every LLM call is cached,
so re-running after a daily cap continues where it stopped."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from support_agent import config, intents
from support_agent.agent import SupportAgent
from support_agent.baselines.escalation import AlwaysEscalate, RulesOnlyEscalation
from support_agent.baselines.intent import MajorityIntent, TfidfLogRegIntent
from support_agent.baselines.reply import CannedReply, NearestNeighbourReply
from support_agent.eval.judge import ReplyJudge
from support_agent.eval.metrics import confusion_markdown, escalation_metrics, intent_metrics
from support_agent.llm import DailyLimitError, LLMClient
from support_agent.retrieve import Retriever


def _predict(golden: pd.DataFrame, corpus: pd.DataFrame, llm: LLMClient, agent_kwargs: dict) -> pd.DataFrame:
    retriever = Retriever(corpus)
    agent = SupportAgent(llm, retriever, **agent_kwargs)
    first = corpus[corpus.turn_index == 0] if "turn_index" in corpus else corpus
    maj = MajorityIntent().fit(list(first.customer_text.map(intents.weak_label)))
    try:
        lr = TfidfLogRegIntent().fit_weak(list(first.customer_text))
    except ValueError as e:
        # Degenerate corpus (too few rows or a single weak-label class, e.g. in unit tests):
        # TfidfVectorizer(min_df=2) or LogisticRegression can't fit. Never happens on the real
        # ~8000-row corpus; fall back to the majority baseline, which has the same .predict() shape.
        print(f"logreg baseline fell back to majority: fit_weak failed on a {len(first)}-row corpus ({e})", file=sys.stderr)
        lr = maj
    nn, canned = NearestNeighbourReply(retriever), CannedReply()
    always, rules_only = AlwaysEscalate(), RulesOnlyEscalation()
    rows = []
    for i, r in golden.iterrows():
        try:
            d = agent.handle(r.customer_text)
        except DailyLimitError as e:
            print(f"\nDaily cap hit after {i} rows: {e}\nRe-run later; cached rows are kept.", file=sys.stderr)
            break
        rows.append({"golden_id": r.golden_id, "customer_text": r.customer_text,
                     "agent_intent": d.intent, "agent_confidence": d.confidence, "agent_reply": d.draft_reply,
                     "agent_escalate": d.escalate, "agent_reason": d.reason, "agent_rule_hits": "|".join(d.rule_hits),
                     "agent_llm_escalate": d.llm_escalate, "agent_top_score": d.evidence[0].score if d.evidence else 0.0,
                     "agent_evidence": " || ".join(e.brand_reply for e in d.evidence),
                     "majority_intent": maj.predict([r.customer_text])[0], "logreg_intent": lr.predict([r.customer_text])[0],
                     "nn_reply": nn.reply(r.customer_text), "canned_reply": canned.reply(r.customer_text),
                     "always_escalate": always.decide(r.customer_text)[0], "rules_escalate": rules_only.decide(r.customer_text)[0]})
        print(f"\r  agent {len(rows)}/{len(golden)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return pd.DataFrame(rows)


def _judge(golden: pd.DataFrame, preds: pd.DataFrame, llm: LLMClient, systems: tuple[str, ...], canned_limit: int) -> pd.DataFrame:
    judge = ReplyJudge(llm)
    merged = preds.merge(golden[["golden_id", "reference_reply"]], on="golden_id")
    rows = []
    for sys_name in systems:
        col = {"agent": "agent_reply", "nn": "nn_reply", "canned": "canned_reply"}[sys_name]
        subset = merged.head(canned_limit) if sys_name == "canned" else merged
        for _, r in subset.iterrows():
            ev = [e for e in str(r.agent_evidence).split(" || ") if e]
            try:
                s = judge.score(r.customer_text, r.reference_reply, ev, str(r[col]))
            except DailyLimitError as e:
                print(f"\nJudge daily cap hit: {e}. Re-run later.", file=sys.stderr)
                return pd.DataFrame(rows)
            rows.append({"golden_id": r.golden_id, "system": sys_name, "candidate": r[col], **s.to_dict()})
            print(f"\r  judge {sys_name} {len(rows)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return pd.DataFrame(rows)


def _metrics(golden: pd.DataFrame, preds: pd.DataFrame, judged: pd.DataFrame) -> dict:
    g = golden.merge(preds, on="golden_id")
    y_int, y_esc = list(g.intent), [bool(v) for v in g.should_escalate]
    labels = intents.INTENT_NAMES
    out = {"n": len(g), "intent": {}, "escalation": {}, "reply": {}}
    for name, col in [("majority", "majority_intent"), ("logreg", "logreg_intent"), ("agent", "agent_intent")]:
        out["intent"][name] = intent_metrics(y_int, list(g[col]), labels)
    for name, col in [("always", "always_escalate"), ("rules_only", "rules_escalate"), ("agent", "agent_escalate")]:
        out["escalation"][name] = escalation_metrics(y_esc, [bool(v) for v in g[col]])
    if len(judged):
        for name, grp in judged.groupby("system"):
            out["reply"][name] = {k: float(grp[k].mean()) for k in ["groundedness", "correctness", "tone", "actionability", "overall"]}
            out["reply"][name]["n"] = int(len(grp))
            out["reply"][name]["share_overall_ge4"] = float((grp.overall >= 4).mean())
            out["reply"][name]["parse_failures"] = int((~grp.parse_ok.astype(bool)).sum())
    return out


def _summary_md(m: dict) -> str:
    L = ["# Evaluation summary", f"n = {m['n']} golden examples", "", "## Intent", "| system | accuracy | macro-F1 |", "|---|---|---|"]
    L += [f"| {k} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in m["intent"].items()]
    L += ["", "## Escalation (positive = escalate)", "| system | precision | recall | missed-esc rate | unnecessary-esc rate | automation rate | weighted error |", "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['missed_escalation_rate']:.3f} | {v['unnecessary_escalation_rate']:.3f} | {v['automation_rate']:.3f} | {v['weighted_error']:.3f} |" for k, v in m["escalation"].items()]
    if m["reply"]:
        L += ["", "## Reply quality (LLM judge, 1-5)", "| system | n | grounded | correct | tone | actionable | overall | share overall>=4 | parse fail |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['groundedness']:.2f} | {v['correctness']:.2f} | {v['tone']:.2f} | {v['actionability']:.2f} | {v['overall']:.2f} | {v['share_overall_ge4']:.2f} | {v['parse_failures']} |" for k, v in m["reply"].items()]
    return "\n".join(L) + "\n"


def run_eval(golden_path: Path, out_dir: Path, *, corpus_path: Path | None = None, llm: LLMClient | None = None,
             limit: int | None = None, skip_judge: bool = False, judge_systems=("agent", "nn", "canned"),
             canned_judge_limit: int = 40, agent_kwargs: dict | None = None) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    golden = pd.read_csv(golden_path)
    if limit:
        golden = golden.head(limit)
    corpus = pd.read_csv(corpus_path or config.brand_dir() / "corpus.csv")
    llm = llm or LLMClient()
    preds = _predict(golden, corpus, llm, agent_kwargs or {})
    if not len(preds):
        print("Daily cap hit before any row was predicted; nothing written. Re-run later.", file=sys.stderr)
        return {}
    preds.to_csv(out_dir / "predictions.csv", index=False)
    judged = pd.DataFrame() if skip_judge else _judge(golden, preds, llm, judge_systems, canned_judge_limit)
    if len(judged):
        judged.to_csv(out_dir / "judge_scores.csv", index=False)
    golden = golden[golden.golden_id.isin(preds.golden_id)]
    m = _metrics(golden, preds, judged)
    m["llm_cache"] = dict(llm.stats)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    (out_dir / "summary.md").write_text(_summary_md(m))
    (out_dir / "intent_confusion.md").write_text("# Agent intent confusion\n\n" + confusion_markdown(m["intent"]["agent"]) + "\n")
    print(_summary_md(m))
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--golden", default=str(config.GOLDEN_DIR / "golden_set.csv"))
    p.add_argument("--out", default=str(config.RESULTS_DIR))
    p.add_argument("--limit", type=int)
    p.add_argument("--skip-judge", action="store_true")
    a = p.parse_args()
    run_eval(Path(a.golden), Path(a.out), limit=a.limit, skip_judge=a.skip_judge)
