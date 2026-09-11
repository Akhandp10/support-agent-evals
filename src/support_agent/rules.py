"""Deterministic escalation rules. They exist because an LLM's judgement about *its own*
confidence is not evidence; these rules are the part of the decision a human can audit.

pre_check runs on the raw message before any model call (hard triggers).
post_check runs on the model output (soft triggers: low confidence, weak evidence, unsafe draft).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from support_agent import intents

ESCALATION_CATEGORIES = ["none", "needs_account_access", "billing_dispute", "safety_legal",
                         "abusive", "ambiguous", "out_of_scope", "human_requested", "pii"]


@dataclass(frozen=True)
class RuleHit:
    rule: str
    reason: str


_PRE = [
    ("human_requested", "Customer explicitly asked for a human",
     re.compile(r"\b(real|actual|human|live)\s+(person|agent|human|rep|representative)\b|\bspeak (to|with) (someone|an? (agent|human|person))\b|\btalk to (someone|an? (agent|human|person))\b", re.I)),
    ("safety_legal", "Legal, fraud, or safety language",
     re.compile(r"\b(sue|suing|lawsuit|lawyer|attorney|legal action|fraud|scam|scammed|police|harass\w*|discriminat\w*|unsafe|injur\w*|threat\w*)\b", re.I)),
    ("pii", "Message contains a card number, email address, or phone number",
     re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b|\b\d{15,16}\b|[\w.+-]+@[\w-]+\.[\w.]+|(?:\+?\d{1,3}[ -]?)?\(?\d{3}\)?[ -]\d{3}[ -]\d{4}\b")),
    ("abusive", "Abusive language",
     re.compile(r"\b(f\*+ing|f\*+k|fuck\w*|shit\w*|bullshit|asshole|wtf)\b|\b(you|you're|youre|ur|you guys|yall|y'all|your (team|staff|company))\s+(are\s+)?(all\s+)?(useless|idiots?|garbage|trash|pathetic|incompetent)\b", re.I)),
]

_PROMISE = re.compile(r"\b(full refund|refund(ed)? (of )?\$?\d|guarantee[ds]?|will (be )?(credit|reimburse)\w*|compensat\w+)\b|\b(refund|credit|reimburse\w*|money)\b[^.!?]{0,40}\b(within \d+ (hours|days)|by (mon|tues|wednes|thurs|fri|satur|sun)day)\b", re.I)


# The pre_check rule names, in order. Anything that has to reconstruct a decision from a
# recorded `rule_hits` list (eval.tune) needs this instead of its own literal copy.
PRE_RULE_NAMES = tuple(name for name, _, _ in _PRE)


def pre_check(message: str) -> list[RuleHit]:
    return [RuleHit(name, reason) for name, reason, rx in _PRE if rx.search(message)]


def post_check(intent_name: str, confidence: float, retrieval_score: float, draft: str, *,
               conf_threshold: float, retr_threshold: float, max_chars: int) -> list[RuleHit]:
    out: list[RuleHit] = []
    if confidence < conf_threshold:
        out.append(RuleHit("low_confidence", f"Classifier confidence {confidence:.2f} < {conf_threshold}"))
    if retrieval_score < retr_threshold:
        out.append(RuleHit("weak_evidence", f"Best historical match {retrieval_score:.2f} < {retr_threshold}"))
    if not intents.by_name(intent_name).auto_handle_allowed:
        out.append(RuleHit("intent_not_auto_handleable", f"Intent '{intent_name}' requires a human (account, money, or policy)"))
    if _PROMISE.search(draft):
        out.append(RuleHit("forbidden_promise", "Draft promises money, timing, or a guarantee the brand never makes"))
    if len(draft) > max_chars:
        out.append(RuleHit("too_long", f"Draft is {len(draft)} chars > {max_chars}"))
    return out
