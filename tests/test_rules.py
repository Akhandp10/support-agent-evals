from support_agent import rules


def hits(msg):
    return {h.rule for h in rules.pre_check(msg)}


def test_human_request_detected():
    assert "human_requested" in hits("can I talk to a real person please")
    assert "human_requested" in hits("I want to speak to an agent")


def test_legal_and_safety_detected():
    assert "safety_legal" in hits("I will sue you, my lawyer is ready")
    assert "safety_legal" in hits("this is a scam and fraud")


def test_pii_detected():
    assert "pii" in hits("my card 4111 1111 1111 1111 was charged")
    assert "pii" in hits("email me at john.doe@example.com")


def test_abusive_detected_and_clean_message_has_no_hits():
    assert "abusive" in hits("you are all f***ing useless")
    assert hits("my playlist disappeared after the update") == set()


def test_post_check_thresholds():
    from support_agent import intents
    ok = next(i.name for i in intents.INTENTS if i.auto_handle_allowed)
    kw = dict(conf_threshold=0.6, retr_threshold=0.15, max_chars=280)
    assert {h.rule for h in rules.post_check(ok, 0.3, 0.5, "ok", **kw)} == {"low_confidence"}
    assert {h.rule for h in rules.post_check(ok, 0.9, 0.05, "ok", **kw)} == {"weak_evidence"}
    assert {h.rule for h in rules.post_check("other", 0.9, 0.5, "ok", **kw)} == {"intent_not_auto_handleable"}
    assert {h.rule for h in rules.post_check(ok, 0.9, 0.5, "You will get a full refund of $30 guaranteed", **kw)} == {"forbidden_promise"}
    assert {h.rule for h in rules.post_check(ok, 0.9, 0.5, "x" * 300, **kw)} == {"too_long"}
