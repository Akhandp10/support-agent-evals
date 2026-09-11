from support_agent import intents


def test_taxonomy_shape():
    assert 8 <= len(intents.INTENTS) <= 10
    assert intents.INTENTS[-1].name == intents.OTHER
    assert len(set(intents.INTENT_NAMES)) == len(intents.INTENT_NAMES)
    for i in intents.INTENTS[:-1]:
        assert len(i.examples) >= 2 and i.definition.endswith(".")


def test_other_is_never_auto_handled():
    assert intents.by_name(intents.OTHER).auto_handle_allowed is False
    assert intents.by_name("nonexistent").name == intents.OTHER


def test_weak_label_uses_keywords():
    assert intents.weak_label("songs keep skipping and it will not play") == "playback_issue"
    assert intents.weak_label("my account was hacked and I cannot log in") == "account_access"
    assert intents.weak_label("you charged me twice, I want a refund") == "billing_and_refund"
    assert intents.weak_label("all my saved songs are gone") == "library_playlist_issue"
    assert intents.weak_label("") == intents.OTHER
    assert intents.weak_label("good morning") == intents.OTHER


def test_intents_needing_account_access_are_not_auto_handled():
    """The escalation gate reads this flag; anything touching an account or money must escalate."""
    escalate = {"account_access", "billing_and_refund", "subscription_plan"}
    for i in intents.INTENTS:
        assert i.auto_handle_allowed is (i.name not in escalate and i.name != intents.OTHER)


def test_definitions_block_is_compact_and_complete():
    block = intents.definitions_block()
    for name in intents.INTENT_NAMES:
        assert f"- {name}:" in block
    # Lands in every classifier prompt: keep it near ~250 tokens (~4 chars/token).
    assert len(block) < 1100
