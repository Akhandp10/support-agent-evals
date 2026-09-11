"""The golden set is the evaluation ground truth, so its shape and label contract are tested
like code: a typo in an intent name or a should_escalate/escalation_reason pair that
contradicts itself would silently corrupt every metric downstream."""
import pandas as pd

from support_agent import config, intents, rules

COLUMNS = ["golden_id", "pair_id", "customer_tweet_id", "customer_text", "reference_reply",
           "intent", "should_escalate", "escalation_reason", "notes"]


def _load(name):
    return pd.read_csv(config.GOLDEN_DIR / name)


def test_golden_shape_and_labels():
    g = _load("golden_set.csv")
    assert 150 <= len(g) <= 250 and g.golden_id.is_unique and g.pair_id.is_unique
    assert g.intent.isin(intents.INTENT_NAMES).all()
    assert g.escalation_reason.isin(rules.ESCALATION_CATEGORIES).all()
    assert ((g.escalation_reason == "none") == (~g.should_escalate)).all()
    assert g.intent.nunique() >= len(intents.INTENTS) - 1


def test_dev_disjoint_from_golden():
    g, d = _load("golden_set.csv"), _load("dev_set.csv")
    assert len(d) >= 30 and not set(g.pair_id) & set(d.pair_id)


def test_both_sets_have_the_documented_columns_and_no_empty_cells():
    """Every column the eval reads, and a note on every row: the labelling guide requires a
    note on non-obvious calls and the labeller wrote one everywhere, so an empty note means a
    row was merged without a label rather than that the call was easy."""
    for name in ("golden_set.csv", "dev_set.csv"):
        df = _load(name)
        assert list(df.columns) == COLUMNS, name
        assert df.notna().all().all(), name
        assert df.escalation_reason.isin(rules.ESCALATION_CATEGORIES).all(), name
        assert ((df.escalation_reason == "none") == (~df.should_escalate)).all(), name
