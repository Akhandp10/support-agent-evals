import pandas as pd

from support_agent.data.sample_golden import stratified_sample


def test_stratified_sample_respects_min_per_stratum_and_size():
    rows = [{"pair_id": i, "customer_tweet_id": i, "customer_text": f"m{i}", "brand_reply": "r", "turn_index": 0,
             "created_at": "2017-11-01", "weak_label": ("rare" if i < 10 else "common")} for i in range(200)]
    df = pd.DataFrame(rows)
    s = stratified_sample(df, n=50, min_per_stratum=8, seed=1, exclude_ids=set())
    assert len(s) == 50 and (s.weak_label == "rare").sum() >= 8
    assert s.pair_id.is_unique


def test_exclude_ids_respected():
    df = pd.DataFrame([{"pair_id": i, "customer_tweet_id": i, "customer_text": f"m{i}", "brand_reply": "r", "turn_index": 0,
                        "created_at": "2017-11-01", "weak_label": "x"} for i in range(30)])
    s = stratified_sample(df, n=10, min_per_stratum=0, seed=1, exclude_ids=set(range(20)))
    assert set(s.pair_id) <= set(range(20, 30))
