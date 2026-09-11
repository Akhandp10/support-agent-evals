import json

import pytest

from support_agent.llm import CacheMissError, LLMClient, cache_key


def fake_transport(calls):
    def t(model, messages, temperature, json_mode, max_tokens):
        calls.append(model)
        return json.dumps({"echo": messages[-1]["content"]})
    return t


def test_cache_miss_then_hit(tmp_path):
    calls = []
    c = LLMClient(tmp_path / "c.jsonl", offline=False, transport=fake_transport(calls), rpm=10000)
    msgs = [{"role": "user", "content": "hi"}]
    a = c.chat("m", msgs)
    b = c.chat("m", msgs)
    assert a == b and calls == ["m"] and c.stats == {"hits": 1, "misses": 1}
    # a new client reads the persisted cache
    c2 = LLMClient(tmp_path / "c.jsonl", offline=True, transport=None)
    assert c2.chat("m", msgs) == a


def test_offline_miss_raises(tmp_path):
    c = LLMClient(tmp_path / "c.jsonl", offline=True, transport=None)
    with pytest.raises(CacheMissError):
        c.chat("m", [{"role": "user", "content": "new"}])


def test_key_depends_on_params():
    m = [{"role": "user", "content": "x"}]
    assert cache_key("a", m, 0.0, True, 10) != cache_key("a", m, 0.7, True, 10)
    assert cache_key("a", m, 0.0, True, 10) != cache_key("b", m, 0.0, True, 10)
