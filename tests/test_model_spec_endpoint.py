"""ModelSpec fields for a second OpenAI-compatible endpoint (key from an env var, extra
request-body fields, per-model overrides), and their use by the graph miner's client."""

import asyncio

import pytest

from fact_reasoner.experiments.config import ModelSpec
from fact_reasoner.locoeval import graph_miner as GM

CB = {
    "name": "glm-test",
    "model_id": "rits/zai-org/glm-5-3",
    "backend": "openai",
    "base_url": "https://cb.example/v1",
    "api_key_env": "CB_TEST_TOKEN",
    "params": {"reasoning_effort": "low"},
    "max_tokens": 32000,
    "temperature": 0.7,
    "logprobs": True,
}


def test_from_dict_reads_new_fields_and_keeps_old_specs_unchanged():
    s = ModelSpec.from_dict(CB)
    assert s.params == {"reasoning_effort": "low"}
    assert (s.max_tokens, s.temperature, s.logprobs) == (32000, 0.7, True)
    assert s.has_logprobs  # override beats the backend kind ("openai" -> False)
    old = ModelSpec.from_dict({"name": "g", "model_id": "azure/gpt-6-sol", "backend": "openai",
                               "base_url": "https://gw/v1"})
    assert not old.has_logprobs
    assert old.to_dict() == {"name": "g", "model_id": "azure/gpt-6-sol", "backend": "openai",
                             "base_url": "https://gw/v1"}


def test_key_is_read_from_env_and_never_serialized(monkeypatch):
    monkeypatch.setenv("CB_TEST_TOKEN", "secret-cb")
    s = ModelSpec.from_dict(CB)
    assert s.resolved_api_key() == "secret-cb"
    d = s.to_dict()
    assert "secret-cb" not in repr(d) and "api_key" not in d and "api_key_env" not in d


def test_missing_env_key_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.delenv("CB_TEST_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "gateway-token")
    s = ModelSpec.from_dict(CB)
    with pytest.raises(ValueError):
        s.resolved_api_key()
    with pytest.raises(GM.GraphMinerError):
        GM.ChatClient(s)


def test_chat_client_sends_params_cap_temperature_and_no_cache(monkeypatch):
    monkeypatch.setenv("CB_TEST_TOKEN", "secret-cb")
    monkeypatch.setenv("LOCOBENCH_NO_CACHE", "1")
    client = GM.ChatClient(ModelSpec.from_dict(CB))
    assert client.client.api_key == "secret-cb"
    sent = {}

    class _Msg:
        content = "[]"

    class _Choice:
        message, finish_reason = _Msg(), "stop"

    class _Resp:
        choices, usage = [_Choice()], None

    async def fake_create(**kw):
        sent.update(kw)
        return _Resp()

    monkeypatch.setattr(client.client.chat.completions, "create", fake_create)
    asyncio.run(client.complete("p"))
    assert sent["max_tokens"] == 32000 and sent["temperature"] == 0.7
    assert sent["extra_body"] == {"reasoning_effort": "low", "cache": {"no-cache": True}}


def test_rits_spec_without_overrides_behaves_as_before(monkeypatch):
    monkeypatch.setenv("RITS_API_KEY", "r")
    monkeypatch.delenv("LOCOBENCH_NO_CACHE", raising=False)
    s = ModelSpec.from_dict({"name": "llama", "model_id": "meta-llama/x", "backend": "rits",
                             "base_url": "https://rits.example/llama"})
    c = GM.ChatClient(s)
    assert (c.temperature, c.max_tokens, c.extra_body) == (0.7, GM.MAX_TOKENS, None)
