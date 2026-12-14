from types import SimpleNamespace

import pytest

from app.config import Settings
from app.llm.providers import AnthropicProvider, FakeProvider, build_provider


def test_anthropic_provider_maps_sdk_response(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider = AnthropicProvider(model="modelo-x", timeout_s=1, max_tokens=50)
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"reply": "oi", "items": []}')],
            usage=SimpleNamespace(input_tokens=120, output_tokens=15),
            model="modelo-x",
        )

    monkeypatch.setattr(provider.client.messages, "create", fake_create)
    resp = provider.complete("sistema", "usuario")
    assert resp.text == '{"reply": "oi", "items": []}'
    assert (resp.input_tokens, resp.output_tokens) == (120, 15)
    assert captured["system"] == "sistema"
    assert captured["messages"] == [{"role": "user", "content": "usuario"}]
    assert captured["max_tokens"] == 50


def test_build_provider():
    assert isinstance(build_provider(Settings(llm_provider="fake")), FakeProvider)
    with pytest.raises(ValueError):
        build_provider(Settings(llm_provider="desconhecido"))


def test_settings_default_to_fake_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert Settings.from_env().llm_provider == "fake"
