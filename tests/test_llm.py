import pytest

pytest.importorskip("langchain_openai")

from halo.core import llm  # noqa: E402


def test_local_base_url_is_used(monkeypatch):
    monkeypatch.setattr(llm.settings, "LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setattr(llm.settings, "OPENAI_API_KEY", "")
    llm._chat_model.cache_clear()
    llm.get_embeddings.cache_clear()
    try:
        chat = llm.get_llm(0.0)
        assert "11434" in str(chat.openai_api_base)
        emb = llm.get_embeddings()
        assert "11434" in str(emb.openai_api_base)
        assert emb.check_embedding_ctx_length is False
    finally:
        llm._chat_model.cache_clear()
        llm.get_embeddings.cache_clear()


def test_routing_and_fallback(monkeypatch):
    monkeypatch.setattr(llm.settings, "LLM_MODEL", "gpt-4o")
    monkeypatch.setattr(llm.settings, "FAST_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(llm.settings, "FALLBACK_LLM_MODEL", "")
    llm._chat_model.cache_clear()
    assert llm.model_for("fast") == "gpt-4o-mini" and llm.model_for("main") == "gpt-4o"
    assert llm.get_llm(0.0, task="fast").model_name == "gpt-4o-mini"
    assert type(llm.get_llm(0.0)).__name__ == "ChatOpenAI"

    monkeypatch.setattr(llm.settings, "FALLBACK_LLM_MODEL", "gpt-4.1-mini")
    chained = llm.get_llm(0.0)
    assert [f.model_name for f in chained.fallbacks] == ["gpt-4.1-mini"]
    from halo.agents.schemas import GradeAnswer

    structured = llm.structured_llm(GradeAnswer)
    assert len(structured.fallbacks) == 1
    llm._chat_model.cache_clear()


def test_every_model_tracks_usage(monkeypatch):
    from halo.core.usage import UsageCallback

    monkeypatch.setattr(llm.settings, "FALLBACK_LLM_MODEL", "gpt-4.1-mini")
    llm._chat_model.cache_clear()
    chained = llm.get_llm(0.0)
    roles = [cb.role for m in [chained.runnable, *chained.fallbacks] for cb in m.callbacks if isinstance(cb, UsageCallback)]
    assert roles == ["primary", "fallback"]
    llm._chat_model.cache_clear()


@pytest.mark.parametrize("name, reasoning", [
    ("gpt-6-luna", True), ("gpt-6.2-sol", True), ("gpt-5-mini", True), ("o3", True), ("o4-mini", True),
    ("openai/gpt-6-luna", True), ("gpt-4o-mini", False), ("gpt-4.1", False), ("llama3.1", False),
    ("gpt-oss:20b", False), ("omni-local", False),
])
def test_reasoning_model_detection(name, reasoning):
    assert llm.is_reasoning_model(name) is reasoning


def test_reasoning_models_get_effort_not_temperature(monkeypatch):
    monkeypatch.setattr(llm.settings, "REASONING_EFFORT", "none")
    llm._chat_model.cache_clear()
    m = llm._chat_model("gpt-6-luna", 0.0, "", "primary")
    assert m.reasoning_effort == "none" and m.temperature is None
    plain = llm._chat_model("gpt-4o-mini", 0.0, "", "primary")
    assert plain.temperature == 0.0 and plain.reasoning_effort is None
    llm._chat_model.cache_clear()


def test_default_model_is_supported():
    from halo.core import usage
    from halo.core.config import Settings

    default = Settings.model_fields["LLM_MODEL"].default
    assert default == "gpt-6-luna" and usage.price_for(default) == (0.10, 0.50)
