from avail_omics.chat import CLINICAL_REFUSAL, answer
from avail_omics.fusion_advisor.agent.guardrails import (
    is_clinical_advice_request,
    require_tool_result,
)


def test_clinical_advice_request_is_detected():
    assert is_clinical_advice_request("Should I prescribe levodopa?")
    assert is_clinical_advice_request("What dose should we use?")
    assert not is_clinical_advice_request("What does the advisor recommend?")


def test_chat_refuses_clinical_advice_without_an_llm():
    assert answer("/tmp", "Should I treat this patient?") == CLINICAL_REFUSAL


def test_explanation_requires_a_tool_result():
    try:
        require_tool_result(None)
    except ValueError:
        return
    raise AssertionError("require_tool_result should reject missing results")


def test_gemma_is_a_local_provider(monkeypatch):
    from avail_omics.llm import LLMClient, PROVIDERS

    assert PROVIDERS["gemma"]["local"] is True
    monkeypatch.setenv("AVAIL_LLM_PROVIDER", "gemma")
    client = LLMClient()
    assert client.provider == "gemma"
    assert client.api_key == "local"
    assert client.base_url.startswith("http://127.0.0.1:11434")
