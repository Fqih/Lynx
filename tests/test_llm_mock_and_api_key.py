"""LLM_MODE=mock needs no key/network; X-API-Key authenticates machine clients."""

from services import llm_service
from services import sar_service


def test_mock_response_has_all_sar_sections():
    text = llm_service._mock_response("sar_generate").choices[0].message.content
    for name in sar_service.SAR_SECTIONS:
        assert f"## {name}" in text


def test_call_chat_mock_makes_no_network_call(monkeypatch):
    monkeypatch.setattr(llm_service, "LLM_MODE", "mock")
    monkeypatch.setattr(
        llm_service, "_get_client", lambda: (_ for _ in ()).throw(AssertionError("network used"))
    )
    resp = llm_service._call_chat("m", [{"role": "user", "content": "hi"}], caller="x")
    assert resp.choices[0].message.tool_calls is None
    assert "mock" in resp.choices[0].message.content


def test_api_key_accepts_only_configured_keys(monkeypatch):
    from api.routes.transactions import _api_key_ok

    monkeypatch.setenv("LYNX_API_KEYS", "k1, k2")
    assert _api_key_ok("k2")
    assert not _api_key_ok("k3")
    assert not _api_key_ok(None)
    monkeypatch.delenv("LYNX_API_KEYS")
    assert not _api_key_ok("k1")
