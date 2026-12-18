"""tests/test_sar_service.py — Tests for generate_sar() with mocked LLM."""

from unittest.mock import patch


from services import sar_service


_FULL_SAR_OUTPUT = """## SUBJECT
User 123 di merchant 'ABC Corp' (MCC 5411).

## ACTIVITY_OVERVIEW
Transaksi $5,000.00 pukul 02:14 online, status HOLD.

## SUSPICION_REASON
Saliency amount+jam mendominasi prediksi fraud.

## AMOUNT_INVOLVED
$5,000.00 (signifikan di atas median user $750.00).

## TIME_PATTERN
Pukul 02:14 — di luar pola user biasa (rata-rata 19-21).

## NETWORK_ANALYSIS
3 tetangga graf, 1 merchant ber-fraud-rate > 0.8.

## ACTION_TAKEN
Hold transaksi; OTP dikirim ke user.

## RECOMMENDATION
TOLAK transaksi ini. Transaksi memiliki indikasi penipuan yang kuat.
"""


def _fake_tx():
    return {
        "log_id": 7,
        "user_id": 123,
        "merchant_name": "ABC Corp",
        "mcc": 5411,
        "amount_log": 8.517,  # log1p of ~5000
        "hour": 2,
        "is_online": True,
        "prediction_label": "FRAUD",
        "confidence_score": 0.92,
        "user_fraud_rate": 0.05,
        "merchant_fraud_rate": 0.18,
        "saliency_json": {"amt": 0.6, "hour": 0.4},
        "attention_json": {"neighbor_a": 0.7},
    }


def _mock_response(content: str):
    """Build a minimal mock mimicking OpenAI chat completion response."""

    class _Msg:
        def __init__(self, c):
            self.content = c

    class _Choice:
        def __init__(self, c):
            self.message = _Msg(c)

    class _Resp:
        def __init__(self, c):
            self.choices = [_Choice(c)]

    return _Resp(content)


def test_generate_sar_returns_eight_section_dict():
    with patch.object(sar_service, "_call_chat", return_value=_mock_response(_FULL_SAR_OUTPUT)):
        out = sar_service.generate_sar(_fake_tx())

    assert set(out.keys()) == {
        "subject",
        "activity_overview",
        "suspicion_reason",
        "amount_involved",
        "time_pattern",
        "network_analysis",
        "action_taken",
        "recommendation",
    }
    assert out["subject"].startswith("User 123")
    assert "TOLAK" in out["recommendation"]


def test_generate_sar_passes_system_prompt_with_eight_headers():
    """The system prompt must declare all 8 sections by name."""
    with patch.object(
        sar_service, "_call_chat", return_value=_mock_response(_FULL_SAR_OUTPUT)
    ) as m:
        sar_service.generate_sar(_fake_tx())

    messages = m.call_args.args[1]
    sys_msg = next(m for m in messages if m["role"] == "system")
    for section in sar_service.SAR_SECTIONS:
        assert section in sys_msg["content"], f"missing {section} in system prompt"


def test_generate_sar_uses_sar_model():
    """SAR uses deepseek-chat (V3) — fast, deterministic, reliable for
    structured extraction. `deepseek-reasoner` (R1) over-thinks and tends
    to time out on long outputs."""
    expected = sar_service.SAR_MODEL
    with patch.object(
        sar_service, "_call_chat", return_value=_mock_response(_FULL_SAR_OUTPUT)
    ) as m:
        sar_service.generate_sar(_fake_tx())

    model_arg = m.call_args.args[0]
    assert model_arg == expected
    assert "chat" in model_arg.lower()  # safety: never reasoner for SAR


def test_generate_sar_returns_empty_dict_on_llm_error():
    """On LLM failure, return empty 8-key dict so caller can write failed row."""

    def _raise(*args, **kwargs):
        raise RuntimeError("LLM down")

    with patch.object(sar_service, "_call_chat", side_effect=_raise):
        out = sar_service.generate_sar(_fake_tx())

    assert out == {
        k: ""
        for k in (
            "subject",
            "activity_overview",
            "suspicion_reason",
            "amount_involved",
            "time_pattern",
            "network_analysis",
            "action_taken",
            "recommendation",
        )
    }


def test_generate_sar_user_prompt_includes_key_transaction_signals():
    """User prompt must surface log_id, user_id, merchant, amount, hour,
    prediction, confidence, and saliency so the LLM has everything it needs."""
    with patch.object(
        sar_service, "_call_chat", return_value=_mock_response(_FULL_SAR_OUTPUT)
    ) as m:
        sar_service.generate_sar(_fake_tx())

    messages = m.call_args.args[1]
    user_msg = next(m for m in messages if m["role"] == "user")["content"]
    for needle in (
        "User ID: 123",
        "ABC Corp",
        "MCC",
        "Hour",
        "Prediction",
        "Confidence",
        "Saliency",
        "Attention",
    ):
        assert needle in user_msg, f"user prompt missing {needle!r}"


def test_generate_sar_amount_text_uses_usd_not_rupiah():
    """IEEE-CIS dataset is USD — the user prompt must surface `$X,XXX.XX`,
    not `Rp X.XXX.XXX`. A wrong currency label would mislead the LLM into
    writing the recommendation in the wrong magnitude.
    """
    with patch.object(
        sar_service, "_call_chat", return_value=_mock_response(_FULL_SAR_OUTPUT)
    ) as m:
        sar_service.generate_sar(_fake_tx())

    messages = m.call_args.args[1]
    user_msg = next(m for m in messages if m["role"] == "user")["content"]
    assert "$" in user_msg, "amount must be labeled in USD ($)"
    assert "Rp" not in user_msg, "amount must NOT be labeled as Rupiah"
