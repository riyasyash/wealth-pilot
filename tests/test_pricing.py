from app.core.pricing import estimate_cost


def test_gemini_flash_lite_estimates_cost():
    cost, source = estimate_cost(
        "google/gemini-2.5-flash-lite",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )

    assert cost == 0.50
    assert source == "estimated_list_price"


def test_unknown_model_has_unknown_cost():
    cost, source = estimate_cost(
        "unknown/model",
        input_tokens=1000,
        output_tokens=500,
    )

    assert cost is None
    assert source == "unavailable"


def test_missing_usage_has_unknown_cost():
    cost, source = estimate_cost(
        "google/gemini-2.5-flash-lite",
        input_tokens=None,
        output_tokens=500,
    )

    assert cost is None
    assert source == "unavailable"
