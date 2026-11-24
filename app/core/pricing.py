from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    input_usd_per_million: float
    output_usd_per_million: float
    source: str


MODEL_PRICING = {
    "gemini-2.5-flash-lite": ModelPricing(
        input_usd_per_million=0.10,
        output_usd_per_million=0.40,
        source="google_public_standard_list_price",
    ),
}


def estimate_cost(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
) -> tuple[float | None, str]:
    """Estimate text-token cost using configured public list prices."""

    normalized_model = model.removeprefix("google/")

    pricing = MODEL_PRICING.get(normalized_model)

    if pricing is None:
        return None, "unavailable"

    if input_tokens is None or output_tokens is None:
        return None, "unavailable"

    cost = (
        input_tokens * pricing.input_usd_per_million
        + output_tokens * pricing.output_usd_per_million
    ) / 1_000_000

    return cost, "estimated_list_price"
