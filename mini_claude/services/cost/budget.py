"""Budget and cost tracking — check limits and compute estimated USD cost."""

from __future__ import annotations


def compute_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD using simple pricing model:
    $3/M input tokens, $15/M output tokens."""
    return (input_tokens / 1_000_000) * 3 + (output_tokens / 1_000_000) * 15


def check_budget(
    *,
    input_tokens: int,
    output_tokens: int,
    current_turns: int,
    max_cost_usd: float | None = None,
    max_turns: int | None = None,
) -> dict:
    """Check whether budget or turn limits have been exceeded.

    Returns {"exceeded": bool, "reason"?: str}.
    """
    if max_cost_usd is not None:
        cost = compute_cost_usd(input_tokens, output_tokens)
        if cost >= max_cost_usd:
            return {"exceeded": True, "reason": f"Cost limit reached (${cost:.4f} >= ${max_cost_usd})"}
    if max_turns is not None and current_turns >= max_turns:
        return {"exceeded": True, "reason": f"Turn limit reached ({current_turns} >= {max_turns})"}
    return {"exceeded": False}
