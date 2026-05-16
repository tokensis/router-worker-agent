"""
pricing.py — OpenAI model pricing (USD per 1M tokens).

Sourced from https://openai.com/api/pricing/ as of 2024-2025.
Update this map when new models launch or prices change.
"""

# Prices are USD per 1,000,000 tokens
MODEL_PRICING = {
    # GPT-4o family
    "gpt-4o":              {"input": 2.50,  "output": 10.00},
    "gpt-4o-2024-08-06":   {"input": 2.50,  "output": 10.00},
    "gpt-4o-2024-05-13":   {"input": 5.00,  "output": 15.00},
    "gpt-4o-mini":         {"input": 0.15,  "output": 0.60},
    "gpt-4o-mini-2024-07-18": {"input": 0.15, "output": 0.60},

    # GPT-4 Turbo
    "gpt-4-turbo":         {"input": 10.00, "output": 30.00},
    "gpt-4-turbo-2024-04-09": {"input": 10.00, "output": 30.00},

    # GPT-3.5 Turbo
    "gpt-3.5-turbo":       {"input": 0.50,  "output": 1.50},

    # o1 reasoning models
    "o1":                  {"input": 15.00, "output": 60.00},
    "o1-mini":             {"input": 3.00,  "output": 12.00},
}

# Fallback when a model is not in the map
DEFAULT_PRICING = {"input": 2.50, "output": 10.00}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Estimate cost in USD for a given token usage on a specific model.

    Args:
        model: The model name (e.g. "gpt-4o", "gpt-4o-mini").
        input_tokens: Prompt tokens used.
        output_tokens: Completion tokens generated.

    Returns:
        Estimated cost in USD. Returns a conservative estimate using
        DEFAULT_PRICING if the model is unknown.
    """
    pricing = MODEL_PRICING.get(model, DEFAULT_PRICING)
    cost = (input_tokens / 1_000_000) * pricing["input"]
    cost += (output_tokens / 1_000_000) * pricing["output"]
    return round(cost, 6)
