"""
Router: Intent classification for the Router-Worker agent pattern.

Classifies incoming user requests into one of several agent domains.
Uses a lightweight LLM call — fast and cheap before the main execution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional


AGENT_DOMAINS = {
    "billing": "Questions or issues about invoices, charges, payments, refunds, or credits.",
    "support": "Technical problems, bug reports, how-to questions, or requests for documentation.",
    "account": "Profile updates, password changes, preferences, notifications, or account settings.",
}

ROUTER_SYSTEM_PROMPT = """You are a request classifier for a customer support system.

Given a user's message, classify it into exactly one of the following domains:

{domains}

If the message does not clearly fit any domain, set "domain" to "unknown".

Respond with JSON only, with this exact shape:
{{
  "domain": "<billing|support|account|unknown>",
  "confidence": <0.0 to 1.0>,
  "reasoning": "<one sentence>"
}}
""".format(
    domains="\n".join(f"- {k}: {v}" for k, v in AGENT_DOMAINS.items())
)


@dataclass
class RouteResult:
    domain: str
    confidence: float
    reasoning: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


# Lazy module-level client cache (avoid import-time API key requirement)
_client = None


def _get_client():
    """Lazily instantiate the OpenAI client so importing this module
    does not require an API key at import time (useful for testing)."""
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


def route(
    user_message: str,
    confidence_threshold: float = 0.6,
    model: str = "gpt-4o-mini",
    client: Optional[object] = None,
) -> RouteResult:
    """
    Classify a user message into an agent domain.

    Args:
        user_message: The raw user query.
        confidence_threshold: Below this confidence, falls back to 'unknown'.
        model: Which OpenAI model to use for routing (default gpt-4o-mini).
        client: Optional OpenAI-compatible client (used by tests/mocks).

    Returns:
        RouteResult with domain, confidence, reasoning, and token usage.
    """
    if not user_message or not user_message.strip():
        return RouteResult(
            domain="unknown",
            confidence=0.0,
            reasoning="Empty message.",
            model=model,
        )

    use_client = client if client is not None else _get_client()

    response = use_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw_content = response.choices[0].message.content or "{}"
    try:
        result = json.loads(raw_content)
    except json.JSONDecodeError:
        # Defensive: model returned malformed JSON despite response_format
        return RouteResult(
            domain="unknown",
            confidence=0.0,
            reasoning="Router returned invalid JSON.",
            input_tokens=getattr(response.usage, "prompt_tokens", 0) if response.usage else 0,
            output_tokens=getattr(response.usage, "completion_tokens", 0) if response.usage else 0,
            model=model,
        )

    domain = result.get("domain", "unknown")
    # Guard against the model inventing a domain name
    if domain not in AGENT_DOMAINS and domain != "unknown":
        domain = "unknown"

    try:
        confidence = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    # Fallback if below confidence threshold
    if confidence < confidence_threshold:
        domain = "unknown"

    return RouteResult(
        domain=domain,
        confidence=confidence,
        reasoning=str(result.get("reasoning", "")),
        input_tokens=getattr(response.usage, "prompt_tokens", 0) if response.usage else 0,
        output_tokens=getattr(response.usage, "completion_tokens", 0) if response.usage else 0,
        model=model,
    )
