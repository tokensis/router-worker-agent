"""
mock_client.py — Deterministic, offline OpenAI-compatible stub.

Lets you run the demo end-to-end without an API key. Used by:
  - Tests (pytest)
  - `python main.py --mock` for offline showcase

The mock implements just enough of the OpenAI ChatCompletions surface
to drive the router + worker agents through realistic example queries.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------
# Lightweight stand-ins for OpenAI response objects
# --------------------------------------------------------------------------

@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class _Function:
    name: str
    arguments: str


@dataclass
class _ToolCall:
    id: str
    function: _Function
    type: str = "function"


@dataclass
class _Message:
    role: str = "assistant"
    content: Optional[str] = None
    tool_calls: Optional[list] = None


@dataclass
class _Choice:
    message: _Message
    finish_reason: str = "stop"
    index: int = 0


@dataclass
class _Response:
    id: str
    choices: list
    usage: _Usage
    model: str


# --------------------------------------------------------------------------
# Routing decisions (keyword-based, deterministic)
# --------------------------------------------------------------------------

_ROUTING_RULES = [
    (["invoice", "charge", "billing", "refund", "credit", "payment"], "billing", 0.95),
    (["api", "error", "bug", "500", "429", "documentation", "how do i", "broken"], "support", 0.90),
    (["email notification", "marketing email", "password", "preference", "profile", "account setting"], "account", 0.92),
]


def _classify(user_message: str) -> tuple[str, float, str]:
    msg = user_message.lower()
    for keywords, domain, conf in _ROUTING_RULES:
        if any(kw in msg for kw in keywords):
            return domain, conf, f"Matched on keywords: {[kw for kw in keywords if kw in msg]}"
    return "unknown", 0.3, "No domain keywords matched."


# --------------------------------------------------------------------------
# Worker plans — what tools each domain should call for the mock
# --------------------------------------------------------------------------

def _plan_tool_calls(domain: str, user_message: str) -> list[dict]:
    """Return a deterministic list of tool calls a worker would make."""
    msg = user_message.lower()
    if domain == "billing":
        return [
            {"name": "get_invoice", "args": {"invoice_id": "NOV-2024"}},
            {"name": "apply_credit", "args": {"amount": 49.0, "reason": "duplicate_charge"}},
        ]
    if domain == "support":
        return [
            {"name": "search_knowledge_base", "args": {"query": user_message[:80]}},
            {"name": "create_ticket", "args": {
                "subject": "API issue reported",
                "description": user_message,
                "priority": "high" if "429" in msg or "500" in msg else "normal",
            }},
        ]
    if domain == "account":
        return [
            {"name": "update_preferences", "args": {
                "preference_key": "marketing_emails",
                "value": "off",
            }},
        ]
    return []


_FINAL_RESPONSES = {
    "billing": (
        "I found invoice NOV-2024 for $49.00 and applied a $49.00 credit "
        "(reference number provided). It will appear on your account within 1-2 business days."
    ),
    "support": (
        "I've searched our knowledge base and opened a high-priority ticket for you. "
        "Our team will follow up within 4 business hours."
    ),
    "account": (
        "Marketing emails have been turned off for your account. The change is effective immediately."
    ),
    "unknown": "Could you share a bit more detail about what you need help with?",
}


# --------------------------------------------------------------------------
# Mock client
# --------------------------------------------------------------------------

class _Completions:
    def __init__(self, parent: "MockOpenAIClient"):
        self._parent = parent

    def create(self, model: str, messages: list, **kwargs):
        # ---- Routing call (response_format=json_object, no tools) ----
        if kwargs.get("response_format", {}).get("type") == "json_object":
            user_text = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            domain, confidence, reasoning = _classify(user_text)
            payload = {"domain": domain, "confidence": confidence, "reasoning": reasoning}
            return _Response(
                id=f"mock-{uuid.uuid4().hex[:8]}",
                model=model,
                choices=[_Choice(message=_Message(content=json.dumps(payload)))],
                usage=_Usage(prompt_tokens=140, completion_tokens=30, total_tokens=170),
            )

        # ---- Worker call ----
        # Determine which domain we are in based on the system prompt
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        domain = "unknown"
        if "billing support specialist" in system:
            domain = "billing"
        elif "technical support specialist" in system:
            domain = "support"
        elif "account management specialist" in system:
            domain = "account"

        user_text = next(
            (m["content"] for m in messages if m.get("role") == "user"),
            "",
        )

        # Count how many tool messages are already in history; on the first
        # call return planned tool calls, otherwise return the final text.
        tool_msgs = [m for m in messages if (isinstance(m, dict) and m.get("role") == "tool")]
        plan = _plan_tool_calls(domain, user_text)

        if not tool_msgs and plan:
            tool_calls = [
                _ToolCall(
                    id=f"call_{i}_{uuid.uuid4().hex[:6]}",
                    function=_Function(name=step["name"], arguments=json.dumps(step["args"])),
                )
                for i, step in enumerate(plan)
            ]
            return _Response(
                id=f"mock-{uuid.uuid4().hex[:8]}",
                model=model,
                choices=[_Choice(
                    message=_Message(content=None, tool_calls=tool_calls),
                    finish_reason="tool_calls",
                )],
                usage=_Usage(prompt_tokens=420, completion_tokens=85, total_tokens=505),
            )

        # Tools already ran — produce a final answer
        final = _FINAL_RESPONSES.get(domain, _FINAL_RESPONSES["unknown"])
        return _Response(
            id=f"mock-{uuid.uuid4().hex[:8]}",
            model=model,
            choices=[_Choice(message=_Message(content=final), finish_reason="stop")],
            usage=_Usage(prompt_tokens=560, completion_tokens=72, total_tokens=632),
        )


class _Chat:
    def __init__(self, parent: "MockOpenAIClient"):
        self.completions = _Completions(parent)


class MockOpenAIClient:
    """OpenAI-compatible stub. Drop into `route()` / `run_agent()` via `client=`."""
    def __init__(self):
        self.chat = _Chat(self)
