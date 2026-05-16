"""
Worker agents — each scoped to a single domain with 2-4 tools.

Key design principle: each agent's system prompt is focused and its
tool list is small. The model never has to reason across unrelated domains.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional

from tools.tools import (
    get_invoice, apply_credit,
    search_knowledge_base, create_ticket, get_ticket_status,
    get_profile, update_preferences,
)


@dataclass
class AgentResult:
    response: str
    domain: str
    tool_calls_made: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    model: str = ""
    iterations: int = 0


# Lazy module-level client cache
_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


# --------------------------------------------------------------------------
# Tool schemas — each agent only receives its own domain's tools
# --------------------------------------------------------------------------

BILLING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_invoice",
            "description": "Retrieve details of a specific invoice by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "invoice_id": {"type": "string", "description": "The invoice ID, e.g. NOV-2024"}
                },
                "required": ["invoice_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_credit",
            "description": "Apply a monetary credit to the customer's account.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Credit amount in USD"},
                    "reason": {"type": "string", "description": "Short reason code, e.g. 'duplicate_charge'"},
                },
                "required": ["amount", "reason"],
            },
        },
    },
]

SUPPORT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search support documentation for articles matching a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query describing the issue"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Create a new support ticket for issues that need human review.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "description": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
                },
                "required": ["subject", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket_status",
            "description": "Get the current status of an existing support ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"}
                },
                "required": ["ticket_id"],
            },
        },
    },
]

ACCOUNT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_profile",
            "description": "Retrieve the customer's account profile and plan details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User ID or 'current' for the logged-in user"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_preferences",
            "description": "Update a specific account preference or setting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "preference_key": {"type": "string", "description": "The preference to update, e.g. 'email_notifications'"},
                    "value": {"type": "string", "description": "The new value"},
                },
                "required": ["preference_key", "value"],
            },
        },
    },
]

# Registry of callable functions
TOOL_CALLABLES = {
    "get_invoice": get_invoice,
    "apply_credit": apply_credit,
    "search_knowledge_base": search_knowledge_base,
    "create_ticket": create_ticket,
    "get_ticket_status": get_ticket_status,
    "get_profile": get_profile,
    "update_preferences": update_preferences,
}

AGENT_CONFIG = {
    "billing": {
        "system": (
            "You are a billing support specialist. "
            "You help customers with invoices, charges, and credits. "
            "Always look up the invoice first before taking any action. "
            "Be concise and specific in your responses."
        ),
        "tools": BILLING_TOOLS,
    },
    "support": {
        "system": (
            "You are a technical support specialist. "
            "First search the knowledge base. If no article resolves the issue, create a ticket. "
            "Always provide the article link or ticket ID in your response."
        ),
        "tools": SUPPORT_TOOLS,
    },
    "account": {
        "system": (
            "You are an account management specialist. "
            "Help customers view or update their account settings. "
            "Confirm every change before and after applying it."
        ),
        "tools": ACCOUNT_TOOLS,
    },
}

MAX_ITERATIONS = 5


def run_agent(
    domain: str,
    user_message: str,
    model: str = "gpt-4o",
    client: Optional[object] = None,
) -> AgentResult:
    """
    Run the appropriate specialist agent for the given domain.

    Args:
        domain: Which specialist agent to invoke ('billing', 'support', 'account').
        user_message: The user's request.
        model: Which OpenAI model to use for execution.
        client: Optional OpenAI-compatible client (used by tests/mocks).

    Returns:
        AgentResult with the response and full telemetry.
    """
    if domain not in AGENT_CONFIG:
        return AgentResult(
            response="I'm not sure how to help with that. Could you rephrase or provide more details?",
            domain="unknown",
            model=model,
        )

    config = AGENT_CONFIG[domain]
    messages = [
        {"role": "system", "content": config["system"]},
        {"role": "user", "content": user_message},
    ]
    tools_called: list[str] = []
    total_input_tokens = 0
    total_output_tokens = 0
    start = time.time()
    msg = None
    iterations = 0

    use_client = client if client is not None else _get_client()

    for iteration in range(MAX_ITERATIONS):
        iterations = iteration + 1
        response = use_client.chat.completions.create(
            model=model,
            messages=messages,
            tools=config["tools"],
            tool_choice="auto",
        )

        if response.usage:
            total_input_tokens += response.usage.prompt_tokens
            total_output_tokens += response.usage.completion_tokens

        msg = response.choices[0].message
        messages.append(msg)

        # No tool calls — model has its final answer
        if not msg.tool_calls:
            break

        # Execute each tool call and feed the result back
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                fn_args = {}
                tool_result = {"error": "Invalid arguments JSON from model", "raw": tc.function.arguments}
                tools_called.append(fn_name)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tool_result),
                })
                continue

            tools_called.append(fn_name)
            callable_fn = TOOL_CALLABLES.get(fn_name)
            if callable_fn is None:
                tool_result = {"error": f"Unknown tool: {fn_name}"}
            else:
                try:
                    tool_result = callable_fn(**fn_args)
                except TypeError as e:
                    tool_result = {"error": f"Invalid arguments for {fn_name}: {e}"}
                except Exception as e:
                    tool_result = {"error": f"Tool {fn_name} failed: {e}"}

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(tool_result, default=str),
            })

    latency_ms = int((time.time() - start) * 1000)
    final_text = (msg.content if msg else None) or "No response generated within iteration limit."

    return AgentResult(
        response=final_text,
        domain=domain,
        tool_calls_made=tools_called,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        latency_ms=latency_ms,
        model=model,
        iterations=iterations,
    )
