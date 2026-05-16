"""
Tests for the Router-Worker agent demo.

These tests run completely offline using the MockOpenAIClient — no API
key required. They verify:
  - Routing decisions for each domain (including unknown / low confidence)
  - The agentic loop drives a worker through tool calls and a final answer
  - Cost computation handles known and unknown model names
  - Tool implementations return well-shaped data
  - Empty / malformed inputs are handled defensively
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when pytest is run from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mock_client import MockOpenAIClient  # noqa: E402
from router import route, AGENT_DOMAINS  # noqa: E402
from agents import run_agent, AGENT_CONFIG, TOOL_CALLABLES  # noqa: E402
from orchestrator import handle  # noqa: E402
from pricing import estimate_cost, MODEL_PRICING, DEFAULT_PRICING  # noqa: E402
from tools.tools import get_invoice, create_ticket  # noqa: E402


# ---------------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------------

class TestRouter:
    def setup_method(self):
        self.client = MockOpenAIClient()

    def test_routes_billing_query(self):
        r = route("I was charged twice for my invoice", client=self.client)
        assert r.domain == "billing"
        assert r.confidence >= 0.6
        assert r.input_tokens > 0
        assert r.output_tokens > 0

    def test_routes_support_query(self):
        r = route("API returns a 429 error every time", client=self.client)
        assert r.domain == "support"
        assert r.confidence >= 0.6

    def test_routes_account_query(self):
        r = route("Turn off marketing emails for my account", client=self.client)
        assert r.domain == "account"
        assert r.confidence >= 0.6

    def test_unknown_when_no_match(self):
        r = route("xyz qqq", client=self.client)
        assert r.domain == "unknown"

    def test_empty_input(self):
        r = route("", client=self.client)
        assert r.domain == "unknown"
        assert r.confidence == 0.0

    def test_whitespace_only_input(self):
        r = route("   \n  ", client=self.client)
        assert r.domain == "unknown"

    def test_confidence_threshold_demotes_to_unknown(self):
        # Force a high threshold so even a matching keyword falls back
        r = route("invoice issue", confidence_threshold=0.99, client=self.client)
        assert r.domain == "unknown"


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------

class TestWorkerAgent:
    def setup_method(self):
        self.client = MockOpenAIClient()

    def test_billing_agent_calls_expected_tools(self):
        result = run_agent(
            "billing",
            "I was charged twice for invoice NOV-2024",
            client=self.client,
        )
        assert "get_invoice" in result.tool_calls_made
        assert "apply_credit" in result.tool_calls_made
        assert result.response  # non-empty
        assert result.iterations >= 2  # at least one tool round + final

    def test_support_agent_calls_kb_then_creates_ticket(self):
        result = run_agent(
            "support",
            "API returning 429 errors persistently",
            client=self.client,
        )
        assert "search_knowledge_base" in result.tool_calls_made
        assert "create_ticket" in result.tool_calls_made

    def test_account_agent_updates_preferences(self):
        result = run_agent(
            "account",
            "Turn off marketing emails",
            client=self.client,
        )
        assert "update_preferences" in result.tool_calls_made

    def test_unknown_domain_short_circuits(self):
        result = run_agent("nonexistent_domain", "hi", client=self.client)
        assert result.domain == "unknown"
        assert result.tool_calls_made == []
        assert result.input_tokens == 0  # no API call made

    def test_iteration_count_recorded(self):
        result = run_agent("billing", "refund please", client=self.client)
        assert result.iterations >= 1


# ---------------------------------------------------------------------------
# Orchestrator end-to-end tests
# ---------------------------------------------------------------------------

class TestOrchestrator:
    def setup_method(self):
        self.client = MockOpenAIClient()

    def test_e2e_billing_flow(self, capsys):
        result = handle(
            "I was charged twice for my November invoice",
            verbose=False,
            client=self.client,
        )
        assert result.route.domain == "billing"
        assert result.agent.tool_calls_made
        assert result.total_cost_usd > 0
        # Sanity: total = router + agent
        assert round(result.router_cost_usd + result.agent_cost_usd, 6) == result.total_cost_usd

    def test_e2e_unknown_skips_worker_api(self):
        result = handle("kdjf qowiur", verbose=False, client=self.client)
        assert result.route.domain == "unknown"
        # Agent short-circuited, no input tokens spent on the worker
        assert result.agent.input_tokens == 0
        # Router cost should still be positive (we did call the router)
        assert result.router_cost_usd > 0

    def test_verbose_prints(self, capsys):
        handle("billing problem", verbose=True, client=self.client)
        captured = capsys.readouterr()
        assert "Route:" in captured.out
        assert "Cost:" in captured.out


# ---------------------------------------------------------------------------
# Pricing tests
# ---------------------------------------------------------------------------

class TestPricing:
    def test_known_model_uses_specific_pricing(self):
        # gpt-4o = $2.50/M input, $10/M output
        cost = estimate_cost("gpt-4o", 1_000_000, 1_000_000)
        assert cost == 12.50

    def test_mini_pricing_distinct_from_full(self):
        cost_full = estimate_cost("gpt-4o", 1000, 1000)
        cost_mini = estimate_cost("gpt-4o-mini", 1000, 1000)
        assert cost_full > cost_mini

    def test_unknown_model_uses_default(self):
        cost = estimate_cost("nonexistent-model-2099", 1_000_000, 1_000_000)
        expected = DEFAULT_PRICING["input"] + DEFAULT_PRICING["output"]
        assert cost == expected

    def test_zero_tokens_zero_cost(self):
        assert estimate_cost("gpt-4o", 0, 0) == 0.0

    def test_all_pricing_entries_have_correct_shape(self):
        for model, p in MODEL_PRICING.items():
            assert "input" in p and "output" in p, f"{model} missing pricing keys"
            assert p["input"] >= 0 and p["output"] >= 0


# ---------------------------------------------------------------------------
# Tool schema integrity tests
# ---------------------------------------------------------------------------

class TestToolSchemas:
    def test_each_agent_has_focused_toolset(self):
        # The whole point of the Router-Worker pattern: each agent has FEW tools
        for domain, cfg in AGENT_CONFIG.items():
            assert 1 <= len(cfg["tools"]) <= 5, f"{domain} has wrong number of tools"

    def test_every_tool_in_schema_has_callable(self):
        for domain, cfg in AGENT_CONFIG.items():
            for tool in cfg["tools"]:
                name = tool["function"]["name"]
                assert name in TOOL_CALLABLES, f"No callable for tool '{name}'"

    def test_no_tool_appears_in_multiple_domains(self):
        seen: dict[str, str] = {}
        for domain, cfg in AGENT_CONFIG.items():
            for tool in cfg["tools"]:
                name = tool["function"]["name"]
                assert name not in seen, f"Tool '{name}' in both {seen.get(name)} and {domain}"
                seen[name] = domain


# ---------------------------------------------------------------------------
# Tool implementation tests
# ---------------------------------------------------------------------------

class TestToolImplementations:
    def test_get_invoice_returns_required_fields(self):
        out = get_invoice("ABC-123")
        for key in ("invoice_id", "amount", "status", "date", "description"):
            assert key in out
        assert out["invoice_id"] == "ABC-123"

    def test_create_ticket_returns_ticket_id(self):
        out = create_ticket(subject="Test", description="hello", priority="high")
        assert out["ticket_id"].startswith("TKT-")
        assert out["priority"] == "high"
