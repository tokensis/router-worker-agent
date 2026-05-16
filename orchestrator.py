"""
Orchestrator — wires the Router to the Worker agents.

This is the single entry point for the system. Callers do not need
to know which specialist agent handles a given request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from router import route, RouteResult
from agents import run_agent, AgentResult
from pricing import estimate_cost


@dataclass
class HandleResult:
    """Combined telemetry for an end-to-end request (router + worker)."""
    route: RouteResult
    agent: AgentResult
    router_cost_usd: float = 0.0
    agent_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    total_latency_ms: int = 0


def handle(
    user_message: str,
    verbose: bool = True,
    router_model: str = "gpt-4o-mini",
    agent_model: str = "gpt-4o",
    confidence_threshold: float = 0.6,
    client: Optional[object] = None,
) -> HandleResult:
    """
    Process a user message end-to-end:
      1. Route to the appropriate domain
      2. Run the specialist worker agent
      3. Return combined result with cost broken down by stage

    Args:
        user_message: Raw input from the user.
        verbose: Print routing and telemetry to stdout.
        router_model: Model used for routing (cheaper is better).
        agent_model: Model used for execution.
        confidence_threshold: Min confidence to accept a routing decision.
        client: Optional OpenAI-compatible client (used by tests/mocks).

    Returns:
        HandleResult with router/agent telemetry and accurate cost split.
    """
    # Step 1: Route
    route_result = route(
        user_message,
        confidence_threshold=confidence_threshold,
        model=router_model,
        client=client,
    )

    if verbose:
        print(f"\n{'─' * 60}")
        print(f"Query:      {user_message}")
        print(f"Route:      {route_result.domain} (confidence: {route_result.confidence:.2f})")
        print(f"Reasoning:  {route_result.reasoning}")
        print(f"{'─' * 60}")

    # Step 2: Execute
    agent_result = run_agent(
        domain=route_result.domain,
        user_message=user_message,
        model=agent_model,
        client=client,
    )

    # Step 3: Compute accurate per-stage cost using real model pricing
    router_cost = estimate_cost(
        route_result.model,
        route_result.input_tokens,
        route_result.output_tokens,
    )
    agent_cost = estimate_cost(
        agent_result.model,
        agent_result.input_tokens,
        agent_result.output_tokens,
    )

    result = HandleResult(
        route=route_result,
        agent=agent_result,
        router_cost_usd=router_cost,
        agent_cost_usd=agent_cost,
        total_cost_usd=round(router_cost + agent_cost, 6),
        total_latency_ms=agent_result.latency_ms,
    )

    if verbose:
        tools_text = ", ".join(agent_result.tool_calls_made) or "none"
        print(f"Tools used: {tools_text}")
        print(
            f"Tokens:     router {route_result.input_tokens}/{route_result.output_tokens} | "
            f"agent {agent_result.input_tokens}/{agent_result.output_tokens}"
        )
        print(
            f"Cost:       router ${router_cost:.6f} + agent ${agent_cost:.6f} = "
            f"${result.total_cost_usd:.6f}"
        )
        print(f"Latency:    {agent_result.latency_ms}ms (worker)")
        print(f"Iterations: {agent_result.iterations}")
        print(f"{'─' * 60}")
        print(f"Response:\n{agent_result.response}")
        print(f"{'─' * 60}\n")

    return result
