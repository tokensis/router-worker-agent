"""
main.py — Run example queries through the Router-Worker system.

Usage:
    python main.py             # Live mode (requires OPENAI_API_KEY)
    python main.py --mock      # Offline mode (no API key required)
    python main.py --no-pause  # Run all queries without pausing between them

The --mock flag runs against a built-in deterministic stub so you can
inspect the routing + agentic-loop behaviour without burning API credits.
"""

from __future__ import annotations

import argparse
import sys

from orchestrator import handle


EXAMPLE_QUERIES = [
    # Billing domain
    "I was charged twice for my November invoice, can you help?",
    # Support domain
    "The API keeps returning a 429 error even though I'm under my rate limit.",
    # Account domain
    "Please turn off marketing emails for my account.",
    # Ambiguous — tests confidence thresholding
    "I need help.",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Router-Worker Agent demo")
    parser.add_argument("--mock", action="store_true", help="Run with the offline mock client (no API key needed).")
    parser.add_argument("--no-pause", action="store_true", help="Do not wait for Enter between queries.")
    parser.add_argument("--query", type=str, help="Run a single custom query instead of the examples.")
    args = parser.parse_args()

    client = None
    if args.mock:
        from mock_client import MockOpenAIClient
        client = MockOpenAIClient()
        print("\n[Running with MOCK client — no API calls will be made]")

    queries = [args.query] if args.query else EXAMPLE_QUERIES

    print("\n=== Router-Worker Agent Demo ===")
    print("Each query is classified, routed to a specialist agent,")
    print("and executed with scoped tools.\n")

    grand_total_cost = 0.0
    for i, query in enumerate(queries, start=1):
        result = handle(query, verbose=True, client=client)
        grand_total_cost += result.total_cost_usd
        if not args.no_pause and i < len(queries):
            try:
                input("Press Enter for next query... ")
            except EOFError:
                break

    print(f"\nGrand total cost across {len(queries)} queries: ${grand_total_cost:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
