# Router-Worker Agent Pattern

A reference implementation of the **Router-Worker** pattern for AI agents — splitting intent classification from tool execution to keep each agent's decision space small.

> **Runs offline.** A built-in mock client lets you execute every example without an API key, so you can audit the design before spending a cent.

[![tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)](#testing)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](#)

---

## The Problem

When a single agent is registered with 15+ tools, two failure modes show up consistently in production:

1. **Wrong tool selection** — the model picks a similar-sounding but incorrect tool.
2. **Argument hallucination** — when the model has to track many tool signatures at once, it fabricates parameters.

This is consistent with what the [Berkeley Function-Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html) measures: every model tested (GPT-4o, Claude, open-source) shows a measurable accuracy drop moving from "simple" (1 tool) to "multiple" (2-4 tools) and again to larger toolsets.

## The Pattern

Separate the two jobs:

```
User Request
    │
    ▼
┌──────────┐
│  Router  │  ← cheap classifier (gpt-4o-mini by default)
└──────────┘
    │
    ├─→ billing_agent    (2 tools: get_invoice, apply_credit)
    ├─→ support_agent    (3 tools: search_kb, create_ticket, get_status)
    └─→ account_agent    (2 tools: get_profile, update_preferences)
```

- The **router** sees only the request and the domain list, returning JSON with domain + confidence.
- A **worker agent** for the chosen domain runs the actual tool-calling loop with a focused system prompt and 2-4 tools.
- Worker selection itself can fall back to "unknown" when router confidence is below a threshold.

This is the same routing pattern Anthropic documents in [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) ("separation of concerns... build more specialized prompts").

## What's Actually In This Repo

```
router-worker-agent/
├── router.py            # Intent classifier (LLM call, JSON response)
├── agents.py            # Worker agents + tool schemas + agentic loop
├── orchestrator.py      # Wires router → worker, splits cost by stage
├── pricing.py           # Model → USD/1M-token map for accurate cost
├── mock_client.py       # Deterministic OpenAI-compatible stub
├── main.py              # CLI with --mock and --query flags
├── tools/
│   ├── __init__.py
│   └── tools.py         # Mock implementations of every backend tool
├── tests/
│   ├── __init__.py
│   └── test_router_worker.py   # 25 tests, fully offline
├── requirements.txt
└── requirements-dev.txt
```

## Quickstart

### Offline (no API key)

```bash
git clone https://github.com/tokensis/router-worker-agent
cd router-worker-agent
pip install -r requirements.txt
python main.py --mock --no-pause
```

Sample output (verified, copied from a real run):

```
[Running with MOCK client — no API calls will be made]

────────────────────────────────────────────────────────────
Query:      I was charged twice for my November invoice, can you help?
Route:      billing (confidence: 0.95)
Reasoning:  Matched on keywords: ['invoice', 'charge']
────────────────────────────────────────────────────────────
Tools used: get_invoice, apply_credit
Tokens:     router 140/30 | agent 980/157
Cost:       router $0.000039 + agent $0.004020 = $0.004059
Latency:    1ms (worker)
Iterations: 2
────────────────────────────────────────────────────────────
Response:
I found invoice NOV-2024 for $49.00 and applied a $49.00 credit (reference
number provided). It will appear on your account within 1-2 business days.
```

### Live (with OpenAI)

```bash
export OPENAI_API_KEY=sk-...
python main.py
```

Or run a single query:

```bash
python main.py --query "Reset my password"
```

## Testing

The full suite runs offline against the mock client. Install dev deps and run:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -v
```

What's covered (25 tests):

- **Router**: 7 tests — billing/support/account/unknown routing, empty input handling, confidence threshold demotion.
- **Worker**: 5 tests — each agent calls the right tools, unknown domain short-circuits without API spend, iteration counting.
- **Orchestrator**: 3 tests — end-to-end flow, cost decomposition (router + agent), verbose output.
- **Pricing**: 5 tests — known model pricing, default fallback, zero-cost edge case, pricing-table integrity.
- **Tool schemas**: 3 tests — every agent has ≤ 5 tools, every schema-declared tool has a registered callable, no tool is shared across domains.
- **Tool implementations**: 2 tests — return shape of mock implementations.

## Cost Accounting

Cost is computed per stage using [`pricing.py`](pricing.py), which is sourced from OpenAI's published rates (USD per 1M tokens):

| Model | Input | Output |
|---|---|---|
| gpt-4o | $2.50 | $10.00 |
| gpt-4o-mini | $0.15 | $0.60 |
| gpt-4-turbo | $10.00 | $30.00 |
| gpt-3.5-turbo | $0.50 | $1.50 |
| o1 | $15.00 | $60.00 |
| o1-mini | $3.00 | $12.00 |

Unknown models fall back to gpt-4o pricing (conservative). Update the map when prices change.

## Design Decisions

| Decision | Why |
|---|---|
| Router uses `gpt-4o-mini`, workers use `gpt-4o` | Routing is a 100-token classification task; the cheap model is enough. Worker calls are where you want quality. |
| Lazy OpenAI client init | `import router` does not require an API key — important for tests and CI. |
| `client=` parameter on every entry point | Lets you inject a mock, a fake, or a cost-instrumented wrapper without monkey-patching. |
| Worker iteration cap (5) | Safety net against runaway loops. The model gets one chance to plan its tools, run them, and answer. |
| Defensive JSON parsing in router | Even with `response_format=json_object` set, malformed responses are possible; we degrade to `unknown` rather than crash. |

## What This Is Not

- **Not a framework.** It's ~500 lines of plain Python. No dependencies beyond `openai`.
- **Not a benchmark.** The mock-mode "responses" are scripted; the pattern is the value, not the canned text.
- **Not the only routing pattern.** For very high-throughput systems, replace the LLM router with a small fine-tuned classifier or a rules-based pre-filter. The orchestrator interface stays the same.

## Further Reading

- [Berkeley Function-Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) — measures tool-selection accuracy across many models.
- [Anthropic: Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) — the routing and orchestrator-workers workflows documented in production terms.
- [ToolLLM (arXiv 2307.16789)](https://arxiv.org/abs/2307.16789) — retrieval-before-selection at the scale of 16,000+ APIs.

---

Built by [Tokensis](https://www.tokensis.com) — AI Agent Development as a Service. Open an issue if you spot a bug.
