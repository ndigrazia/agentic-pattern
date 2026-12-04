# 📊 LLM Token Usage Monitoring Agent (Google ADK Web)

An enterprise-ready **Google Agent Development Kit (ADK)** agent that answers user queries while actively monitoring, tracking, and persisting LLM **Input (Prompt) Tokens**, **Output (Candidate) Tokens**, cumulative token consumption, and estimated processing costs in real time.

Built for seamless exploration, multi-turn chatting, and verification in **ADK Web**.

---

## 🌟 Key Features

1. **Pre-Model Token Calculation (`before_model_callback`) & Post-Model Interception (`after_model_callback`)**:
   - Calculates prompt/request token amount **before calling the model** via Google ADK's `before_model_callback` hook (`calculate_tokens_before_model`).
   - Intercepts every LLM response via Google ADK's `after_model_callback` hook (`track_and_save_token_metrics`).
   - Extracts exact `prompt_token_count` (input tokens) and `candidates_token_count` (output tokens) from `llm_response.usage_metadata`.
   - Integrated **BPE Tokenizer** (`tiktoken` `cl100k_base`) calculates exact tokens for any prompt/request offline without external API latency.
   - Supports Google GenAI `count_tokens` API when live API credentials are configured.

2. **Persistent Storage & Session State**:
   - Updates ADK Session State (`context.state`) across conversational turns, including `metrics:before_model_tokens`, `metrics:cumulative_input_tokens`, `metrics:cumulative_output_tokens`, and `metrics:cumulative_total_tokens`.
   - Automatically persists all metrics and turn records into `token_metrics.json` on disk with thread-safety.

3. **Built-in Conversational Token Tools**:
   - `get_token_metrics`: Produces a rich Markdown report of input/output tokens, averages, and estimated USD cost.
   - `get_token_metrics_history`: Tabulates chronological history of recent queries and their individual token counts.
   - `reset_token_metrics`: Clears counters for the active session.

4. **Tested & Ready for ADK Web**:
   - Full discovery support via `google.adk.cli web`.
   - Includes `run_web.py` launcher and `prove_adk_web.py` automated end-to-end proof test.

---

## 🏗️ Project Architecture

```
pattern-3/agentic-pattern/evaluation-monitoring/token/
├── .env                       # Environment configuration (GOOGLE_API_KEY, MODEL)
├── pyproject.toml             # Project metadata and dependencies
├── metrics.py                 # Token tracker, cost math, persistence, and reporting
├── main.py                    # Standalone quick demonstration
├── run_web.py                 # Interactive ADK Web launcher script
├── prove_adk_web.py           # Automated end-to-end live ADK Web proof
├── token_metrics.json         # Persisted JSON token metrics records
├── token_agent/
│   ├── __init__.py            # Exposes root_agent for ADK discovery
│   └── agent.py               # ADK Agent definition, tools, and after_model_callback
└── tests/
    └── test_token_agent.py    # Unit & integration test suite (pytest)
```

---

## 🚀 How to Test in ADK Web

### 1. Launch the ADK Web Server
Run the interactive launcher:
```bash
python run_web.py
```
*(Or run directly via ADK CLI: `adk web . --port=8000`)*

The server will automatically start on an available port:
```
===========================================================================
🚀 GOOGLE ADK WEB - LLM TOKEN USAGE METRICS MONITORING AGENT
===========================================================================
👉 Local Web UI available at: http://127.0.0.1:8000
👉 Discovered Agent: token_agent
===========================================================================
```

### 2. Open the Web UI
Open your browser at `http://127.0.0.1:8000`. You will see `token_agent` available in the applications dropdown.

### 3. Interact with the Agent & Test Token Tracking
In the ADK Web chat interface, try queries such as:

- **Generate Content & Automatic Pre-Model Token Calculation**:
  > *"Explain how quantum computing works in two sentences."*
  - `before_model_callback` automatically calculates prompt tokens before the model is called.
  - The model generates the answer while `after_model_callback` captures the exact prompt and candidate token counts.

- **Check Current Token Usage**:
  > *"What are my current token metrics for this session?"*
  - The agent invokes `get_token_metrics` and renders a clean Markdown summary table with input tokens, output tokens, cumulative totals, and estimated cost.

- **Reset Token Metrics**:
  > *"Reset my token metrics."*
  - The agent invokes `reset_token_metrics` and clears session counters.

- **Inspect Session State in ADK Web**:
  - ADK Web includes a Session State viewer in the side panel. You will see `metrics:before_model_tokens`, `metrics:cumulative_input_tokens`, `metrics:cumulative_output_tokens`, `metrics:cumulative_total_tokens`, and `metrics:last_query_tokens` updated live!

---

## 🧪 Automated Proof & Tests

### Automated End-to-End Proof (Live ADK Web)
Executes `prove_adk_web.py` which boots `adk web` in a subprocess, executes multi-turn queries, inspects session state over HTTP `/run`, and verifies that `token_metrics.json` is correctly written to disk:
```bash
python prove_adk_web.py
```

### Unit & Integration Test Suite
Run the full pytest suite:
```bash
pytest tests/
```
All tests validate mathematical calculations, persistence mechanisms, mock callback hooks, tool executions, and live ADK runner flows.

