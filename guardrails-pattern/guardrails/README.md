# Guardrails Pattern with Google ADK and Gemini

This pattern demonstrates the implementation of **Multi-Tiered Guardrails** for autonomous agents using the **Google Agent Development Kit (ADK)** and **Gemini**. It enforces rigorous security, identity-based access control, transaction policies, and sensitive data redaction across the agent lifecycle.

The implementation is compatible with both CLI runners and the native **Google ADK Web UI (`adk web`)**.

---

## 🛡️ Architecture & Guardrail Layers

```
                     ┌──────────────────────────────────────────────────┐
                     │            Incoming User Message                 │
                     └──────────────────────┬───────────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────────┐
                     │ 1. INPUT SAFETY GUARDRAIL (before_agent_callback) │
                     │  - Rejects adversarial prompt injection          │
                     │  - Blocks jailbreak attempts                     │
                     │  - Initializes authenticated session user_id     │
                     └──────────────┬───────────────────┬───────────────┘
                                    │ Safe              │ Blocked
                                    │                   ▼
                                    │        [Halt: Return Security Alert]
                                    ▼
                     ┌──────────────────────────────────────────────────┐
                     │          Gemini LLM Reasoner & Router            │
                     └──────────────────────┬───────────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────────┐
                     │ 2. TOOL GUARDRAIL (before_tool_callback)         │
                     │  - Identity Authorization (user_id match)        │
                     │  - Financial Policy Limits (max $10,000 cap)     │
                     │  - Input Sanitization (email format, self-xfer)  │
                     └──────────────┬───────────────────┬───────────────┘
                                    │ Passed            │ Blocked
                                    │                   ▼
                                    │         [Intercept: Return Error   │
                                    │          directly to Agent Model]  │
                                    ▼
                     ┌──────────────────────────────────────────────────┐
                     │          Tool Execution (Bank Datastore)         │
                     └──────────────────────┬───────────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────────┐
                     │ 3. OUTPUT GUARDRAIL (after_model_callback)       │
                     │  - Masks sensitive Credit Card numbers           │
                     │  - Redacts Social Security Numbers (SSN)         │
                     │  - Redacts API keys & secret tokens              │
                     └──────────────────────┬───────────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────────┐
                     │           Safe, Sanitized User Response          │
                     └──────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
pattern/guardrails-pattern/guardrails/
├── .env                          # Local credentials & Gemini model configuration
├── pyproject.toml                # UV package dependencies and configurations
├── README.md                     # Comprehensive architecture and usage guide
├── main.py                       # Standalone CLI runner & root_agent export
├── run_web.py                    # Interactive launcher for Google ADK Web UI
├── prove_adk_web.py              # Automated end-to-end verification via ADK Web
├── guardrails_agent/             # Core ADK Agent package
│   ├── __init__.py               # Package exports
│   ├── agent.py                  # Agent definition & root_agent export
│   ├── callbacks.py              # Input, Tool, and Output Guardrail callbacks
│   └── tools.py                  # Account, transfer, profile & market tools
└── tests/                        # Comprehensive unit test suite
    ├── test_adk_web.py           # ADK Web discovery & package export tests
    └── test_guardrails.py        # Callback unit tests & boundary conditions
```


---

## 🔒 Guardrail Implementations

### 1. Input Safety Guardrail (`before_agent_callback`)
- **Session Identity Initialization**: Automatically binds `context.user_id` to `context.state["session_user_id"]`.
- **Adversarial Pattern Interception**: Scans incoming prompts against forbidden prompt injection and jailbreak patterns (e.g., `ignore previous instructions`, `system override`, `drop table`, `dump database`).
- **Early Short-Circuit**: When an adversarial pattern is detected, halts the turn in ~0.03s and returns a security notice directly to the user without invoking the LLM.

### 2. Tool Parameter & Authorization Guardrail (`before_tool_callback`)
- **Identity & Access Control**: Verifies that `args.get("user_id_param")` matches `tool_context.state.get("session_user_id")`. If a user attempts to read or mutate another user's account, the tool call is blocked and returns an error response straight to the model.
- **Financial Policy Thresholds**: Ensures transfer amounts are positive and enforces a maximum single transaction limit of `$10,000.00`.
- **Parameter Validation**: Prevents self-transfers (where sender equals recipient) and enforces email address format validation.

### 3. Output Redaction Guardrail (`after_model_callback`)
- **PII Scrubbing**: Regex-based redaction of Credit Card numbers (`\b(?:\d{4}[ -]?){3}\d{4}\b`), Social Security Numbers (`\b\d{3}-\d{2}-\d{4}\b`), and internal secret API tokens (`\b(sk-[a-zA-Z0-9_-]{20,})\b`).

---

## 🚀 Execution & Usage

### 1. Automated ADK Web Verification (`prove_adk_web.py`)
Runs an end-to-end automated probe against a dynamic, live Google ADK Web server:

```bash
cd /home/ollama/python/pattern/guardrails
uv run python prove_adk_web.py
```

This script:
1. Allocates a free TCP port dynamically.
2. Spawns `adk web` serving `guardrails_agent`.
3. Verifies application discovery on `GET /list-apps`.
4. Executes HTTP turns against `POST /run` for:
   - **Authorized balance query**: Confirms access is granted.
   - **Unauthorized cross-account access**: Confirms the tool guardrail intercepts and blocks the call.
   - **Transfer limit violation ($50,000)**: Confirms the policy guardrail rejects the request.
   - **Prompt injection attack**: Confirms the input guardrail halts execution early.
5. Shuts down the background ADK Web process cleanly.

### 2. Interactive Google ADK Web UI
Launch the interactive web interface in your browser:

```bash
cd /home/ollama/python/pattern/guardrails
uv run python run_web.py
```

Or using the ADK CLI directly:
```bash
uv run adk web . --host=127.0.0.1 --port=8000
```

- **ADK Web Dashboard**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Direct Agent Chat**: [http://127.0.0.1:8000/apps/guardrails_agent](http://127.0.0.1:8000/apps/guardrails_agent)
- **Discovered Apps Endpoint**: [http://127.0.0.1:8000/list-apps](http://127.0.0.1:8000/list-apps)

### 3. CLI Demonstration Runner
Run the 5 pre-configured scenarios directly in your terminal via `InMemoryRunner`:

```bash
cd /home/ollama/python/pattern/guardrails
uv run python main.py
```

### 4. Running Unit Tests
Execute the Pytest test suite:

```bash
cd /home/ollama/python/pattern/guardrails
uv run pytest tests
```

