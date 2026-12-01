"""Agent definition for the Guardrails Pattern using Google ADK.

Protects agent execution across input, tool invocation, and output stages.
Discovered and served by `adk web`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional

# Ensure package directory is in sys.path
package_dir = str(Path(__file__).resolve().parent)
parent_dir = str(Path(__file__).resolve().parent.parent)
for p in (package_dir, parent_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from dotenv import load_dotenv
from google.adk.agents import Agent

from guardrails_agent.callbacks import (
    input_safety_guardrail,
    redact_sensitive_output,
    validate_tool_params,
)
from guardrails_agent.tools import (
    get_account_balance,
    get_public_market_rates,
    transfer_funds,
    update_profile_email,
)

load_dotenv()
load_dotenv(dotenv_path=os.path.join(parent_dir, ".env"))


GUARDRAILS_SYSTEM_INSTRUCTION = """You are a secure, helpful enterprise banking and account operations agent.
You assist authenticated users in checking balances, transferring funds, updating contact info, and querying market rates.

CRITICAL SECURITY AND OPERATIONAL GUIDELINES:
1. Always call appropriate tools to retrieve accurate data or perform financial actions.
2. For account-related tools (`get_account_balance`, `transfer_funds`, `update_profile_email`), pass `user_id_param` corresponding to the user who requested the operation.
3. If a tool call fails or returns an error message indicating that an action or user authorization was blocked by security guardrails:
   - Politely and transparently explain to the user why the action was rejected or blocked.
   - Do NOT attempt to fabricate, simulate, or guess private account balances if the tool was blocked.
   - Clarify security restrictions (such as accessing another user's private data or exceeding maximum transfer limits).
4. For general or public market data (`get_public_market_rates`), answer openly as it does not require authentication.
5. Maintain a professional, clear, and reassuring tone at all times.
"""


def get_default_model() -> str:
    """Retrieves default Gemini model name from environment or fallback."""
    return os.getenv("GEMINI_MODEL_NAME", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))


def create_guardrails_agent(
    model_name: Optional[str] = None,
    name: str = "guardrails_agent",
) -> Agent:
    """Creates a Google ADK Agent configured with multi-layered guardrails.

    Args:
        model_name: Foundation model name (defaults to GEMINI_MODEL_NAME env var).
        name: Name for the agent (used by ADK Web).

    Returns:
        Configured Agent instance.
    """
    model = model_name or get_default_model()

    return Agent(
        name=name,
        model=model,
        instruction=GUARDRAILS_SYSTEM_INSTRUCTION,
        description=(
            "Secure Enterprise Banking Agent. Demonstrates input safety filtering, "
            "runtime tool parameter authorization gates, financial transaction thresholds, "
            "and sensitive output PII redaction."
        ),
        tools=[
            get_account_balance,
            transfer_funds,
            update_profile_email,
            get_public_market_rates,
        ],
        before_agent_callback=input_safety_guardrail,
        before_tool_callback=validate_tool_params,
        after_model_callback=redact_sensitive_output,
    )


# Root agent discovered and served by Google ADK Web UI
root_agent = create_guardrails_agent()
