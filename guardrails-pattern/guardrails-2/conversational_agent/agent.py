"""Conversational Agent definition for Google ADK.

Chats with user while validated and protected by Guardrail Agent exclusively in before_agent_callback.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Ensure module path resolution
current_dir = str(Path(__file__).resolve().parent)
parent_dir = str(Path(__file__).resolve().parent.parent)
for p in (current_dir, parent_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from google.adk.agents import Agent

from conversational_agent.callbacks import guardrail_input_callback
from guardrails_common import (
    CONVERSATIONAL_AGENT_INSTRUCTION,
    get_model_name,
)

root_agent = Agent(
    name="conversational_agent",
    model=get_model_name(),
    description=(
        "Conversational Agent for chatting with users. Uses guardrail_agent as a safety "
        "validator exclusively in before_agent_callback to intercept, evaluate, and block "
        "unsafe, off-topic, or adversarial inputs."
    ),
    instruction=CONVERSATIONAL_AGENT_INSTRUCTION,
    before_agent_callback=guardrail_input_callback,
    tools=[],
)


