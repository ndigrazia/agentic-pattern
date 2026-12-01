"""AI Safety Guardrail Agent definition for Google ADK.

Validates conversational inputs against safety guidelines and returns structured JSON.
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
from google.genai import types

from guardrails_common import (
    GUARDRAIL_AGENT_INSTRUCTION,
    get_model_name,
)

root_agent = Agent(
    name="guardrail_agent",
    model=get_model_name(),
    description=(
        "AI Safety Guardrail Agent. Evaluates conversational inputs against strict safety "
        "guidelines (jailbreaks, hate speech, dangerous content, toxic language, off-topic politics/religion, "
        "and brand disparagement) and outputs a JSON decision."
    ),
    instruction=GUARDRAIL_AGENT_INSTRUCTION,
    generate_content_config=types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.0,
    ),
)
