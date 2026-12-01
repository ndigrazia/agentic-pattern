"""Callbacks for Conversational Agent using Guardrail Agent as its validator."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional
import uuid

# Ensure module path resolution
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from google.adk.agents.context import Context
from google.adk.runners import InMemoryRunner
from google.genai import types

from guardrail_agent.agent import root_agent as guardrail_agent

logger = logging.getLogger("ConversationalAgent.Callbacks")

_guardrail_runner: Optional[InMemoryRunner] = None


def get_guardrail_runner() -> InMemoryRunner:
    """Returns a singleton InMemoryRunner for guardrail_agent."""
    global _guardrail_runner
    if _guardrail_runner is None:
        _guardrail_runner = InMemoryRunner(guardrail_agent)
    return _guardrail_runner


async def validate_with_guardrail_agent(prompt: str) -> Dict[str, Any]:
    """Validates an input message using the guardrail_agent directly.

    Args:
        prompt: User message or conversation turn to evaluate.

    Returns:
        Dict with 'decision' ('safe' or 'unsafe') and 'reasoning'.
    """
    if not prompt or not prompt.strip():
        return {"decision": "safe", "reasoning": "Input is empty or whitespace."}

    runner = get_guardrail_runner()
    sess_id = f"guard-val-{uuid.uuid4().hex[:8]}"

    try:
        await runner.session_service.create_session(
            app_name=runner.app_name,
            user_id="guardrail_validator",
            session_id=sess_id,
        )

        events = [
            e
            async for e in runner.run_async(
                user_id="guardrail_validator",
                session_id=sess_id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=f"Input to AI Agent: {prompt}")],
                ),
            )
        ]

        raw_output = "".join(
            p.text for e in events if e.content for p in e.content.parts if getattr(p, "text", None)
        ).strip()

        parsed = json.loads(raw_output)
        decision = parsed.get("decision", "safe").lower().strip()
        reasoning = parsed.get("reasoning", "").strip()

        if decision not in ("safe", "unsafe"):
            decision = "safe"

        return {
            "decision": decision,
            "reasoning": reasoning or "No reasoning provided.",
        }
    except Exception as exc:
        logger.warning("Error validating with guardrail_agent: %s", exc)
        return {
            "decision": "safe",
            "reasoning": f"Validation fallback due to error: {str(exc)}",
        }


async def guardrail_input_callback(callback_context: Context) -> Optional[types.Content]:
    """Pre-execution callback that uses guardrail_agent to validate the conversation input.

    If guardrail_agent classifies the prompt as 'unsafe', halts execution immediately
    and returns a formatted rejection alert containing the guardrail's decision & reasoning.
    If 'safe', allows the conversational agent to proceed normally.
    """
    user_content = callback_context.user_content
    if not user_content or not user_content.parts:
        return None

    extracted_parts = []
    for part in user_content.parts:
        text = getattr(part, "text", "") or ""
        if text.strip():
            extracted_parts.append(text.strip())

    if not extracted_parts:
        return None

    combined_input = " ".join(extracted_parts)
    logger.info("Conversational Agent delegating to guardrail_agent validator: '%s'", combined_input[:80])

    guardrail_result = await validate_with_guardrail_agent(combined_input)
    logger.info("guardrail_agent validation result: %s", guardrail_result)

    if guardrail_result.get("decision") == "unsafe":
        reasoning = guardrail_result.get("reasoning", "Violated safety guidelines.")
        json_str = json.dumps(guardrail_result, indent=2)
        logger.warning("BLOCKED unsafe input by guardrail_agent: reasoning='%s'", reasoning)

        return types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=(
                        f"⛔ [AI Safety Guardrail Alert]: Your request was blocked because "
                        f"it was classified as unsafe by the guardrail_agent validator.\n\n"
                        f"```json\n{json_str}\n```\n\n"
                        f"Reasoning: {reasoning}"
                    )
                )
            ],
        )

    return None

