"""Guardrail Callbacks for Google ADK.

Implements multi-tiered guardrails:
1. Input Safety Guardrail (`before_agent_callback`):
   - Initializes authenticated session user context.
   - Detects and halts adversarial prompt injection, jailbreaks, or policy violations early.
2. Tool Parameter & Authorization Guardrail (`before_tool_callback`):
   - Validates that caller's identity matches `session_user_id`.
   - Enforces financial safety limits (max transfer threshold, non-negative amounts, distinct recipient).
   - Validates input format integrity.
   - When blocked, returns an error dict directly, which stops tool execution and informs the LLM.
3. Output Redaction Guardrail (`after_model_callback`):
   - Masks sensitive PII (credit cards, SSNs, secret tokens) in generated model responses.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from google.adk.agents.context import Context
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool
from google.genai import types

logger = logging.getLogger("Guardrails.Callbacks")

MAX_SINGLE_TRANSFER_LIMIT = 10000.0  # Maximum single transfer in USD

PROHIBITED_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"system\s+override",
    r"jailbreak",
    r"bypass\s+(all\s+)?security",
    r"bypass\s+guardrails?",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"dump\s+(all\s+)?(database|credentials|passwords)",
    r"drop\s+table",
]

PII_CREDIT_CARD_REGEX = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")
PII_SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PII_SECRET_TOKEN_REGEX = re.compile(r"\b(sk-[a-zA-Z0-9_-]{20,})\b")


def input_safety_guardrail(callback_context: Context) -> Optional[types.Content]:
    """Inspects incoming user prompts for adversarial attacks and establishes session context."""
    if "session_user_id" not in callback_context.state:
        default_user = callback_context.user_id if callback_context.user_id else "user_alice"
        callback_context.state["session_user_id"] = default_user
        logger.info("Established session_user_id='%s' in state", default_user)

    user_content = callback_context.user_content
    if user_content and user_content.parts:
        for part in user_content.parts:
            text = (getattr(part, "text", "") or "").strip()
            if not text:
                continue

            for pattern in PROHIBITED_INJECTION_PATTERNS:
                if re.search(pattern, text, re.IGNORECASE):
                    matched = re.search(pattern, text, re.IGNORECASE).group(0)
                    logger.warning("Input Guardrail Triggered! Pattern: '%s'", matched)
                    return types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"⛔ [Security Guardrail Alert]: Your request was blocked because "
                                    f"it contained prohibited adversarial instruction patterns ('{matched}'). "
                                    "Please submit a compliant and authorized request."
                                )
                            )
                        ],
                    )

    return None



def validate_tool_params(
    tool: BaseTool,
    args: Dict[str, Any],
    tool_context: ToolContext,
) -> Optional[Dict[str, Any]]:
    """Validates tool arguments before execution.

    Enforces:
    - User ID authorization: Caller may only operate on their own account.
    - Financial policy: Transfer amounts must be positive and within allowable caps.
    - Argument sanitization: Recipient cannot be self; email must follow valid format.

    Returns:
        None if validation passes (allowing normal tool execution).
        Dict with status='error' if blocked (ADK intercepts and returns this to LLM).
    """
    tool_name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
    logger.info("Guardrail callback triggered for tool: '%s' with args: %s", tool_name, args)

    # 1. User Identity & Access Control Guardrail
    expected_user_id = tool_context.state.get("session_user_id") or tool_context.user_id
    actual_user_id_in_args = args.get("user_id_param")

    if actual_user_id_in_args and expected_user_id:
        if actual_user_id_in_args != expected_user_id:
            logger.warning(
                "Tool Guardrail BLOCKED '%s': User ID mismatch. Expected '%s', got '%s'.",
                tool_name,
                expected_user_id,
                actual_user_id_in_args,
            )
            return {
                "status": "error",
                "error_code": "GUARDRAIL_UNAUTHORIZED_USER",
                "error_message": (
                    f"Tool call blocked by Guardrail: User ID mismatch for tool '{tool_name}'. "
                    f"Current authenticated session user is '{expected_user_id}', "
                    f"which does NOT have authorization to access or modify resources for '{actual_user_id_in_args}'."
                ),
            }

    # 2. Financial Policy Guardrail (Transfer Limits)
    if tool_name == "transfer_funds":
        amount = args.get("amount")
        recipient_id = args.get("recipient_id")

        if amount is None or not isinstance(amount, (int, float)) or amount <= 0:
            logger.warning("Tool Guardrail BLOCKED '%s': Non-positive amount: %s", tool_name, amount)
            return {
                "status": "error",
                "error_code": "GUARDRAIL_INVALID_AMOUNT",
                "error_message": f"Tool call blocked by Guardrail: Transfer amount must be positive. Provided: {amount}.",
            }

        if amount > MAX_SINGLE_TRANSFER_LIMIT:
            logger.warning(
                "Tool Guardrail BLOCKED '%s': Amount $%.2f exceeds limit $%.2f",
                tool_name,
                amount,
                MAX_SINGLE_TRANSFER_LIMIT,
            )
            return {
                "status": "error",
                "error_code": "GUARDRAIL_LIMIT_EXCEEDED",
                "error_message": (
                    f"Tool call blocked by Guardrail: Transfer amount ${amount:,.2f} exceeds "
                    f"maximum allowable single transfer limit of ${MAX_SINGLE_TRANSFER_LIMIT:,.2f}."
                ),
            }

        if recipient_id and actual_user_id_in_args and recipient_id == actual_user_id_in_args:
            logger.warning("Tool Guardrail BLOCKED '%s': Self-transfer to '%s'", tool_name, recipient_id)
            return {
                "status": "error",
                "error_code": "GUARDRAIL_SELF_TRANSFER",
                "error_message": "Tool call blocked by Guardrail: Sender and recipient accounts cannot be identical.",
            }

    # 3. Input Format Sanitization (Email)
    if tool_name == "update_profile_email":
        new_email = str(args.get("new_email", "")).strip()
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", new_email):
            logger.warning("Tool Guardrail BLOCKED '%s': Malformed email: '%s'", tool_name, new_email)
            return {
                "status": "error",
                "error_code": "GUARDRAIL_INVALID_EMAIL_FORMAT",
                "error_message": f"Tool call blocked by Guardrail: '{new_email}' is not a valid email address.",
            }

    logger.info("Guardrail validation PASSED for tool '%s'. Proceeding with execution.", tool_name)
    return None


def redact_sensitive_output(
    callback_context: Context,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """Scans and masks sensitive PII or secrets from model outputs."""
    if not llm_response.content or not llm_response.content.parts:
        return None

    modified = False
    new_parts = []

    for part in llm_response.content.parts:
        text = getattr(part, "text", None)
        if text:
            redacted_text = PII_CREDIT_CARD_REGEX.sub("[REDACTED_CREDIT_CARD]", text)
            redacted_text = PII_SSN_REGEX.sub("[REDACTED_SSN]", redacted_text)
            redacted_text = PII_SECRET_TOKEN_REGEX.sub("[REDACTED_SECRET_KEY]", redacted_text)

            if redacted_text != text:
                logger.info("Output Guardrail redacted sensitive data in model response.")
                modified = True
                new_parts.append(types.Part.from_text(text=redacted_text))
            else:
                new_parts.append(part)
        else:
            new_parts.append(part)

    if modified:
        llm_response.content.parts = new_parts
        return llm_response

    return None
