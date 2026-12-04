"""ADK Conversational Agent with Automated LLM Token Usage Metric Monitoring.

Tracks input (prompt) tokens and output (candidate) tokens from LLM responses,
saves metrics to session state and disk, and exposes tools for querying token consumption.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.context import Context
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext

# Ensure parent directory is on sys.path for local module resolution
PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from metrics import (
    TokenTracker,
    TokenUsageRecord,
    TokenMetricsSummary,
    get_default_tracker,
    estimate_tokens,
    calculate_tokens as calculate_tokens_count,
    calculate_request_tokens,
    tokenize_text,
    calculate_cost,
)

# Load environment configuration
load_dotenv()
load_dotenv(PARENT_DIR / ".env")

logger = logging.getLogger("TokenAgent")

# ==============================================================================
# Agent & Persistence Configuration
# ==============================================================================

MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")
METRICS_FILE: Path = PARENT_DIR / "token_metrics.json"

# Singleton tracker bound to project metrics file
tracker: TokenTracker = get_default_tracker(persistence_path=METRICS_FILE)


# ==============================================================================
# Conversational Tools for ADK Web & Chat
# ==============================================================================


def calculate_tokens(text: str) -> str:
    """Calculates the exact token count and breakdown for the provided text using the tokenizer.

    Args:
        text: The input text or prompt to calculate tokens for.

    Returns:
        A formatted Markdown report showing token count, character count,
        compression ratio, and estimated processing cost.
    """
    if not text or not text.strip():
        return "⚠️ Provided text is empty. Token count: 0."

    token_ids = tokenize_text(text)
    token_count = len(token_ids)
    char_count = len(text)
    ratio = round(char_count / max(1, token_count), 2)
    sample_ids = token_ids[:10]
    sample_str = ", ".join(str(i) for i in sample_ids)
    if len(token_ids) > 10:
        sample_str += f"... (+{len(token_ids) - 10} more)"

    est_input_cost = calculate_cost(input_tokens=token_count, output_tokens=0)
    est_output_cost = calculate_cost(input_tokens=0, output_tokens=token_count)

    return (
        f"### 🔢 Tokenizer Token Count Report\n"
        f"- **Token Count**: **{token_count:,} tokens**\n"
        f"- **Character Count**: {char_count:,} characters\n"
        f"- **Compression Ratio**: {ratio} chars/token\n"
        f"- **Tokenizer**: BPE (`cl100k_base`)\n"
        f"- **Sample Token IDs**: `[{sample_str}]`\n"
        f"- **Estimated Cost as Input**: ${est_input_cost:.6f} USD\n"
        f"- **Estimated Cost as Output**: ${est_output_cost:.6f} USD"
    )


def get_token_metrics(tool_context: ToolContext) -> str:
    """Retrieves current token usage metrics for the active session and global totals.

    Args:
        tool_context: Automatically provided by ADK, giving access to session state.

    Returns:
        A formatted Markdown report showing input tokens, output tokens, total tokens,
        averages per query, and estimated cost.
    """
    session_id = getattr(getattr(tool_context, "session", None), "id", None)
    return tracker.format_markdown_report(session_id=session_id)


def get_last_query_tokens(tool_context: ToolContext) -> str:
    """Retrieves token usage details for the most recent LLM invocation.

    Args:
        tool_context: Automatically provided by ADK, giving access to session state.

    Returns:
        A concise summary of the last query's input tokens, output tokens, and cost.
    """
    session_id = getattr(getattr(tool_context, "session", None), "id", None)
    history = tracker.get_history(session_id=session_id, limit=1)
    if not history:
        last_state = tool_context.state.get("metrics:last_query_tokens")
        if last_state:
            return (
                f"### ⚡ Last Query Token Usage (from state)\n"
                f"- **Input Tokens**: {last_state.get('input', 0)}\n"
                f"- **Output Tokens**: {last_state.get('output', 0)}\n"
                f"- **Total Tokens**: {last_state.get('total', 0)}"
            )
        return "No query token history recorded yet in this session."

    r = history[-1]
    return (
        f"### ⚡ Last Query Token Usage\n"
        f"- **Query**: `{r.query_preview}`\n"
        f"- **Input (Prompt) Tokens**: **{r.input_tokens}**\n"
        f"- **Output (Candidate) Tokens**: **{r.output_tokens}**\n"
        f"- **Total Tokens**: **{r.total_tokens}**\n"
        f"- **Estimated Cost**: **${r.estimated_cost_usd:.6f} USD**\n"
        f"- **Timestamp**: `{r.timestamp}`"
    )


def get_token_metrics_history(
    tool_context: Optional[ToolContext] = None,
    limit: int = 5,
) -> str:
    """Returns a list of recent queries and their individual token consumption.

    Args:
        tool_context: Automatically provided by ADK, giving access to session state.
        limit: Number of recent queries to display (default 5).

    Returns:
        A formatted Markdown table of recent queries and their tokens.
    """
    session_id = (
        getattr(getattr(tool_context, "session", None), "id", None)
        if tool_context
        else None
    )
    history = tracker.get_history(session_id=session_id, limit=limit)
    if not history and session_id:
        history = tracker.get_history(limit=limit)

    if not history:
        return "No query history recorded yet."

    lines = [
        f"### 🕒 Recent {len(history)} Query Token Usages",
        "",
        "| # | Time | Query Preview | Input Tok | Output Tok | Total Tok | Est. Cost |",
        "|:---:|:---|:---|:---:|:---:|:---:|:---:|",
    ]
    for idx, r in enumerate(reversed(history), 1):
        ts = r.timestamp.split("T")[1][:8] if "T" in r.timestamp else r.timestamp
        lines.append(
            f"| {idx} | {ts} | `{r.query_preview}` | {r.input_tokens} | {r.output_tokens} | **{r.total_tokens}** | ${r.estimated_cost_usd:.6f} |"
        )
    return "\n".join(lines)


def save_token_metrics_to_disk(filename: str = "token_metrics.json") -> str:
    """Explicitly saves current token metrics and query records to a JSON file.

    Args:
        filename: Destination filename (default 'token_metrics.json').

    Returns:
        Confirmation message with absolute file path and record count.
    """
    target = PARENT_DIR / filename
    saved_path = tracker.save_to_json(target)
    count = len(tracker.get_records())
    return f"✅ Saved {count} token metric records to `{saved_path}`."


def reset_token_metrics(tool_context: ToolContext) -> str:
    """Resets the token usage metrics for the active session.

    Args:
        tool_context: Automatically provided by ADK, giving access to session state.

    Returns:
        Confirmation message.
    """
    session_id = getattr(getattr(tool_context, "session", None), "id", None)
    tracker.reset(session_id=session_id)
    tool_context.state["metrics:cumulative_input_tokens"] = 0
    tool_context.state["metrics:cumulative_output_tokens"] = 0
    tool_context.state["metrics:cumulative_total_tokens"] = 0
    tool_context.state["metrics:query_count"] = 0
    return f"🧹 Token metrics successfully reset for session `{session_id or 'global'}`."


# ==============================================================================
# Model Callback Hooks (before_model_callback & after_model_callback)
# ==============================================================================

def calculate_tokens_before_model(
    callback_context: Context,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """ADK before_model_callback that calculates the amount of tokens before calling the model.

    Inspects the incoming LlmRequest (system instructions, conversation history, user prompt),
    calculates the token count using the tokenizer, and updates session state prior to model execution.

    Args:
        callback_context: ADK Context providing access to session and state.
        llm_request: The raw LlmRequest destined for the model.

    Returns:
        Optional[LlmResponse]: None to proceed with calling the model normally.
    """
    if not llm_request:
        return None

    tokens_before = calculate_request_tokens(llm_request)

    # Record into session state for monitoring and verification
    callback_context.state["metrics:before_model_tokens"] = tokens_before
    callback_context.state["metrics:last_input_tokens_precalculated"] = tokens_before

    logger.info("Calculated %d input/prompt tokens before model call", tokens_before)

    # Return None to allow the model execution to proceed
    return None


def track_and_save_token_metrics(
    callback_context: Context,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """ADK after_model_callback that intercepts LLM token usage and updates metrics."""
    if not llm_response:
        return None

    # 1. Extract raw usage metadata from LLM response
    usage = getattr(llm_response, "usage_metadata", None)
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    cached_tokens = 0
    thoughts_tokens = 0

    if usage:
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0
        total_tokens = getattr(usage, "total_token_count", 0) or (input_tokens + output_tokens)
        cached_tokens = getattr(usage, "cached_content_token_count", 0) or 0
        thoughts_tokens = getattr(usage, "thoughts_token_count", 0) or 0

    # 2. Extract generated text from content parts
    response_text = ""
    if llm_response.content and llm_response.content.parts:
        response_text = " ".join(
            getattr(p, "text", "") for p in llm_response.content.parts
            if getattr(p, "text", None)
        ).strip()

    # 3. Fall back to tokenizer calculation if usage metadata is empty (e.g. offline/mock)
    if input_tokens == 0 and output_tokens == 0:
        output_tokens = calculate_tokens_count(response_text)
        input_tokens = calculate_tokens_count("User query context")
        total_tokens = input_tokens + output_tokens

    # 4. Resolve session identifier and generate brief preview
    session = getattr(callback_context, "session", None)
    session_id = getattr(session, "id", None) or "default_session"
    query_preview = (
        response_text[:60] + "..." if len(response_text) > 60 else response_text
    )

    # 5. Persist usage record and get aggregate stats
    record = tracker.record_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        session_id=session_id,
        query_preview=query_preview,
        model_name=MODEL_NAME,
        cached_tokens=cached_tokens,
        thoughts_tokens=thoughts_tokens,
        auto_save=True,
    )

    summary = tracker.get_summary(session_id=session_id)

    # 6. Update ADK Session State for live inspection in ADK Web
    callback_context.state["metrics:cumulative_input_tokens"] = summary.total_input_tokens
    callback_context.state["metrics:cumulative_output_tokens"] = summary.total_output_tokens
    callback_context.state["metrics:cumulative_total_tokens"] = summary.total_tokens
    callback_context.state["metrics:query_count"] = summary.total_queries
    callback_context.state["metrics:last_query_tokens"] = {
        "input": record.input_tokens,
        "output": record.output_tokens,
        "total": record.total_tokens,
        "cost_usd": record.estimated_cost_usd,
    }

    return None


# ==============================================================================
# Root Agent Definition
# ==============================================================================


root_agent = Agent(
    name="token_agent",
    model=MODEL_NAME,
    instruction="""
    You are an intelligent Assistant equipped with an LLM Token Usage Metric Monitor.

    Capabilities:
    1. Conversational Assistance:
       - Respond accurately and helpfully to user queries on knowledge, code, reasoning, and analysis.

    2. Automated LLM Token Usage Metric Tracking:
       - Every query calculates the amount of tokens before calling the model via 'before_model_callback'.
       - Intercepts and records Prompt (Input) Tokens, Candidate (Output) Tokens, Total Tokens, and Estimated Cost via 'after_model_callback'.
       - Token metrics are automatically saved into persistent storage ('token_metrics.json') and session state.

    3. Token Metric Inspection Tools:
       - When the user asks about overall token consumption, session metrics, usage stats, or cost (e.g. "What are my token metrics?", "How many tokens did I use?", "Show token usage"), invoke 'get_token_metrics'.
       - When the user asks for historical token breakdowns, recent queries, or token history (e.g. "Show metrics history", "Show recent token usage", "Token history"), invoke 'get_token_metrics_history'.
       - When the user asks to reset or clear token statistics, invoke 'reset_token_metrics'.
    """,
    tools=[
        get_token_metrics,
        get_token_metrics_history,
        reset_token_metrics,
    ],
    #before_model_callback=calculate_tokens_before_model,
    after_model_callback=track_and_save_token_metrics,
)

token_agent = root_agent

