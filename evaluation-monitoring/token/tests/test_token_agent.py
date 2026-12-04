"""Unit and Integration Tests for LLM Token Metrics Tracking ADK Agent."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from unittest.mock import MagicMock
import pytest

from metrics import (
    TokenTracker,
    TokenUsageRecord,
    TokenMetricsSummary,
    calculate_cost,
    estimate_tokens,
    calculate_tokens as calculate_tokens_func,
    calculate_request_tokens,
    tokenize_text,
    get_tokenizer,
    get_default_tracker,
)
from token_agent.agent import (
    root_agent,
    token_agent,
    calculate_tokens as calculate_tokens_tool,
    get_token_metrics,
    get_last_query_tokens,
    get_token_metrics_history,
    save_token_metrics_to_disk,
    reset_token_metrics,
    calculate_tokens_before_model,
    track_and_save_token_metrics,
)
from google.adk.agents.context import Context
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.genai import types


def test_cost_calculation():
    """Tests cost calculation for prompt and candidate tokens."""
    # 1M input ($0.075) + 1M output ($0.30) = $0.375
    cost = calculate_cost(1_000_000, 1_000_000)
    assert pytest.approx(cost, rel=1e-4) == 0.375

    # 1000 input, 500 output
    cost_small = calculate_cost(1000, 500)
    expected = (1000 / 1e6) * 0.075 + (500 / 1e6) * 0.30
    assert pytest.approx(cost_small, rel=1e-4) == expected


def test_estimate_tokens():
    """Tests tokenizer-based token calculation."""
    # Empty inputs
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    assert calculate_tokens_func("") == 0

    # Short texts
    assert estimate_tokens("hello") == 1
    assert calculate_tokens_func("hello world") == 2

    # Token IDs decoding check
    token_ids = tokenize_text("hello world")
    assert token_ids == [15339, 1917]
    assert len(token_ids) == 2

    # Repeating sequence compression in BPE
    long_text = "a" * 400
    assert calculate_tokens_func(long_text) == 50
    assert estimate_tokens(long_text) == 50

    # Tokenizer caching check
    tok1 = get_tokenizer("cl100k_base")
    tok2 = get_tokenizer("cl100k_base")
    assert tok1 is tok2


def test_token_tracker_records_and_summary():
    """Tests recording token usage and computing summary metrics."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    tracker = TokenTracker(persistence_path=tmp_path)
    tracker.reset()

    rec1 = tracker.record_usage(
        input_tokens=100,
        output_tokens=50,
        session_id="sess_1",
        query_preview="Query 1",
    )
    assert rec1.input_tokens == 100
    assert rec1.output_tokens == 50
    assert rec1.total_tokens == 150
    assert rec1.session_id == "sess_1"

    rec2 = tracker.record_usage(
        input_tokens=200,
        output_tokens=150,
        session_id="sess_1",
        query_preview="Query 2",
    )

    # Different session
    rec3 = tracker.record_usage(
        input_tokens=50,
        output_tokens=25,
        session_id="sess_2",
        query_preview="Query 3",
    )

    # Session 1 summary
    summary_s1 = tracker.get_summary(session_id="sess_1")
    assert summary_s1.total_queries == 2
    assert summary_s1.total_input_tokens == 300
    assert summary_s1.total_output_tokens == 200
    assert summary_s1.total_tokens == 500
    assert summary_s1.avg_total_tokens == 250.0

    # Global summary
    summary_global = tracker.get_summary()
    assert summary_global.total_queries == 3
    assert summary_global.total_input_tokens == 350
    assert summary_global.total_output_tokens == 225
    assert summary_global.total_tokens == 575

    # Report generation
    md = tracker.format_markdown_report(session_id="sess_1")
    assert "LLM Token Usage Metrics" in md
    assert "Total Queries Processed" in md

    # Persistence verification
    assert tmp_path.is_file()
    with open(tmp_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["records"]) == 3
    assert data["summary"]["total_tokens"] == 575

    tmp_path.unlink(missing_ok=True)


def test_token_tracker_reset():
    """Tests resetting token metrics."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    tracker = TokenTracker(persistence_path=tmp_path)
    tracker.record_usage(10, 20, session_id="s1")
    tracker.record_usage(30, 40, session_id="s2")

    tracker.reset(session_id="s1")
    assert len(tracker.get_records("s1")) == 0
    assert len(tracker.get_records("s2")) == 1

    tracker.reset()
    assert len(tracker.get_records()) == 0

    tmp_path.unlink(missing_ok=True)


def test_tools_execution():
    """Tests ADK tools return expected formatted output."""
    mock_tool_ctx = MagicMock(spec=ToolContext)
    mock_tool_ctx.session = MagicMock()
    mock_tool_ctx.session.id = "mock_session_42"
    mock_tool_ctx.state = {}

    tracker = get_default_tracker()
    tracker.record_usage(
        input_tokens=150,
        output_tokens=75,
        session_id="mock_session_42",
        query_preview="What is Python?",
    )

    metrics_res = get_token_metrics(mock_tool_ctx)
    assert "LLM Token Usage Metrics" in metrics_res
    assert "150" in metrics_res

    last_query_res = get_last_query_tokens(mock_tool_ctx)
    assert "Last Query Token Usage" in last_query_res
    assert "150" in last_query_res

    history_res = get_token_metrics_history(limit=5)
    assert "Recent" in history_res

    save_res = save_token_metrics_to_disk()
    assert "Saved" in save_res

    reset_res = reset_token_metrics(mock_tool_ctx)
    assert "reset" in reset_res.lower()
    assert mock_tool_ctx.state["metrics:cumulative_input_tokens"] == 0

    # Test calculate_tokens tool with tokenizer
    calc_res = calculate_tokens_tool("The quick brown fox jumps over the lazy dog.")
    assert "Tokenizer Token Count Report" in calc_res
    assert "Token Count" in calc_res
    assert "cl100k_base" in calc_res

    calc_empty = calculate_tokens_tool("")
    assert "empty" in calc_empty.lower()


def test_calculate_tokens_before_model_callback():
    """Tests before_model_callback calculates tokens from LlmRequest and updates session state."""
    mock_context = MagicMock(spec=Context)
    mock_context.session = MagicMock()
    mock_context.session.id = "before_cb_session"
    mock_context.state = {}

    # Mock LlmRequest with system instruction and content parts
    mock_request = MagicMock(spec=LlmRequest)
    mock_config = MagicMock()
    mock_config.system_instruction = "You are a helpful mathematical assistant."
    mock_request.config = mock_config

    mock_part = MagicMock()
    mock_part.text = "Calculate 15 * 4."
    mock_part.function_call = None
    mock_part.function_response = None
    mock_content = MagicMock()
    mock_content.parts = [mock_part]
    mock_request.contents = [mock_content]

    # Directly verify calculate_request_tokens
    req_tokens = calculate_request_tokens(mock_request)
    assert req_tokens > 0

    # Execute callback before model
    result = calculate_tokens_before_model(mock_context, mock_request)
    assert result is None  # Must return None to allow model execution

    # Verify state was populated
    assert "metrics:before_model_tokens" in mock_context.state
    assert mock_context.state["metrics:before_model_tokens"] == req_tokens
    assert mock_context.state["metrics:last_input_tokens_precalculated"] == req_tokens


def test_track_and_save_token_metrics_callback():
    """Tests after_model_callback updates session state and tracker."""
    mock_context = MagicMock(spec=Context)
    mock_context.session = MagicMock()
    mock_context.session.id = "cb_session_1"
    mock_context.state = {}

    # Mock LlmResponse with usage_metadata
    mock_usage = MagicMock()
    mock_usage.prompt_token_count = 80
    mock_usage.candidates_token_count = 40
    mock_usage.total_token_count = 120
    mock_usage.cached_content_token_count = 0
    mock_usage.thoughts_token_count = 0

    mock_part = MagicMock()
    mock_part.text = "This is a mock LLM answer."
    mock_content = MagicMock()
    mock_content.parts = [mock_part]

    mock_response = MagicMock(spec=LlmResponse)
    mock_response.usage_metadata = mock_usage
    mock_response.content = mock_content

    result = track_and_save_token_metrics(mock_context, mock_response)
    assert result is None  # Pass-through

    assert mock_context.state["metrics:cumulative_input_tokens"] >= 80
    assert mock_context.state["metrics:cumulative_output_tokens"] >= 40
    assert mock_context.state["metrics:cumulative_total_tokens"] >= 120
    assert mock_context.state["metrics:query_count"] >= 1
    assert mock_context.state["metrics:last_query_tokens"]["input"] == 80


def test_agent_structure():
    """Verifies agent attributes and tools list."""
    assert root_agent.name == "token_agent"
    assert len(root_agent.tools) == 3
    tool_names = [t.__name__ for t in root_agent.tools]
    assert tool_names == [
        "get_token_metrics",
        "get_token_metrics_history",
        "reset_token_metrics",
    ]
    assert root_agent.before_model_callback is not None
    assert root_agent.before_model_callback == calculate_tokens_before_model
    assert root_agent.after_model_callback is not None
    assert root_agent.after_model_callback == track_and_save_token_metrics


@pytest.mark.asyncio
async def test_live_runner_token_tracking():
    """Integration test running token_agent via ADK Runner and verifying token metrics."""
    import os
    if not os.getenv("GOOGLE_API_KEY"):
        pytest.skip("GOOGLE_API_KEY not configured")

    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="token_agent",
        user_id="test_user",
        session_id="runner_test_sess",
    )

    runner = Runner(
        agent=root_agent,
        session_service=session_service,
        app_name="token_agent",
    )

    content = types.Content(
        role="user",
        parts=[types.Part(text="What is 10 + 25? Reply with just the number.")],
    )

    events = []
    async for event in runner.run_async(
        user_id="test_user",
        session_id="runner_test_sess",
        new_message=content,
    ):
        events.append(event)

    updated_session = await session_service.get_session(
        app_name="token_agent",
        user_id="test_user",
        session_id="runner_test_sess",
    )

    assert updated_session is not None
    assert updated_session.state.get("metrics:before_model_tokens", 0) > 0
    assert updated_session.state.get("metrics:cumulative_input_tokens", 0) > 0
    assert updated_session.state.get("metrics:cumulative_output_tokens", 0) > 0
    assert updated_session.state.get("metrics:cumulative_total_tokens", 0) > 0
    assert updated_session.state.get("metrics:query_count", 0) >= 1

