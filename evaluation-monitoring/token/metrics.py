"""LLM Token Usage Metrics and Persistence Tracker for Google ADK Agents.

Tracks prompt (input) tokens, candidate (output) tokens, total token counts,
and estimated processing costs across conversational turns, persisting metrics
to disk and session state for monitoring in ADK Web.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Union
import uuid

from pydantic import BaseModel, Field
import tiktoken

logger = logging.getLogger("TokenMetrics.Tracker")

# ==============================================================================
# Pricing & Tokenizer Constants
# ==============================================================================

# Approximate Gemini 2.5 Flash Pricing (per 1,000,000 tokens)
# Input: $0.075 / 1M tokens, Output: $0.30 / 1M tokens
DEFAULT_INPUT_COST_PER_MILLION: float = 0.075
DEFAULT_OUTPUT_COST_PER_MILLION: float = 0.30
DEFAULT_ENCODING: str = "cl100k_base"
DEFAULT_MODEL: str = "gemini-2.5-flash"

# Global tokenizer cache for high-performance encoding lookups
_TOKENIZER_CACHE: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


# ==============================================================================
# Tokenizer & Cost Calculation Helpers
# ==============================================================================

def get_tokenizer(model_or_encoding: str = DEFAULT_ENCODING) -> Any:
    """Retrieves or creates a cached tokenizer for the specified model or encoding name.

    Supports BPE tokenizers via tiktoken (e.g., 'cl100k_base', 'o200k_base', 'p50k_base',
    or model names). Falls back to 'cl100k_base' if the model name does not map directly.
    """
    with _CACHE_LOCK:
        if model_or_encoding in _TOKENIZER_CACHE:
            return _TOKENIZER_CACHE[model_or_encoding]

        try:
            tokenizer = tiktoken.encoding_for_model(model_or_encoding)
        except (KeyError, ValueError):
            try:
                tokenizer = tiktoken.get_encoding(model_or_encoding)
            except (KeyError, ValueError):
                tokenizer = tiktoken.get_encoding(DEFAULT_ENCODING)

        _TOKENIZER_CACHE[model_or_encoding] = tokenizer
        return tokenizer


def tokenize_text(text: str, model_or_encoding: str = DEFAULT_ENCODING) -> List[int]:
    """Tokenizes input text into a list of token IDs using the tokenizer.

    Args:
        text: Input string to tokenize.
        model_or_encoding: Tokenizer encoding name or model identifier (default: 'cl100k_base').

    Returns:
        List of integer token IDs. Returns empty list for empty/whitespace input.
    """
    if not text or not text.strip():
        return []
    tokenizer = get_tokenizer(model_or_encoding)
    return tokenizer.encode(text.strip())


def calculate_tokens(text: str, model_or_encoding: str = DEFAULT_ENCODING) -> int:
    """Calculates the exact number of tokens in the given text using the tokenizer.

    Args:
        text: Input string to tokenize.
        model_or_encoding: Tokenizer encoding name or model identifier (default: 'cl100k_base').

    Returns:
        Exact token count integer. Falls back to length heuristic if encoding encounters an error.
    """
    if not text or not text.strip():
        return 0
    clean = text.strip()
    try:
        tokenizer = get_tokenizer(model_or_encoding)
        return len(tokenizer.encode(clean))
    except Exception as err:
        logger.warning("Tokenizer encoding error, falling back to heuristic: %s", err)
        return max(1, int(len(clean) / 4))


def count_tokens_with_gemini(
    text: str,
    client: Optional[Any] = None,
    model: str = DEFAULT_MODEL,
) -> Optional[int]:
    """Calculates tokens using the Google GenAI API count_tokens endpoint if connected.

    Returns token count integer, or None if client/API key is unavailable or fails.
    """
    if not text or not text.strip():
        return 0
    try:
        if client is None:
            import os
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                return None
            client = genai.Client(api_key=api_key)
        resp = client.models.count_tokens(model=model, contents=text)
        return getattr(resp, "total_tokens", None)
    except Exception as err:
        logger.debug("Google GenAI count_tokens call skipped or failed: %s", err)
        return None


def estimate_tokens(text: str, model_or_encoding: str = DEFAULT_ENCODING) -> int:
    """Calculates token count using the tokenizer (with heuristic fallback)."""
    return calculate_tokens(text, model_or_encoding=model_or_encoding)


def calculate_request_tokens(
    llm_request: Any,
    model_or_encoding: str = DEFAULT_ENCODING,
) -> int:
    """Calculates the amount of tokens in an LlmRequest before calling the model.

    Extracts text from llm_request contents, system instructions, and function calls,
    and computes the exact token count using the tokenizer.

    Args:
        llm_request: An LlmRequest instance or object with contents and config.
        model_or_encoding: Tokenizer encoding name (default: 'cl100k_base').

    Returns:
        Exact token count integer for the request.
    """
    if not llm_request:
        return 0

    text_parts: List[str] = []

    # 1. System instructions from config
    config = getattr(llm_request, "config", None)
    if config:
        si = getattr(config, "system_instruction", None)
        if isinstance(si, str) and si.strip():
            text_parts.append(si.strip())
        elif hasattr(si, "parts") and si.parts:
            for p in si.parts:
                t = getattr(p, "text", None)
                if t and t.strip():
                    text_parts.append(t.strip())
        elif isinstance(si, list):
            for item in si:
                if isinstance(item, str) and item.strip():
                    text_parts.append(item.strip())
                elif hasattr(item, "text") and item.text:
                    text_parts.append(item.text.strip())

    # 2. Conversational contents and parts
    contents = getattr(llm_request, "contents", None)
    if contents:
        for c in contents:
            parts = getattr(c, "parts", None)
            if parts:
                for p in parts:
                    t = getattr(p, "text", None)
                    if t and t.strip():
                        text_parts.append(t.strip())
                    elif getattr(p, "function_call", None):
                        fc = p.function_call
                        fc_name = getattr(fc, "name", "") or ""
                        fc_args = getattr(fc, "args", "") or ""
                        text_parts.append(f"{fc_name} {fc_args}".strip())
                    elif getattr(p, "function_response", None):
                        fr = p.function_response
                        fr_name = getattr(fr, "name", "") or ""
                        fr_resp = getattr(fr, "response", "") or ""
                        text_parts.append(f"{fr_name} {fr_resp}".strip())

    aggregated_text = "\n".join(text_parts).strip()
    if not aggregated_text:
        return 0

    return calculate_tokens(aggregated_text, model_or_encoding=model_or_encoding)


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    input_rate_per_million: float = DEFAULT_INPUT_COST_PER_MILLION,
    output_rate_per_million: float = DEFAULT_OUTPUT_COST_PER_MILLION,
) -> float:
    """Calculates estimated LLM processing cost in USD."""
    prompt_cost = (input_tokens / 1_000_000.0) * input_rate_per_million
    completion_cost = (output_tokens / 1_000_000.0) * output_rate_per_million
    return round(prompt_cost + completion_cost, 8)




class TokenUsageRecord(BaseModel):
    """Represents token usage for a single query / LLM invocation."""

    record_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    session_id: Optional[str] = None
    query_preview: str = ""
    model_name: str = "gemini-2.5-flash"
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    thoughts_tokens: int = 0
    estimated_cost_usd: float = 0.0


class TokenMetricsSummary(BaseModel):
    """Aggregate token metrics summary across multiple queries."""

    total_queries: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    avg_input_tokens: float = 0.0
    avg_output_tokens: float = 0.0
    avg_total_tokens: float = 0.0
    total_estimated_cost_usd: float = 0.0
    last_record: Optional[TokenUsageRecord] = None


class TokenTracker:
    """Thread-safe in-memory and persistent tracker for LLM token metrics."""

    def __init__(self, persistence_path: Optional[Union[str, Path]] = None):
        self._lock = threading.Lock()
        self._records: List[TokenUsageRecord] = []
        self._persistence_path = (
            Path(persistence_path).resolve()
            if persistence_path
            else Path("token_metrics.json").resolve()
        )

    @property
    def persistence_path(self) -> Path:
        return self._persistence_path

    @persistence_path.setter
    def persistence_path(self, path: Union[str, Path]) -> None:
        self._persistence_path = Path(path).resolve()

    def record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        total_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
        query_preview: str = "",
        model_name: str = "gemini-2.5-flash",
        cached_tokens: int = 0,
        thoughts_tokens: int = 0,
        auto_save: bool = True,
    ) -> TokenUsageRecord:
        """Records a token usage event and updates persistent metrics."""
        computed_total = (
            total_tokens
            if total_tokens is not None and total_tokens > 0
            else (input_tokens + output_tokens)
        )
        cost = calculate_cost(input_tokens, output_tokens)

        preview = query_preview.strip().replace("\n", " ")
        if len(preview) > 80:
            preview = preview[:77] + "..."

        record = TokenUsageRecord(
            session_id=session_id,
            query_preview=preview,
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=computed_total,
            cached_tokens=cached_tokens,
            thoughts_tokens=thoughts_tokens,
            estimated_cost_usd=cost,
        )

        with self._lock:
            self._records.append(record)

        if auto_save:
            try:
                self.save_to_json(self._persistence_path)
            except Exception as e:
                logger.warning("Failed to auto-save token metrics: %s", e)

        return record

    def get_records(self, session_id: Optional[str] = None) -> List[TokenUsageRecord]:
        """Returns records, optionally filtered by session ID."""
        with self._lock:
            if session_id:
                return [r for r in self._records if r.session_id == session_id]
            return list(self._records)

    def get_summary(self, session_id: Optional[str] = None) -> TokenMetricsSummary:
        """Computes aggregate token usage summary."""
        records = self.get_records(session_id=session_id)
        if not records:
            return TokenMetricsSummary()

        total_queries = len(records)
        total_input = sum(r.input_tokens for r in records)
        total_output = sum(r.output_tokens for r in records)
        total_toks = sum(r.total_tokens for r in records)
        total_cost = round(sum(r.estimated_cost_usd for r in records), 8)

        return TokenMetricsSummary(
            total_queries=total_queries,
            total_input_tokens=total_input,
            total_output_tokens=total_output,
            total_tokens=total_toks,
            avg_input_tokens=round(total_input / total_queries, 2),
            avg_output_tokens=round(total_output / total_queries, 2),
            avg_total_tokens=round(total_toks / total_queries, 2),
            total_estimated_cost_usd=total_cost,
            last_record=records[-1],
        )

    def get_history(
        self, session_id: Optional[str] = None, limit: int = 10
    ) -> List[TokenUsageRecord]:
        """Returns the most recent token usage records."""
        records = self.get_records(session_id=session_id)
        return records[-limit:]

    def save_to_json(self, filepath: Optional[Union[str, Path]] = None) -> str:
        """Serializes token records and aggregate metrics into a formatted JSON file."""
        target_path = Path(filepath).resolve() if filepath else self._persistence_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        summary = self.get_summary()
        records = self.get_records()

        payload = {
            "metadata": {
                "tracker_version": "1.0.0",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "file_path": str(target_path),
            },
            "summary": summary.model_dump(),
            "records": [r.model_dump() for r in records],
        }

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return str(target_path)

    def load_from_json(self, filepath: Optional[Union[str, Path]] = None) -> int:
        """Loads token records from an existing JSON file, returning count loaded."""
        source_path = Path(filepath).resolve() if filepath else self._persistence_path
        if not source_path.is_file():
            return 0

        with open(source_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        raw_records = data.get("records", [])
        loaded_records = [TokenUsageRecord.model_validate(r) for r in raw_records]

        with self._lock:
            self._records = loaded_records

        return len(loaded_records)



    def reset(self, session_id: Optional[str] = None) -> None:
        """Clears stored records (for specific session or all)."""
        with self._lock:
            if session_id:
                self._records = [r for r in self._records if r.session_id != session_id]
            else:
                self._records.clear()

        try:
            self.save_to_json(self._persistence_path)
        except Exception:
            pass

    def format_markdown_report(self, session_id: Optional[str] = None) -> str:
        """Formats current token metrics as an informative Markdown report."""
        summary = self.get_summary(session_id=session_id)
        recent = self.get_history(session_id=session_id, limit=8)

        scope_title = (
            f"Session `{session_id}`" if session_id else "All Sessions (Global)"
        )

        lines = [
            f"### 📊 LLM Token Usage Metrics ({scope_title})",
            "",
            f"- **Total Queries Processed**: {summary.total_queries}",
            f"- **Total Input Tokens (Prompt)**: **{summary.total_input_tokens:,}**",
            f"- **Total Output Tokens (Candidate)**: **{summary.total_output_tokens:,}**",
            f"- **Total Cumulative Tokens**: **{summary.total_tokens:,}**",
            f"- **Avg Tokens / Query**: {summary.avg_total_tokens:.1f} (Input: {summary.avg_input_tokens:.1f} | Output: {summary.avg_output_tokens:.1f})",
            f"- **Estimated Total Cost**: **${summary.total_estimated_cost_usd:.6f} USD**",
            f"- **Metrics File**: `{self._persistence_path.name}`",
            "",
        ]

        if recent:
            lines.extend(
                [
                    "#### 🕒 Recent Invocations Breakdown",
                    "",
                    "| # | Time (UTC) | Query Preview | Input Tok | Output Tok | Total Tok | Est. Cost |",
                    "|:---:|:---|:---|:---:|:---:|:---:|:---:|",
                ]
            )
            for idx, r in enumerate(reversed(recent), 1):
                ts = r.timestamp.split("T")[1][:8] if "T" in r.timestamp else r.timestamp
                query_disp = r.query_preview if r.query_preview else "(No text)"
                lines.append(
                    f"| {idx} | {ts} | `{query_disp}` | {r.input_tokens} | {r.output_tokens} | **{r.total_tokens}** | ${r.estimated_cost_usd:.6f} |"
                )
        else:
            lines.append("_No queries recorded yet in this session._")

        return "\n".join(lines)


# Default shared tracker instance
_default_tracker: Optional[TokenTracker] = None
_tracker_lock = threading.Lock()


def get_default_tracker(persistence_path: Optional[Union[str, Path]] = None) -> TokenTracker:
    """Returns the singleton TokenTracker instance."""
    global _default_tracker
    with _tracker_lock:
        if _default_tracker is None:
            default_path = (
                persistence_path
                or Path(__file__).resolve().parent / "token_metrics.json"
            )
            _default_tracker = TokenTracker(persistence_path=default_path)
            if Path(default_path).is_file():
                try:
                    _default_tracker.load_from_json(default_path)
                except Exception:
                    pass
        elif persistence_path:
            _default_tracker.persistence_path = persistence_path
        return _default_tracker

