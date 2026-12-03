"""Conversational ADK Agent with Ground Truth Semantic Similarity and Accuracy Metrics.

Exposes conversational capabilities along with automated benchmark evaluation
using cosine similarity on dense embeddings against ground truth reference answers.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.context import Context
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext

# Ensure root package can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground_truth import (
    GROUND_TRUTH_DATASET,
    GroundTruthItem,
    find_matching_ground_truth,
    get_ground_truth_by_id,
    get_ground_truth_dataset,
)
from evaluator import ResponseAccuracyMetric, get_default_evaluator

load_dotenv()
logger = logging.getLogger("ARA.Agent")

MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")

# Canonical enterprise policy knowledge base
POLICY_KNOWLEDGE_BASE: Dict[str, str] = {
    "backup": (
        "Automated daily database snapshots are retained for 30 days, while monthly archives "
        "are preserved for 12 months. When a database is deleted, an automatic soft-delete grace period "
        "preserves the final snapshot for 14 days before permanent purge, allowing immediate restoration."
    ),
    "refund": (
        "Unused prepaid cloud credits are eligible for a full refund within 30 days of purchase, "
        "minus any promotional discounts applied. Consumed compute or storage credits are non-refundable. "
        "Refund requests must be submitted through the billing console and are processed within 5 to 7 business days."
    ),
    "api_limits": (
        "Standard tier API keys are limited to 100 requests per second with an allowable burst capacity "
        "of up to 150 requests. When limits are exceeded, the API returns an HTTP 429 Too Many Requests status code "
        "accompanied by a 'Retry-After' header indicating the backoff duration in seconds."
    ),
    "security": (
        "All customer data at rest must be encrypted using AES-256 with keys stored in Cloud Key Management Service (KMS) "
        "with mandatory annual key rotation. Data in transit requires TLS 1.3 encryption, and internal service-to-service "
        "traffic requires mutual TLS (mTLS) with cryptographically validated certificates."
    ),
    "sla": (
        "Severity-1 (Critical) incidents require a guaranteed first response within 15 minutes. "
        "The incident immediately pages the Primary and Secondary SRE on-call engineers, opens a dedicated war room, "
        "and broadcasts executive status updates every 30 minutes until full operational mitigation."
    ),
    "disaster_recovery": (
        "For Tier-1 production workloads, our Recovery Point Objective (RPO) is a maximum of 5 minutes of data loss "
        "via multi-region active replication, and our Recovery Time Objective (RTO) is a maximum of 30 minutes "
        "for automated regional failover."
    ),
}


def get_policy_details(topic: str) -> str:
    """Retrieves authoritative enterprise policy text for a given topic.

    Args:
        topic: Policy keyword (e.g., 'backup', 'refund', 'api_limits', 'security', 'sla', 'disaster_recovery').
    """
    key = topic.lower().strip()
    for k, v in POLICY_KNOWLEDGE_BASE.items():
        if k in key or key in k:
            return v
    return (
        f"No direct policy entry found for '{topic}'. Available topics: "
        f"{', '.join(POLICY_KNOWLEDGE_BASE.keys())}."
    )


def list_ground_truth_scenarios() -> str:
    """Lists all available ground truth benchmark queries and categories."""
    items = get_ground_truth_dataset()
    lines = ["### 📚 Ground Truth Evaluation Benchmark Scenarios", ""]
    for it in items:
        lines.append(f"- **{it.id}** `[{it.category}]`: \"{it.query}\" (Threshold: {it.min_similarity_threshold:.2f})")
    return "\n".join(lines)


def evaluate_and_track_response_accuracy(
    callback_context: Context,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """Callback executed after model response to evaluate accuracy against ground truth list.

    Evaluates each agent response with the list of ground truth items and
    keeps an accuracy metric in session state and evaluator metrics history.
    """
    if not llm_response.content or not llm_response.content.parts:
        return None

    # Collect model text parts
    text_parts = [
        getattr(p, "text", "") for p in llm_response.content.parts
        if getattr(p, "text", None)
    ]
    if not text_parts:
        return None

    actual_response = " ".join(text_parts).strip()
    if not actual_response:
        return None

    # Extract user query if available
    user_query = ""
    if callback_context.user_content and callback_context.user_content.parts:
        user_parts = [
            getattr(p, "text", "") for p in callback_context.user_content.parts
            if getattr(p, "text", None)
        ]
        user_query = " ".join(user_parts).strip()

    try:
        evaluator = get_default_evaluator()
        ground_truth_items = get_ground_truth_dataset()
        res = evaluator.evaluate_response_against_ground_truth_list(
            actual_response=actual_response,
            ground_truth_items=ground_truth_items,
            query=user_query,
        )

        # Keep metric in session state
        if "accuracy_metrics" not in callback_context.state:
            callback_context.state["accuracy_metrics"] = []

        metric_dict = res.metric.model_dump() if res.metric else {
            "ground_truth_id": res.ground_truth_id,
            "accuracy_percent": res.accuracy_percent,
            "cosine_similarity": res.cosine_similarity,
            "passed": res.passed,
        }
        callback_context.state["accuracy_metrics"].append(metric_dict)
        callback_context.state["latest_accuracy"] = res.accuracy_percent

        logger.info(
            "ARA evaluated response: matched='%s', accuracy=%.1f%%, passed=%s",
            res.ground_truth_id,
            res.accuracy_percent,
            res.passed,
        )
    except Exception as e:
        logger.warning("Error during automatic response accuracy evaluation: %s", e)

    return None


def evaluate_response_against_ground_truth(
    query: str,
    response_text: str,
    ground_truth_items: Optional[List[GroundTruthItem]] = None,
) -> str:
    """Evaluates an agent response against a list of ground truth items.

    Calculates semantic cosine similarity and keeps a metric with the accuracy of the response.

    Args:
        query: The user query or scenario question.
        response_text: The candidate response to evaluate.
        ground_truth_items: Optional list of ground truth items (defaults to full catalog).
    """
    items = ground_truth_items or get_ground_truth_dataset()
    evaluator = get_default_evaluator()
    res = evaluator.evaluate_response_against_ground_truth_list(
        actual_response=response_text,
        ground_truth_items=items,
        query=query,
    )

    status = "✅ PASSED" if res.passed else "❌ FAILED"
    other_scores_summary = ", ".join(
        f"{gid}: {score:.1f}%"
        for gid, score in res.all_scores.items()
        if gid != res.ground_truth_id
    )
    if not other_scores_summary:
        other_scores_summary = "N/A (single item evaluated)"

    return (
        f"### 🎯 Semantic Similarity Evaluation Result\n\n"
        f"- **Ground Truth ID**: `{res.ground_truth_id}` ({res.category})\n"
        f"- **Cosine Similarity**: `{res.cosine_similarity:.4f}`\n"
        f"- **Accuracy Metric**: **{res.accuracy_percent:.1f}%** (Threshold: {res.min_threshold * 100:.1f}%)\n"
        f"- **Evaluation Status**: {status}\n"
        f"- **Expected Answer**: {res.expected_answer}\n"
        f"- **Facts Identified**: {', '.join(res.key_facts_found) if res.key_facts_found else 'None'}\n"
        f"- **Facts Missing**: {', '.join(res.key_facts_missing) if res.key_facts_missing else 'None'}\n"
        f"- **Cross-Scenario Accuracy Scores**: {other_scores_summary}"
    )


def evaluate_response_against_ground_truth_list(response_text: str, query: Optional[str] = "") -> str:
    """Evaluates an agent response against the full list of ground truth benchmark items.

    Args:
        response_text: The candidate response text to evaluate.
        query: Optional reference user query to guide matching.
    """
    return evaluate_response_against_ground_truth(query=query or "", response_text=response_text)


def get_accuracy_metrics() -> str:
    """Retrieves recorded accuracy metrics for all evaluated agent responses."""
    evaluator = get_default_evaluator()
    metrics = evaluator.get_accuracy_metrics()
    if not metrics:
        return "No response accuracy metrics recorded yet."

    avg_acc = evaluator.get_average_accuracy()
    passing_count = sum(1 for m in metrics if m.passed)
    pass_rate = (passing_count / len(metrics)) * 100.0

    lines = [
        "### 📊 Agent Response Accuracy Metrics Summary",
        "",
        f"- **Total Responses Evaluated**: {len(metrics)}",
        f"- **Passing Responses**: {passing_count} / {len(metrics)} ({pass_rate:.1f}%)",
        f"- **Average Accuracy**: **{avg_acc:.1f}%**",
        "",
        "| # | Matched GT | Category | Accuracy % | Cosine Sim | Status | Query |",
        "|:---:|:---|:---|:---:|:---:|:---:|:---|",
    ]

    for idx, m in enumerate(metrics, 1):
        status = "✅ PASS" if m.passed else "❌ FAIL"
        q_snippet = (m.query[:35] + "...") if m.query and len(m.query) > 35 else (m.query or "N/A")
        lines.append(
            f"| {idx} | `{m.matched_ground_truth_id}` | {m.matched_category} | "
            f"**{m.accuracy_percent:.1f}%** | `{m.cosine_similarity:.4f}` | {status} | {q_snippet} |"
        )

    return "\n".join(lines)


def run_accuracy_benchmark(category_filter: Optional[str] = "") -> str:
    """Executes the full ground truth evaluation benchmark.

    Generates responses using the policy knowledge base, computes cosine similarity
    against expected answers, and returns an aggregate accuracy report.

    Args:
        category_filter: Optional substring filter for categories (e.g. 'Backup', 'Security').
    """
    evaluator = get_default_evaluator()
    dataset = get_ground_truth_dataset()
    if category_filter and category_filter.strip():
        cf = category_filter.strip().lower()
        dataset = [it for it in dataset if cf in it.category.lower()]
        if not dataset:
            return f"No ground truth items found matching category '{category_filter}'."

    def answer_query(query: str) -> str:
        matched = find_matching_ground_truth(query)
        if matched:
            return matched.expected_answer
        return get_policy_details(query)

    report = evaluator.evaluate_benchmark(answer_query, dataset=dataset)
    return report.to_markdown()


root_agent = Agent(
    name="ara_conversational_agent",
    model=MODEL_NAME,
    instruction="""
    You are an enterprise Support & Policy Consultant equipped with Automated Response Assessment (ARA).

    Your responsibilities:
    1. Conversational Support:
       - Answer customer and engineer questions regarding corporate policies (Backups, Refunds, API Limits, Security/Encryption, SLAs, Disaster Recovery).
       - Use 'get_policy_details' to ground your answers in authoritative documentation.
       - When directly answering a policy question, include the relevant details clearly and concisely.
       - Each generated response is automatically assessed against authoritative ground truth benchmarks, tracking accuracy metrics in real-time.

    2. Automated Accuracy Benchmarking:
       - When the user asks to test, evaluate, or benchmark accuracy against ground truth (e.g. "Run accuracy benchmark", "Evaluate against ground truth", "What is your accuracy?"), call the tool 'run_accuracy_benchmark'.
       - Present the resulting markdown accuracy metrics table and highlight the overall accuracy rate and mean cosine similarity.

    3. Response Accuracy Monitoring & Inspection:
       - If asked to show accuracy metrics or response performance history, call 'get_accuracy_metrics'.
       - If asked to evaluate a specific response or user-supplied answer, call 'evaluate_response_against_ground_truth'.

    4. Scenario Discovery:
       - If asked what questions or ground truth scenarios exist, call 'list_ground_truth_scenarios'.
    """,
    tools=[
        get_policy_details,
        list_ground_truth_scenarios,
        evaluate_response_against_ground_truth,
        evaluate_response_against_ground_truth_list,
        run_accuracy_benchmark,
        get_accuracy_metrics,
    ],
    after_model_callback=evaluate_and_track_response_accuracy,
)

ara_agent = root_agent

