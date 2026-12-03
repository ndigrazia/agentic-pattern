"""Unit and Integration Tests for ARA Conversational Agent and Semantic Evaluator."""

import math
import pytest
from ground_truth import (
    GroundTruthItem,
    get_ground_truth_dataset,
    get_ground_truth_by_id,
    find_matching_ground_truth,
)
from evaluator import (
    cosine_similarity,
    SemanticEvaluator,
    EvaluationResult,
    BenchmarkReport,
    ResponseAccuracyMetric,
    get_default_evaluator,
)
from ara_agent.agent import (
    root_agent,
    get_policy_details,
    list_ground_truth_scenarios,
    evaluate_response_against_ground_truth,
    evaluate_response_against_ground_truth_list,
    run_accuracy_benchmark,
    get_accuracy_metrics,
    evaluate_and_track_response_accuracy,
)
from unittest.mock import MagicMock
from google.adk.agents.context import Context
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def test_cosine_similarity_math():
    """Tests exact mathematical properties of cosine similarity."""
    v1 = [1.0, 2.0, 3.0]
    assert math.isclose(cosine_similarity(v1, v1), 1.0, rel_tol=1e-5)

    v_orth1 = [1.0, 0.0]
    v_orth2 = [0.0, 1.0]
    assert math.isclose(cosine_similarity(v_orth1, v_orth2), 0.0, abs_tol=1e-5)

    v2 = [2.0, 4.0, 6.0]
    assert math.isclose(cosine_similarity(v1, v2), 1.0, rel_tol=1e-5)

    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0


def test_ground_truth_dataset_structure():
    """Verifies that the ground truth catalog meets all requirements."""
    dataset = get_ground_truth_dataset()
    assert len(dataset) >= 6

    ids = [item.id for item in dataset]
    assert len(ids) == len(set(ids)), "Ground truth IDs must be unique"

    for item in dataset:
        assert item.id.startswith("GT-")
        assert len(item.category) > 0
        assert len(item.query) > 0
        assert len(item.expected_answer) > 0
        assert len(item.key_facts) >= 1
        assert 0.0 < item.min_similarity_threshold <= 1.0


def test_ground_truth_lookup_and_heuristics():
    """Tests ID lookup and query keyword matching."""
    gt1 = get_ground_truth_by_id("GT-001")
    assert gt1 is not None
    assert gt1.category == "Backup & Retention"

    assert get_ground_truth_by_id("NONEXISTENT") is None

    match_backup = find_matching_ground_truth("How long do we keep database snapshot backups?")
    assert match_backup is not None
    assert match_backup.id == "GT-001"

    match_refund = find_matching_ground_truth("Can I get a refund for unused cloud credits?")
    assert match_refund is not None


def test_evaluator_single_evaluation():
    """Verifies evaluation of individual responses against ground truth."""
    evaluator = SemanticEvaluator()
    gt = get_ground_truth_by_id("GT-001")
    assert gt is not None

    # Exact ground truth response
    res_exact = evaluator.evaluate_single(gt.expected_answer, gt)
    assert res_exact.ground_truth_id == "GT-001"
    assert res_exact.cosine_similarity >= 0.99
    assert res_exact.accuracy_percent >= 99.0
    assert res_exact.passed is True
    assert len(res_exact.key_facts_found) >= 1

    # Completely unrelated response should fail threshold
    unrelated = "Our restaurant serves authentic pizza and pasta in downtown Manhattan."
    res_unrelated = evaluator.evaluate_single(unrelated, gt)
    assert res_unrelated.cosine_similarity < 0.70
    assert res_unrelated.passed is False


def test_evaluator_benchmark_report():
    """Tests aggregate benchmark evaluation and markdown reporting."""
    evaluator = SemanticEvaluator()
    dataset = get_ground_truth_dataset()

    def mock_predict(query: str) -> str:
        matched = find_matching_ground_truth(query)
        return matched.expected_answer if matched else "No answer"

    report = evaluator.evaluate_benchmark(mock_predict, dataset=dataset)
    assert isinstance(report, BenchmarkReport)
    assert report.total_evaluated == len(dataset)
    assert report.passed_count == len(dataset)
    assert report.failed_count == 0
    assert report.benchmark_accuracy_rate == 100.0
    assert report.mean_cosine_similarity >= 0.95
    assert len(report.category_accuracies) >= 5

    md = report.to_markdown()
    assert "ARA Agent Accuracy Benchmark Report" in md
    assert "Summary Metrics" in md
    assert "Overall Benchmark Accuracy Rate" in md
    assert "GT-001" in md


def test_agent_tools_execution():
    """Tests all agent tool functions directly."""
    # 1. Policy details tool
    backup_policy = get_policy_details("backup")
    assert "30 days" in backup_policy
    assert "14 days" in backup_policy

    unknown_policy = get_policy_details("quantum_teleportation")
    assert "No direct policy entry found" in unknown_policy

    # 2. List ground truth scenarios tool
    scenarios = list_ground_truth_scenarios()
    assert "GT-001" in scenarios
    assert "GT-006" in scenarios

    # 3. Evaluate response tool
    gt = get_ground_truth_by_id("GT-002")
    eval_text = evaluate_response_against_ground_truth(
        query=gt.query,
        response_text=gt.expected_answer
    )
    assert "🎯 Semantic Similarity Evaluation Result" in eval_text
    assert "GT-002" in eval_text
    assert "✅ PASSED" in eval_text

    # 4. Run accuracy benchmark tool
    bench_md = run_accuracy_benchmark(category_filter="Backup")
    assert "Backup & Retention" in bench_md
    assert "Total Scenarios Evaluated" in bench_md


def test_root_agent_structure():
    """Verifies ADK agent configuration and tool registration."""
    assert root_agent.name == "ara_conversational_agent"
    tool_names = [t.__name__ if hasattr(t, "__name__") else str(t) for t in root_agent.tools]
    assert "get_policy_details" in tool_names
    assert "list_ground_truth_scenarios" in tool_names
    assert "evaluate_response_against_ground_truth" in tool_names
    assert "run_accuracy_benchmark" in tool_names

    assert "evaluate_response_against_ground_truth_list" in tool_names
    assert "get_accuracy_metrics" in tool_names
    assert root_agent.after_model_callback is not None


def test_evaluate_response_against_ground_truth_list():
    """Tests evaluating an agent response against a list of ground truth items."""
    evaluator = SemanticEvaluator()
    dataset = get_ground_truth_dataset()
    evaluator.clear_metrics()

    # Response corresponding to GT-001 (Backup)
    response_gt1 = (
        "Automated daily database snapshots are retained for 30 days, while monthly archives "
        "are preserved for 12 months. Soft-delete grace period preserves final snapshot for 14 days."
    )

    res = evaluator.evaluate_response_against_ground_truth_list(
        actual_response=response_gt1,
        ground_truth_items=dataset,
    )

    assert isinstance(res, EvaluationResult)
    assert res.ground_truth_id == "GT-001"
    assert res.accuracy_percent >= 80.0
    assert res.passed is True
    assert res.metric is not None
    assert isinstance(res.metric, ResponseAccuracyMetric)
    assert res.metric.matched_ground_truth_id == "GT-001"
    assert res.metric.accuracy_percent == res.accuracy_percent

    # Verify scores against all items in the list
    assert len(res.all_scores) == len(dataset)
    assert "GT-001" in res.all_scores
    assert "GT-002" in res.all_scores
    # GT-001 should have highest score among all items
    assert res.all_scores["GT-001"] > res.all_scores["GT-002"]

    # Verify metric was recorded in the evaluator
    metrics = evaluator.get_accuracy_metrics()
    assert len(metrics) == 1
    assert metrics[0].matched_ground_truth_id == "GT-001"
    assert metrics[0].accuracy_percent == res.accuracy_percent


def test_evaluator_keeps_accuracy_metric_history():
    """Verifies that accuracy metrics of each evaluated response are maintained in order."""
    evaluator = SemanticEvaluator()
    dataset = get_ground_truth_dataset()
    evaluator.clear_metrics()
    assert len(evaluator.get_accuracy_metrics()) == 0

    # 1. First agent response (GT-001 Backup)
    gt1 = get_ground_truth_by_id("GT-001")
    res1 = evaluator.evaluate_response_against_ground_truth_list(
        actual_response=gt1.expected_answer,
        ground_truth_items=dataset,
    )
    assert len(evaluator.get_accuracy_metrics()) == 1
    assert evaluator.get_latest_accuracy_metric().matched_ground_truth_id == "GT-001"
    assert evaluator.get_latest_accuracy_metric().accuracy_percent >= 98.0

    # 2. Second agent response (GT-002 Refund)
    gt2 = get_ground_truth_by_id("GT-002")
    res2 = evaluator.evaluate_response_against_ground_truth_list(
        actual_response=gt2.expected_answer,
        ground_truth_items=dataset,
    )
    assert len(evaluator.get_accuracy_metrics()) == 2
    assert evaluator.get_latest_accuracy_metric().matched_ground_truth_id == "GT-002"
    assert evaluator.get_latest_accuracy_metric().accuracy_percent >= 98.0

    # 3. Third agent response (Low accuracy / unrelated)
    unrelated_resp = "We recommend using blue paint for standard office walls."
    res3 = evaluator.evaluate_response_against_ground_truth_list(
        actual_response=unrelated_resp,
        ground_truth_items=dataset,
    )
    assert len(evaluator.get_accuracy_metrics()) == 3
    assert res3.passed is False

    # Check metrics history and statistics
    metrics = evaluator.get_accuracy_metrics()
    assert len(metrics) == 3
    assert metrics[0].matched_ground_truth_id == "GT-001"
    assert metrics[1].matched_ground_truth_id == "GT-002"
    assert metrics[0].passed is True
    assert metrics[1].passed is True
    assert metrics[2].passed is False

    scores = evaluator.get_accuracy_scores()
    assert len(scores) == 3
    assert scores[0] >= 98.0
    assert scores[1] >= 98.0
    assert scores[2] < 70.0

    avg_acc = evaluator.get_average_accuracy()
    expected_avg = round((scores[0] + scores[1] + scores[2]) / 3, 2)
    assert math.isclose(avg_acc, expected_avg, abs_tol=0.1)

    # Test clear_metrics
    evaluator.clear_metrics()
    assert len(evaluator.get_accuracy_metrics()) == 0
    assert evaluator.get_average_accuracy() == 0.0



def test_agent_callback_keeps_accuracy_metrics_in_state():
    """Tests the after_model_callback that records accuracy metrics into ADK session state."""
    evaluator = get_default_evaluator()
    evaluator.clear_metrics()

    ctx = MagicMock(spec=Context)
    ctx.state = {}
    ctx.user_content = types.Content(
        role="user",
        parts=[types.Part.from_text(text="What is our retention policy for database snapshots?")]
    )

    gt = get_ground_truth_by_id("GT-001")
    resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=gt.expected_answer)]
        )
    )

    result_override = evaluate_and_track_response_accuracy(ctx, resp)
    # Callback returns None so ADK delivers the response normally
    assert result_override is None

    # State must contain accuracy_metrics
    assert "accuracy_metrics" in ctx.state
    assert len(ctx.state["accuracy_metrics"]) == 1
    metric_entry = ctx.state["accuracy_metrics"][0]
    assert metric_entry["matched_ground_truth_id"] == "GT-001"
    assert metric_entry["accuracy_percent"] >= 90.0
    assert metric_entry["passed"] is True
    assert ctx.state["latest_accuracy"] >= 90.0

    # Evaluator instance also keeps the metric
    assert len(evaluator.get_accuracy_metrics()) >= 1


def test_accuracy_metric_tools():
    """Tests the new get_accuracy_metrics and evaluate_response_against_ground_truth_list tools."""
    evaluator = get_default_evaluator()
    evaluator.clear_metrics()

    # When empty
    empty_report = get_accuracy_metrics()
    assert "No response accuracy metrics recorded yet" in empty_report

    # Evaluate a response
    gt = get_ground_truth_by_id("GT-003")
    res_text = evaluate_response_against_ground_truth_list(
        response_text=gt.expected_answer,
        query=gt.query,
    )
    assert "Semantic Similarity Evaluation Result" in res_text
    assert "GT-003" in res_text
    assert "Cross-Scenario Accuracy Scores" in res_text

    # Now get_accuracy_metrics should show the recorded metric
    metrics_report = get_accuracy_metrics()
    assert "Agent Response Accuracy Metrics Summary" in metrics_report
    assert "Total Responses Evaluated" in metrics_report
    assert "GT-003" in metrics_report
    assert "API & Rate Limits" in metrics_report

