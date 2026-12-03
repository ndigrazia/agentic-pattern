"""Semantic Similarity Evaluator with Cosine Similarity and Accuracy Metrics.

Calculates cosine similarity embeddings between agent responses and ground truth,
checking accuracy thresholds and fact coverage.
"""

from __future__ import annotations

import collections
import logging
import math
import os
import re
import time
import uuid
from typing import Callable, Dict, List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from ground_truth import GroundTruthItem, find_matching_ground_truth, get_ground_truth_dataset

logger = logging.getLogger("ARA.Evaluator")


class ResponseAccuracyMetric(BaseModel):
    """Metric recording accuracy and similarity for an individual agent response."""

    response_id: str = Field(description="Unique evaluation identifier")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of evaluation")
    query: Optional[str] = Field(default=None, description="Input query or prompt if available")
    actual_response: str = Field(description="The response text produced by the agent")
    matched_ground_truth_id: str = Field(description="ID of the matched ground truth item")
    matched_category: str = Field(description="Category of the matched ground truth item")
    accuracy_percent: float = Field(description="Accuracy metric percentage (cosine_similarity * 100)")
    cosine_similarity: float = Field(description="Semantic cosine similarity score [0.0, 1.0]")
    min_threshold: float = Field(description="Threshold required to pass")
    passed: bool = Field(description="Whether accuracy met or exceeded the threshold")
    all_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Accuracy percentages scored against all ground truth items in the list"
    )
    all_similarities: Dict[str, float] = Field(
        default_factory=dict,
        description="Cosine similarities scored against all ground truth items in the list"
    )
    key_facts_found: List[str] = Field(default_factory=list)
    key_facts_missing: List[str] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    """Evaluation result for a single agent response against ground truth."""

    ground_truth_id: str
    category: str
    query: str
    expected_answer: str
    actual_response: str
    cosine_similarity: float
    accuracy_percent: float
    min_threshold: float
    passed: bool
    key_facts_found: List[str] = Field(default_factory=list)
    key_facts_missing: List[str] = Field(default_factory=list)
    metric: Optional[ResponseAccuracyMetric] = None
    all_scores: Dict[str, float] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    """Aggregate benchmark report evaluating the agent over ground truth items."""

    total_evaluated: int
    passed_count: int
    failed_count: int
    benchmark_accuracy_rate: float
    mean_cosine_similarity: float
    min_cosine_similarity: float
    max_cosine_similarity: float
    category_accuracies: Dict[str, float]
    results: List[EvaluationResult]

    def to_markdown(self) -> str:
        """Renders the evaluation benchmark report as a Markdown table."""
        lines = [
            "# 📊 ARA Agent Accuracy Benchmark Report",
            "",
            "## 📈 Summary Metrics",
            f"- **Total Scenarios Evaluated**: {self.total_evaluated}",
            f"- **Passing Scenarios (>= Threshold)**: {self.passed_count} / {self.total_evaluated}",
            f"- **Overall Benchmark Accuracy Rate**: **{self.benchmark_accuracy_rate:.1f}%**",
            f"- **Mean Semantic Cosine Similarity**: **{self.mean_cosine_similarity:.4f}**",
            f"- **Score Range**: Min {self.min_cosine_similarity:.4f} | Max {self.max_cosine_similarity:.4f}",
            "",
            "### 🏷️ Category Breakdown",
        ]
        for cat, score in self.category_accuracies.items():
            lines.append(f"- **{cat}**: {score:.1f}% accuracy")

        lines.extend([
            "",
            "## 📋 Itemized Accuracy Evaluation",
            "| ID | Category | Cosine Sim | Accuracy % | Status | Key Facts |",
            "|:---|:---|:---:|:---:|:---:|:---|",
        ])

        for r in self.results:
            status_badge = "✅ PASS" if r.passed else "❌ FAIL"
            facts_stat = f"{len(r.key_facts_found)}/{len(r.key_facts_found) + len(r.key_facts_missing)}"
            lines.append(
                f"| `{r.ground_truth_id}` | {r.category} | `{r.cosine_similarity:.4f}` | "
                f"**{r.accuracy_percent:.1f}%** | {status_badge} | {facts_stat} facts |"
            )

        return "\n".join(lines)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Calculates cosine similarity between two numerical vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, float(similarity)))


class SemanticEvaluator:
    """Manages embedding generation, cosine similarity, and accuracy evaluation."""

    def __init__(self, embedding_model: Optional[str] = None):
        self.embedding_model = embedding_model or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self._cache: Dict[str, List[float]] = {}
        self._client = None
        self.accuracy_metrics: List[ResponseAccuracyMetric] = []

    def _get_genai_client(self):
        """Initializes Google GenAI client if API key is present."""
        if self._client is None:
            api_key = os.getenv("GOOGLE_API_KEY")
            if api_key:
                try:
                    from google import genai
                    self._client = genai.Client(api_key=api_key)
                except Exception as e:
                    logger.warning(f"Could not initialize GenAI client: {e}")
        return self._client

    def _fallback_vectorize(self, text: str) -> List[float]:
        """Deterministic token & character n-gram fallback vectorizer for offline/test environments."""
        tokens = re.findall(r"\b\w+\b", text.lower())
        char_tri = [text[i:i+3].lower() for i in range(len(text) - 2)]
        freq = collections.Counter(tokens + char_tri)
        
        dim = 512
        vec = [0.0] * dim
        for item, count in freq.items():
            h = hash(item) % dim
            vec[h] += float(count)
        return vec

    def get_embedding(self, text: str) -> List[float]:
        """Extracts dense semantic embedding vector for a given text."""
        clean_text = text.strip()
        if clean_text in self._cache:
            return self._cache[clean_text]

        client = self._get_genai_client()
        if client:
            try:
                resp = client.models.embed_content(
                    model=self.embedding_model,
                    contents=clean_text
                )
                embeddings = getattr(resp, "embeddings", None)
                if embeddings and len(embeddings) > 0 and hasattr(embeddings[0], "values"):
                    vec = list(embeddings[0].values)
                    self._cache[clean_text] = vec
                    return vec
                single_emb = getattr(resp, "embedding", None)
                if single_emb and hasattr(single_emb, "values"):
                    vec = list(single_emb.values)
                    self._cache[clean_text] = vec
                    return vec
            except Exception as e:
                logger.warning(f"Gemini embedding API failed ({e}), falling back to local vectorizer")

        vec = self._fallback_vectorize(clean_text)
        self._cache[clean_text] = vec
        return vec

    def record_accuracy_metric(self, metric: ResponseAccuracyMetric) -> ResponseAccuracyMetric:
        """Records an individual response accuracy metric in evaluator history."""
        self.accuracy_metrics.append(metric)
        return metric

    def get_accuracy_metrics(self) -> List[ResponseAccuracyMetric]:
        """Returns all response accuracy metrics recorded so far."""
        return list(self.accuracy_metrics)

    def get_latest_accuracy_metric(self) -> Optional[ResponseAccuracyMetric]:
        """Returns the most recently recorded response accuracy metric."""
        return self.accuracy_metrics[-1] if self.accuracy_metrics else None

    def get_average_accuracy(self) -> float:
        """Calculates mean accuracy percentage across all recorded responses."""
        if not self.accuracy_metrics:
            return 0.0
        return round(sum(m.accuracy_percent for m in self.accuracy_metrics) / len(self.accuracy_metrics), 2)

    def get_accuracy_scores(self) -> List[float]:
        """Returns list of accuracy percentages for all recorded responses."""
        return [m.accuracy_percent for m in self.accuracy_metrics]

    def clear_metrics(self) -> None:
        """Clears recorded metrics history."""
        self.accuracy_metrics.clear()

    def evaluate_response_against_ground_truth_list(
        self,
        actual_response: str,
        ground_truth_items: Optional[List[GroundTruthItem]] = None,
        query: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluates an agent response against a list of ground truth items.

        Computes semantic cosine similarity and accuracy percentage against every item in the list,
        identifies the best-matched ground truth item, records an accuracy metric, and keeps it
        in the evaluator metric history.

        Args:
            actual_response: The candidate response text produced by the agent.
            ground_truth_items: List of ground truth items to evaluate against (defaults to full catalog).
            query: Optional query prompt used to guide ground truth matching.

        Returns:
            EvaluationResult containing the accuracy metric and scores against all items.
        """
        items = ground_truth_items if ground_truth_items is not None else get_ground_truth_dataset()
        if not items:
            raise ValueError("Ground truth items list cannot be empty for evaluation.")

        vec_pred = self.get_embedding(actual_response)

        all_sims: Dict[str, float] = {}
        all_scores: Dict[str, float] = {}

        for item in items:
            vec_gt = self.get_embedding(item.expected_answer)
            sim = cosine_similarity(vec_pred, vec_gt)
            all_sims[item.id] = round(sim, 4)
            all_scores[item.id] = round(sim * 100.0, 2)

        # Determine best matching item
        matched_item: Optional[GroundTruthItem] = None
        if query and query.strip():
            clean_q = query.strip()
            # Check exact query or ID match
            for it in items:
                if it.query.strip().lower() == clean_q.lower() or it.id.upper() == clean_q.upper():
                    matched_item = it
                    break
            if matched_item is None:
                q_match = find_matching_ground_truth(clean_q)
                if q_match:
                    for it in items:
                        if it.id == q_match.id:
                            matched_item = it
                            break

        if matched_item is None:
            # Select item with highest cosine similarity
            best_id = max(all_sims, key=all_sims.get)
            matched_item = next(it for it in items if it.id == best_id)

        matched_sim = all_sims[matched_item.id]
        matched_accuracy = all_scores[matched_item.id]
        passed = matched_sim >= matched_item.min_similarity_threshold

        # Key facts extraction for matched item
        resp_lower = actual_response.lower()
        found_facts = []
        missing_facts = []
        for fact in matched_item.key_facts:
            fact_words = [w.lower() for w in re.findall(r"\b\w{3,}\b", fact)]
            matching_terms = sum(1 for w in fact_words if w in resp_lower)
            if matching_terms >= max(1, len(fact_words) // 2):
                found_facts.append(fact)
            else:
                missing_facts.append(fact)

        response_id = f"resp-{uuid.uuid4().hex[:8]}"
        metric = ResponseAccuracyMetric(
            response_id=response_id,
            timestamp=time.time(),
            query=query or matched_item.query,
            actual_response=actual_response,
            matched_ground_truth_id=matched_item.id,
            matched_category=matched_item.category,
            accuracy_percent=matched_accuracy,
            cosine_similarity=matched_sim,
            min_threshold=matched_item.min_similarity_threshold,
            passed=passed,
            all_scores=all_scores,
            all_similarities=all_sims,
            key_facts_found=found_facts,
            key_facts_missing=missing_facts,
        )

        self.record_accuracy_metric(metric)

        return EvaluationResult(
            ground_truth_id=matched_item.id,
            category=matched_item.category,
            query=query or matched_item.query,
            expected_answer=matched_item.expected_answer,
            actual_response=actual_response,
            cosine_similarity=matched_sim,
            accuracy_percent=matched_accuracy,
            min_threshold=matched_item.min_similarity_threshold,
            passed=passed,
            key_facts_found=found_facts,
            key_facts_missing=missing_facts,
            metric=metric,
            all_scores=all_scores,
        )

    # Convenience aliases
    evaluate_response = evaluate_response_against_ground_truth_list
    evaluate_with_ground_truth_list = evaluate_response_against_ground_truth_list


    def evaluate_single(
        self,
        actual_response: str,
        ground_truth: GroundTruthItem
    ) -> EvaluationResult:
        """Evaluates an agent response against an expected ground truth item and keeps an accuracy metric."""
        vec_pred = self.get_embedding(actual_response)
        vec_gt = self.get_embedding(ground_truth.expected_answer)

        sim = cosine_similarity(vec_pred, vec_gt)
        accuracy_pct = round(sim * 100.0, 2)
        passed = sim >= ground_truth.min_similarity_threshold

        resp_lower = actual_response.lower()
        found_facts = []
        missing_facts = []
        for fact in ground_truth.key_facts:
            fact_words = [w.lower() for w in re.findall(r"\b\w{3,}\b", fact)]
            matching_terms = sum(1 for w in fact_words if w in resp_lower)
            if matching_terms >= max(1, len(fact_words) // 2):
                found_facts.append(fact)
            else:
                missing_facts.append(fact)

        response_id = f"resp-{uuid.uuid4().hex[:8]}"
        metric = ResponseAccuracyMetric(
            response_id=response_id,
            timestamp=time.time(),
            query=ground_truth.query,
            actual_response=actual_response,
            matched_ground_truth_id=ground_truth.id,
            matched_category=ground_truth.category,
            accuracy_percent=accuracy_pct,
            cosine_similarity=round(sim, 4),
            min_threshold=ground_truth.min_similarity_threshold,
            passed=passed,
            all_scores={ground_truth.id: accuracy_pct},
            all_similarities={ground_truth.id: round(sim, 4)},
            key_facts_found=found_facts,
            key_facts_missing=missing_facts,
        )
        self.record_accuracy_metric(metric)

        return EvaluationResult(
            ground_truth_id=ground_truth.id,
            category=ground_truth.category,
            query=ground_truth.query,
            expected_answer=ground_truth.expected_answer,
            actual_response=actual_response,
            cosine_similarity=round(sim, 4),
            accuracy_percent=accuracy_pct,
            min_threshold=ground_truth.min_similarity_threshold,
            passed=passed,
            key_facts_found=found_facts,
            key_facts_missing=missing_facts,
            metric=metric,
            all_scores={ground_truth.id: accuracy_pct},
        )

    def evaluate_benchmark(
        self,
        generate_response_fn: Callable[[str], str],
        dataset: Optional[List[GroundTruthItem]] = None,
    ) -> BenchmarkReport:
        """Runs full benchmark evaluation across ground truth items.

        Evaluates each agent response with the list of ground truth items
        and keeps an accuracy metric for each response.
        """
        items = dataset or get_ground_truth_dataset()
        results: List[EvaluationResult] = []
        category_counts: Dict[str, List[float]] = collections.defaultdict(list)

        for item in items:
            response_text = generate_response_fn(item.query)
            result = self.evaluate_response_against_ground_truth_list(
                actual_response=response_text,
                ground_truth_items=items,
                query=item.query,
            )
            results.append(result)
            category_counts[result.category].append(result.accuracy_percent)

        passed_count = sum(1 for r in results if r.passed)
        failed_count = len(results) - passed_count
        benchmark_acc = (passed_count / len(results) * 100.0) if results else 0.0

        similarities = [r.cosine_similarity for r in results]
        mean_sim = (sum(similarities) / len(similarities)) if similarities else 0.0
        min_sim = min(similarities) if similarities else 0.0
        max_sim = max(similarities) if similarities else 0.0

        cat_acc = {
            cat: round(sum(scores) / len(scores), 2)
            for cat, scores in category_counts.items()
        }

        return BenchmarkReport(
            total_evaluated=len(results),
            passed_count=passed_count,
            failed_count=failed_count,
            benchmark_accuracy_rate=round(benchmark_acc, 2),
            mean_cosine_similarity=round(mean_sim, 4),
            min_cosine_similarity=round(min_sim, 4),
            max_cosine_similarity=round(max_sim, 4),
            category_accuracies=cat_acc,
            results=results,
        )


_DEFAULT_EVALUATOR: Optional[SemanticEvaluator] = None


def get_default_evaluator() -> SemanticEvaluator:
    """Returns singleton SemanticEvaluator instance."""
    global _DEFAULT_EVALUATOR
    if _DEFAULT_EVALUATOR is None:
        _DEFAULT_EVALUATOR = SemanticEvaluator()
    return _DEFAULT_EVALUATOR

