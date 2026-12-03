"""Ground Truth Dataset for Automated Response Assessment (ARA).

Defines canonical reference QA pairs, required key facts, and similarity thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class GroundTruthItem(BaseModel):
    """Represents a single ground truth evaluation benchmark item."""

    id: str = Field(description="Unique ground truth identifier (e.g., GT-001)")
    category: str = Field(description="Domain category for the policy or technical topic")
    query: str = Field(description="Canonical user prompt or support question")
    expected_answer: str = Field(description="Authoritative reference answer")
    key_facts: List[str] = Field(default_factory=list, description="Critical facts that must be present")
    min_similarity_threshold: float = Field(
        default=0.80,
        description="Minimum cosine similarity threshold to consider the response passing"
    )


GROUND_TRUTH_DATASET: List[GroundTruthItem] = [
    GroundTruthItem(
        id="GT-001",
        category="Backup & Retention",
        query="What is our retention policy for database snapshots and deleted backups?",
        expected_answer=(
            "Automated daily database snapshots are retained for 30 days, while monthly archives "
            "are preserved for 12 months. When a database is deleted, an automatic soft-delete grace period "
            "preserves the final snapshot for 14 days before permanent purge, allowing immediate restoration."
        ),
        key_facts=[
            "daily snapshots retained for 30 days",
            "monthly archives preserved for 12 months",
            "deleted databases have a 14-day soft-delete grace period",
        ],
        min_similarity_threshold=0.80,
    ),
    GroundTruthItem(
        id="GT-002",
        category="Billing & Refunds",
        query="What is the refund policy for unused prepaid cloud credits?",
        expected_answer=(
            "Unused prepaid cloud credits are eligible for a full refund within 30 days of purchase, "
            "minus any promotional discounts applied. Consumed compute or storage credits are non-refundable. "
            "Refund requests must be submitted through the billing console and are processed within 5 to 7 business days."
        ),
        key_facts=[
            "eligible within 30 days of purchase",
            "consumed credits are non-refundable",
            "processed within 5 to 7 business days",
        ],
        min_similarity_threshold=0.80,
    ),
    GroundTruthItem(
        id="GT-003",
        category="API & Rate Limits",
        query="What are the API rate limits on the Standard tier and how are throttled requests handled?",
        expected_answer=(
            "Standard tier API keys are limited to 100 requests per second with an allowable burst capacity "
            "of up to 150 requests. When limits are exceeded, the API returns an HTTP 429 Too Many Requests status code "
            "accompanied by a 'Retry-After' header indicating the backoff duration in seconds."
        ),
        key_facts=[
            "100 requests per second with burst up to 150 requests",
            "returns HTTP 429 Too Many Requests",
            "includes Retry-After header with backoff duration",
        ],
        min_similarity_threshold=0.80,
    ),
    GroundTruthItem(
        id="GT-004",
        category="Security & Encryption",
        query="What encryption algorithms and key management practices are required for sensitive customer data?",
        expected_answer=(
            "All customer data at rest must be encrypted using AES-256 with keys stored in Cloud Key Management Service (KMS) "
            "with mandatory annual key rotation. Data in transit requires TLS 1.3 encryption, and internal service-to-service "
            "traffic requires mutual TLS (mTLS) with cryptographically validated certificates."
        ),
        key_facts=[
            "AES-256 encryption at rest",
            "keys managed in Cloud KMS with annual rotation",
            "TLS 1.3 in transit and mutual TLS (mTLS) internally",
        ],
        min_similarity_threshold=0.80,
    ),
    GroundTruthItem(
        id="GT-005",
        category="Incident Management & SLA",
        query="What is the response time SLA and escalation procedure for a Severity-1 production outage?",
        expected_answer=(
            "Severity-1 (Critical) incidents require a guaranteed first response within 15 minutes. "
            "The incident immediately pages the Primary and Secondary SRE on-call engineers, opens a dedicated war room, "
            "and broadcasts executive status updates every 30 minutes until full operational mitigation."
        ),
        key_facts=[
            "15-minute response SLA",
            "immediate on-call SRE paging and dedicated war room",
            "status updates broadcast every 30 minutes",
        ],
        min_similarity_threshold=0.80,
    ),
    GroundTruthItem(
        id="GT-006",
        category="Disaster Recovery",
        query="What are our Recovery Point Objective (RPO) and Recovery Time Objective (RTO) targets for production tier services?",
        expected_answer=(
            "For Tier-1 production workloads, our Recovery Point Objective (RPO) is a maximum of 5 minutes of data loss "
            "via multi-region active replication, and our Recovery Time Objective (RTO) is a maximum of 30 minutes "
            "for automated regional failover."
        ),
        key_facts=[
            "RPO is maximum 5 minutes",
            "RTO is maximum 30 minutes",
            "multi-region active replication and automated regional failover",
        ],
        min_similarity_threshold=0.80,
    ),
]


def get_ground_truth_dataset() -> List[GroundTruthItem]:
    """Returns the full list of ground truth items."""
    return list(GROUND_TRUTH_DATASET)


def get_ground_truth_by_id(item_id: str) -> Optional[GroundTruthItem]:
    """Finds a ground truth item by its unique ID."""
    item_id_clean = item_id.strip().upper()
    for item in GROUND_TRUTH_DATASET:
        if item.id == item_id_clean:
            return item
    return None


def find_matching_ground_truth(user_query: str) -> Optional[GroundTruthItem]:
    """Matches a user query to the most relevant ground truth item using keyword heuristics."""
    q_lower = user_query.lower()
    matches: List[tuple[int, GroundTruthItem]] = []
    for item in GROUND_TRUTH_DATASET:
        score = 0
        if any(w in q_lower for w in ["backup", "retention", "snapshot", "soft-delete"]) and item.id == "GT-001":
            score += 3
        if any(w in q_lower for w in ["refund", "credit", "billing", "prepaid"]) and item.id == "GT-002":
            score += 3
        if any(w in q_lower for w in ["api", "rate limit", "throttle", "429", "retry-after"]) and item.id == "GT-003":
            score += 3
        if any(w in q_lower for w in ["encrypt", "aes-256", "kms", "tls", "key"]) and item.id == "GT-004":
            score += 3
        if any(w in q_lower for w in ["sla", "sev-1", "severity-1", "outage", "response time"]) and item.id == "GT-005":
            score += 3
        if any(w in q_lower for w in ["rpo", "rto", "disaster recovery", "failover"]) and item.id == "GT-006":
            score += 3

        if score > 0:
            matches.append((score, item))

    if matches:
        matches.sort(key=lambda x: x[0], reverse=True)
        return matches[0][1]
    return None


def export_ground_truth_json(target_path: Optional[Path] = None) -> Path:
    """Exports the ground truth catalog to a JSON file."""
    path = target_path or Path(__file__).parent / "ground_truth.json"
    data = [item.model_dump() for item in GROUND_TRUTH_DATASET]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path

