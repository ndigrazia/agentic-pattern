# Automated Response Assessment (ARA): Conversational ADK Agent with Ground Truth Semantic Similarity

This directory implements an enterprise **Automated Response Assessment (ARA)** conversational agent built with the **Google Agent Development Kit (ADK)** and Gemini LLM. The agent answers technical and system policy queries while continuously measuring and reporting response accuracy against an authoritative **Ground Truth Dataset** using **Semantic Cosine Similarity**.

---

## 🎯 Key Capabilities

1. **Conversational Policy Specialist**:
   - Converses naturally with users and engineers about enterprise cloud policies (e.g., backup retention, credit refunds, API rate limits, encryption standards, incident SLAs, disaster recovery).
   - Uses knowledge tools to ground answers in factual policies.

2. **Ground Truth Benchmark Catalog**:
   - Curated reference catalog (`ground_truth.py` / `ground_truth.json`) with query definitions, canonical reference answers, critical key facts, and minimum similarity pass thresholds ($\ge 0.80$).

3. **Dense Semantic Embedding & Cosine Similarity**:
   - Extracts semantic embeddings using Google GenAI (`gemini-embedding-001`, 3072-dimensional vectors) with resilient token n-gram vectorization fallback.
   - Calculates Cosine Similarity:
     $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = \frac{\sum u_i v_i}{\sqrt{\sum u_i^2} \sqrt{\sum v_i^2}}$$
   - Derives Accuracy Metric percentage: $\text{Accuracy \%} = \text{Cosine Sim} \times 100\%$.

4. **Continuous Response Evaluation Against Ground Truth List & Metric Tracking**:
   - `evaluate_response_against_ground_truth_list`: Evaluates each agent response against the authoritative list of ground truth items, computing cross-scenario similarity scores.
   - Real-time `after_model_callback`: Automatically evaluates every response emitted by the conversational agent, tracking a `ResponseAccuracyMetric` with accuracy %, cosine similarity, and pass/fail thresholds in both session state and evaluator history.
   - `get_accuracy_metrics`: Tool and API method providing real-time visibility into the accuracy metrics of all evaluated responses.

5. **Automated Accuracy Benchmarking**:
   - `run_accuracy_benchmark`: Tool and CLI runner that evaluates every ground truth benchmark item, aggregates pass rates, category accuracy scores, and generates a formatted Markdown report.

6. **Ready for Google ADK Web UI**:
   - Fully compatible with `adk web` FastAPI DevServer. Test interactively directly in the web browser at `http://localhost:8000`.

---

## 🏗️ Architecture

```
                               +-----------------------------+
                               |     User / Browser / SRE    |
                               +-----------------------------+
                                              |
                                              | (HTTP / SSE / Web UI)
                                              v
                               +-----------------------------+
                               |    Google ADK Web Server    |
                               |          (adk web)          |
                               +-----------------------------+
                                              |
                                              v
                               +-----------------------------+
                               |    ARA Conversational Agent  |
                               |   (Gemini 2.5 Flash Model)  |
                               +-----------------------------+
                                 /            |            \
                                /             |             \
                               v              v              v
               [get_policy_details]   [Semantic Evaluator]   [run_accuracy_benchmark]
                                              |
                       +----------------------+----------------------+
                       |                                             |
                       v                                             v
       [Dense Gemini Embeddings API]                   [Ground Truth Catalog]
          (`gemini-embedding-001`)                     (`ground_truth.json`)
                       \                                             /
                        \                                           /
                         v                                         v
                      +-----------------------------------------------+
                      |          Cosine Similarity Calculator         |
                      |   Accuracy % = Cosine Sim * 100               |
                      |   Threshold Check (Pass / Fail)               |
                      +-----------------------------------------------+
```



---

## 📦 Directory Structure

| File | Description |
|:---|:---|
| `ara_agent/agent.py` | ADK Agent definition (`ara_conversational_agent`), policy tools, and benchmarking tools. |
| `ara_agent/__init__.py` | Exports `root_agent` for automatic discovery by ADK Web. |
| `ground_truth.py` | Ground truth dataset catalog (`GroundTruthItem`), lookup functions, and JSON exporter. |
| `ground_truth.json` | Exported JSON dataset with benchmark QA pairs and thresholds. |
| `evaluator.py` | Semantic similarity engine, embedding extraction, cosine similarity, and accuracy metric reporter. |
| `run_web.py` | Convenience launcher for Google ADK Web UI. |
| `prove_eval.py` | Automated proof script launching live `adk web` and running conversational & benchmark tests. |
| `tests/test_ara_agent.py` | Pytest suite covering math, embeddings, evaluator, and agent tools. |
| `pyproject.toml` | UV package configuration and dependencies. |
| `.env` | Environment configuration (`GOOGLE_API_KEY`, `GEMINI_MODEL_NAME`, `PORT`). |

---

## 🚀 Getting Started

### 1. Test via Google ADK Web UI

To launch the ADK Web DevServer:

```bash
uv run python run_web.py
```
*(Or directly: `uv run adk web --port=8000 .`)*

1. Open your browser at **`http://localhost:8000`**.
2. Select **`ara_agent`** from the application dropdown.
3. Test conversational questions:
   - *"What is our retention policy for database snapshots and deleted backups?"*
   - *"Can I get a refund for unused cloud credits?"*
   - *"What are the API rate limits on Standard tier?"*
4. Run accuracy evaluation:
   - *"Run accuracy benchmark against ground truth"*
   - *"Show ground truth scenarios"*

---

### 2. Run Automated Proof

Execute the automated end-to-end proof script that spins up `adk web`, runs sessions, and verifies outputs:

```bash
uv run python prove_eval.py
```

---

### 3. Run Unit Tests

Execute the comprehensive Pytest suite:

```bash
uv run pytest -v
```
