# AI-Powered Intelligent Log Monitoring and Incident Analysis System

**Project Status: Work in Progress (WIP)**

An AI-powered incident analysis system designed to detect abnormal behavior in microservices, identify probable root causes, analyze failure propagation, and generate evidence-based incident explanations.

## Overview

Modern microservices applications generate large volumes of logs, metrics, and distributed traces. Investigating abnormal behavior and identifying the root cause across dependent services can be challenging.

This project uses a custom microservices simulator, machine learning models, evidence fusion, graph-based failure propagation analysis, and a local Large Language Model (LLM) to build an intelligent incident analysis workflow.

## Key Modules

### 1. Custom Microservices Simulator
- Custom microservices architecture and service dependency topology.
- Synthetic request generation.
- Controlled fault injection.
- Logs, metrics, and distributed trace generation.
- Ground-truth anomaly and root-cause labels.
- Six supported fault scenarios.

### 2. Multi-Modal Anomaly Detection
Separate XGBoost models are trained for:
- Log anomaly detection.
- Metrics anomaly detection.
- Distributed trace anomaly detection.

The models generate modality-level predictions for downstream incident analysis.

### 3. Evidence Fusion
- Combines log, metrics, and trace predictions.
- Consolidates modality-level signals at request and service level.
- Produces fused evidence for incident detection and root-cause analysis.

### 4. Root Cause Analysis (RCA)
- Evidence-based root-cause prediction using XGBoost.
- Identifies probable faulty services.
- Evaluates root-cause predictions against ground truth.
- Includes comparison with baseline approaches.

### 5. Failure Propagation Analysis
- Models microservices dependencies using NetworkX.
- Analyzes downstream service impact.
- Identifies affected services and propagation paths.
- Evaluates root-cause and impact predictions.

### 6. LLM-Based Incident Explanation
- Local LLM integration using Ollama.
- Qwen2.5:3b model.
- Generates human-readable incident explanations.
- Separates model predictions and verified evidence from LLM-generated investigation suggestions.

### 7. Backend API — Planned
- FastAPI integration.
- Model inference endpoints.
- Incident analysis APIs.

### 8. Interactive Dashboard — Planned
- Streamlit dashboard.
- Anomaly monitoring and incident visualization.
- Root-cause and failure-impact summaries.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Graph Analysis | NetworkX |
| Model Storage | Joblib |
| API Communication | Requests |
| LLM Runtime | Ollama |
| LLM Model | Qwen2.5:3b |
| Backend | FastAPI (planned) |
| Dashboard | Streamlit (planned) |

## Synthetic Dataset

The corrected simulator dataset currently contains:

| Data | Records |
|---|---:|
| Requests | 280 |
| Normal Requests | 100 |
| Fault-injected Requests | 180 |
| Logs | 4,100 |
| Metrics | 5,880 |
| Distributed Traces | 1,960 |
| Ground-truth incident records | 280 |

### Supported Fault Scenarios

1. CPU Spike
2. Memory Leak
3. Database Slowdown
4. Service Crash
5. Network Delay
6. Dependency Failure

The dataset is split at the request level into training, validation, and testing sets to reduce request-level data leakage.

## Model Evaluation

The corrected experimental pipeline has been evaluated using held-out test data.

| Module | Test Result |
|---|---|
| Log Anomaly Detection | F1-score: 0.9899 |
| Metrics Anomaly Detection | F1-score: 0.9825 |
| Trace Anomaly Detection | F1-score: 0.9944 |
| Evidence Fusion | F1-score: 0.9936 |
| Root Cause Analysis | F1-score: 0.9615 |
| Failure Impact Analysis | F1-score: 0.9844 |

**Note:** These results are from controlled synthetic experiments. They should not be interpreted as production performance or guarantees of real-world accuracy.

## Project Structure

```text
AI_Incident_Intelligence/
│
├── api/                         # FastAPI integration (planned)
├── dashboard/                   # Streamlit dashboard (planned)
│
├── datasets/
│   └── experiments/
│       └── logs_v2_corrected/
│           ├── raw/
│           ├── processed/
│           └── ground_truth/
│
├── models/
│   └── experiments/
│       ├── logs_v2_corrected/
│       ├── metrics_v2_corrected/
│       ├── traces_v2_corrected/
│       └── rca_v2_corrected/
│
├── outputs/
│   └── experiments/
│       ├── logs_v2_corrected/
│       ├── metrics_v2_corrected/
│       ├── traces_v2_corrected/
│       ├── evidence_fusion_v2_corrected/
│       ├── rca_v2_corrected/
│       ├── failure_propagation_v2_corrected/
│       └── llm_explanations_v2_corrected/
│
├── scripts/
│   ├── generate_scenarios_v2_corrected.py
│   ├── prepare_features_v2_corrected.py
│   ├── train_xgboost_logs_v2_corrected.py
│   ├── train_xgboost_metrics_v2_corrected.py
│   ├── train_xgboost_traces_v2_corrected.py
│   ├── export_modality_predictions_all_splits_v2.py
│   ├── build_evidence_fusion_all_splits_v2_corrected.py
│   ├── train_xgboost_rca_evidence_v2_corrected.py
│   ├── analyze_failure_propagation_v2_corrected.py
│   ├── explain_incidents_v2_corrected.py
│   └── test_one_incident_llm_v2.py
│
├── simulator/
│   ├── core/
│   │   ├── engine_v2.py
│   │   ├── schemas_v2.py
│   │   └── topology_v2.py
│   ├── faults/
│   │   └── injector_v2.py
│   ├── scenarios/
│   │   └── scenario_config_v2.json
│   └── tests/
│       ├── test_engine_v2.py
│       └── test_fault_injector_v2.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd AI_Incident_Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Install and Run Ollama

Install Ollama separately from its official website, then download the required model:

```bash
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running before executing the LLM explanation scripts.

## Development Status

### Implemented
- Custom microservices simulator.
- Controlled fault injection.
- Synthetic logs, metrics, traces, and ground-truth generation.
- Feature engineering and data preparation.
- Separate XGBoost anomaly detection models.
- Multi-modal evidence fusion.
- Evidence-based root-cause analysis.
- Graph-based failure propagation analysis.
- Initial local LLM incident explanation workflow.

### Planned
- Complete LLM report validation.
- FastAPI backend integration.
- Streamlit dashboard.
- End-to-end application integration.
- Evaluation on real-world telemetry datasets.
- Real-time telemetry ingestion.

## Limitations

- Current experiments use synthetic telemetry generated by a custom simulator.
- High scores on synthetic data do not establish real-world generalization.
- Root-cause and impact predictions require independent verification.
- LLM-generated explanations and recommendations must be checked against available evidence.
- Production deployment and real-time monitoring are future development goals.

## Future Scope

- Real-time microservices monitoring.
- Improved anomaly detection and RCA.
- Intelligent incident prioritization.
- Automated incident investigation workflows.
- Interactive incident visualization.
- Integration with production observability platforms.

## Author

**Savyasachin Pandey**

---

*This project is developed for learning, experimentation, and research purposes. Features and documentation may evolve during development.*