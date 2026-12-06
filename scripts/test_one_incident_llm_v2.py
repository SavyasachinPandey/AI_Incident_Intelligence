
import json
import time
from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FUSION_FILE = (
    PROJECT_ROOT
    / "outputs/experiments/evidence_fusion_v2_corrected"
    / "evidence_fusion_all_splits.csv"
)

RCA_FILE = (
    PROJECT_ROOT
    / "outputs/experiments/rca_v2_corrected"
    / "rca_test_predictions.csv"
)

PROPAGATION_FILE = (
    PROJECT_ROOT
    / "outputs/experiments/failure_propagation_v2_corrected"
    / "failure_propagation_test_requests.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/experiments/llm_explanations_v2_single_test"
)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
MODEL_NAME = "qwen2.5:3b"


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):
    try:
        if pd.isna(value):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def safe_bool(value):
    if pd.isna(value):
        return False

    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")

    return bool(value)


def parse_services(value):
    if value is None or pd.isna(value):
        return []

    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]

    value = str(value).strip()

    if not value:
        return []

    return [
        item.strip()
        for item in value.split("|")
        if item.strip()
    ]


def call_ollama(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 700,
        },
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=240,
    )

    response.raise_for_status()

    data = response.json()

    explanation = data.get("response", "").strip()

    if not explanation:
        raise RuntimeError("Ollama returned an empty explanation.")

    return explanation


def check_ollama():
    response = requests.get(
        OLLAMA_TAGS_URL,
        timeout=15,
    )

    response.raise_for_status()

    models = [
        item["name"]
        for item in response.json().get("models", [])
    ]

    if MODEL_NAME not in models:
        raise RuntimeError(
            f"Model {MODEL_NAME} not found. Available: {models}"
        )


def prepare_evidence(fusion_group, predicted_root):
    evidence = []

    for _, row in fusion_group.iterrows():

        service = str(row["service"])

        item = {
            "service": service,
            "is_predicted_root": service == predicted_root,
            "logs": {
                "available": safe_bool(row["logs_available"]),
                "predicted_anomaly": safe_int(row["logs_predicted"]),
                "probability": safe_float(row["logs_probability"]),
            },
            "metrics": {
                "available": safe_bool(row["metrics_available"]),
                "predicted_anomaly": safe_int(row["metrics_predicted"]),
                "probability": safe_float(row["metrics_probability"]),
            },
            "traces": {
                "available": safe_bool(row["traces_available"]),
                "predicted_anomaly": safe_int(row["traces_predicted"]),
                "probability": safe_float(row["traces_probability"]),
            },
            "fusion": {
                "score": safe_float(row["fusion_score"]),
                "positive_votes": safe_int(row["positive_votes"]),
                "available_modalities": safe_int(
                    row["available_modalities"]
                ),
                "predicted_anomaly": safe_int(row["fused_anomaly"]),
            },
        }

        evidence.append(item)

    return evidence


def build_llm_prompt(incident):
    return f"""
You are a careful Site Reliability Engineering analyst.

Your task is to explain possible technical reasons and recommend
safe investigation steps for a predicted microservices incident.

IMPORTANT EVIDENCE RULES:

1. predicted_anomaly = 1 means an anomaly was detected.
2. predicted_anomaly = 0 means no anomaly was detected by that modality.
3. Never describe a modality with predicted_anomaly = 0 as anomalous.
4. Do not invent CPU values, memory values, latency values,
   error messages, timestamps, or technical events.
5. The predicted root service is an ML prediction, not confirmed truth.
6. Do not claim that one service definitely caused another service's failure.
7. Predicted impacted services are model/topology predictions.
8. Do not recommend restarting services without evidence that
   restarting is necessary.
9. Prefer investigation and verification over speculative fixes.
10. If the available evidence is insufficient, explicitly say so.

INCIDENT:

Request ID: {incident['request_id']}

Predicted root service: {incident['predicted_root']}

Root cause model probability: {incident['root_probability']:.4f}

Predicted impacted services:
{json.dumps(incident['predicted_impacted_services'])}

Observed evidence:
{json.dumps(incident['evidence'], indent=2)}

Generate ONLY these two sections:

5. POSSIBLE TECHNICAL REASON
Explain what the observed evidence may indicate.
Clearly distinguish facts from hypotheses.
Do not contradict any modality prediction.

6. RECOMMENDED INVESTIGATION AND ACTIONS
Give 3 to 5 practical, safe investigation steps.
Focus on checking logs, metrics, traces, dependencies,
and service health where relevant.
Do not assume a fix is required.

Use simple professional English.
Keep the explanation concise.
"""


def build_deterministic_report(incident, llm_explanation):
    lines = []

    lines.append("1. INCIDENT SUMMARY")
    lines.append(
        f"Request {incident['request_id']} has been flagged "
        "for investigation."
    )
    lines.append(
        f"The predicted root service is {incident['predicted_root']}."
    )
    lines.append("")

    lines.append("2. PREDICTED ROOT CAUSE")
    lines.append(
        f"Predicted root service: {incident['predicted_root']}"
    )
    lines.append(
        "Root cause model probability: "
        f"{incident['root_probability']:.4f}"
    )
    lines.append(
        "This probability is a model output, not proof that "
        "the service is the actual cause."
    )
    lines.append("")

    lines.append("3. OBSERVED EVIDENCE")

    for item in incident["evidence"]:
        service = item["service"]

        lines.append(f"\nService: {service}")

        if item["is_predicted_root"]:
            lines.append("Role: Predicted root service")

        for modality in ("logs", "metrics", "traces"):
            data = item[modality]

            if not data["available"]:
                lines.append(f"{modality.title()}: Not available")
                continue

            status = (
                "Anomaly detected"
                if data["predicted_anomaly"] == 1
                else "No anomaly detected"
            )

            lines.append(
                f"{modality.title()}: {status}; "
                f"probability={data['probability']:.4f}"
            )

        fusion = item["fusion"]

        fusion_status = (
            "Anomaly detected"
            if fusion["predicted_anomaly"] == 1
            else "No anomaly detected"
        )

        lines.append(
            f"Evidence fusion: {fusion_status}; "
            f"score={fusion['score']:.4f}; "
            f"positive votes={fusion['positive_votes']}; "
            f"available modalities={fusion['available_modalities']}"
        )

    lines.append("")

    lines.append("4. POSSIBLE SERVICE IMPACT")

    impacted = incident["predicted_impacted_services"]

    if impacted:
        lines.append(
            "Predicted impacted services: " + ", ".join(impacted)
        )
    else:
        lines.append(
            "No impacted services were identified by the "
            "failure propagation module."
        )

    lines.append(
        "These are predicted impacts and should be verified "
        "using operational telemetry."
    )

    lines.append("")
    lines.append(llm_explanation.strip())
    lines.append("")

    lines.append("7. CONFIDENCE AND LIMITATIONS")
    lines.append(
        f"The RCA model assigned a probability of "
        f"{incident['root_probability']:.4f} "
        f"to the predicted root service."
    )
    lines.append(
        "This is a model probability, not a guarantee of correctness."
    )
    lines.append(
        "The explanation is generated from the supplied model "
        "predictions and telemetry evidence."
    )
    lines.append(
        "Anomalies and service impacts require verification "
        "against actual system behavior."
    )
    lines.append(
        "The possible technical reason is a hypothesis, "
        "not a confirmed root cause."
    )

    return "\n".join(lines)


def main():
    print("=" * 72)
    print("SINGLE INCIDENT LLM EXPLANATION TEST - CORRECTED")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (FUSION_FILE, RCA_FILE, PROPAGATION_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    fusion = pd.read_csv(FUSION_FILE)
    rca = pd.read_csv(RCA_FILE)
    propagation = pd.read_csv(PROPAGATION_FILE)

    fusion = fusion[fusion["split"] == "test"].copy()
    rca = rca[rca["split"] == "test"].copy()

    print("Fusion test rows:", len(fusion))
    print("RCA test rows:", len(rca))

    print("\nChecking Ollama connection...")
    check_ollama()

    print("Ollama connection: PASS")
    print("Model:", MODEL_NAME)

    propagation_by_id = propagation.set_index(
        "request_id"
    ).to_dict(orient="index")

    incidents = []

    for request_id, group in rca.groupby(
        "request_id", sort=False
    ):

        positive = group[
            group["predicted_root_cause"] == 1
        ]

        if positive.empty:
            continue

        selected = positive.sort_values(
            "root_cause_probability",
            ascending=False,
        ).iloc[0]

        predicted_root = str(selected["service"])

        fusion_group = fusion[
            fusion["request_id"] == request_id
        ]

        if fusion_group.empty:
            raise ValueError(
                f"Missing fusion evidence for request: {request_id}"
            )

        evidence = prepare_evidence(
            fusion_group,
            predicted_root,
        )

        propagation_result = propagation_by_id.get(
            request_id, {}
        )

        impacted_text = propagation_result.get(
            "predicted_impacted_services", ""
        )

        predicted_impacted = parse_services(impacted_text)

        incidents.append({
            "request_id": str(request_id),
            "predicted_root": predicted_root,
            "root_probability": safe_float(
                selected["root_cause_probability"]
            ),
            "predicted_impacted_services": predicted_impacted,
            "evidence": evidence,
        })

    print("\nTotal predicted incidents available:", len(incidents))

    if not incidents:
        raise RuntimeError("No predicted incidents found.")

    # Test exactly one incident.
    incident = incidents[0]

    print("\nSelected request:", incident["request_id"])
    print("Predicted root:", incident["predicted_root"])
    print(
        "Root probability:",
        round(incident["root_probability"], 4),
    )
    print(
        "Predicted impacted services:",
        incident["predicted_impacted_services"],
    )

    prompt = build_llm_prompt(incident)

    print("\nSending focused evidence to Qwen 2.5 3B...")

    start_time = time.time()

    llm_explanation = call_ollama(prompt)

    elapsed = round(time.time() - start_time, 2)

    report = build_deterministic_report(
        incident,
        llm_explanation,
    )

    result = {
        "request_id": incident["request_id"],
        "predicted_root": incident["predicted_root"],
        "root_probability": incident["root_probability"],
        "predicted_impacted_services": incident[
            "predicted_impacted_services"
        ],
        "evidence": incident["evidence"],
        "llm_model": MODEL_NAME,
        "generation_status": "success",
        "generation_time_seconds": elapsed,
        "llm_generated_sections": llm_explanation,
        "complete_report": report,
    }

    json_path = OUTPUT_DIR / "single_incident_explanation.json"
    report_path = OUTPUT_DIR / "single_incident_report.txt"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("AI INCIDENT ANALYSIS REPORT\n")
        file.write("=" * 72 + "\n\n")
        file.write(report)
        file.write("\n")

    print("\n" + "=" * 72)
    print("GENERATED INCIDENT EXPLANATION")
    print("=" * 72)
    print(report)

    print("\n" + "=" * 72)
    print("SINGLE INCIDENT TEST COMPLETED")
    print("=" * 72)

    print("Generation time:", elapsed, "seconds")
    print("JSON report:", json_path)
    print("Text report:", report_path)


if __name__ == "__main__":
    main()
