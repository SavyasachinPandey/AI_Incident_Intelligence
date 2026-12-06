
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
    / "outputs/experiments/llm_explanations_v2_corrected"
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


def call_ollama(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 450,
        },
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180,
    )

    response.raise_for_status()

    result = response.json()
    return result.get("response", "").strip()


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def build_prompt(incident):
    evidence = incident["evidence"]

    return f"""
You are an AI Site Reliability Engineering incident analyst.

Analyze the following detected microservices incident.

IMPORTANT RULES:
1. Use only the supplied evidence.
2. Do not invent logs, metrics, services, or technical events.
3. Treat the predicted root cause as a model prediction, not guaranteed truth.
4. Clearly distinguish observed evidence from possible explanations.
5. If evidence is insufficient, explicitly say so.
6. Do not claim that you have fixed the incident.
7. Write in simple, professional English.

INCIDENT INFORMATION:

Request ID: {incident['request_id']}
Predicted root cause service: {incident['predicted_root']}
Root cause model probability: {incident['root_probability']:.4f}

Impacted services predicted by topology:
{incident['predicted_impacted_services']}

Observed modality evidence:
{json.dumps(evidence, indent=2)}

Failure propagation evaluation information:
Impact precision: {incident['impact_precision']:.4f}
Impact recall: {incident['impact_recall']:.4f}
Impact F1: {incident['impact_f1']:.4f}

Generate the following sections:

1. INCIDENT SUMMARY
Explain what was detected.

2. PREDICTED ROOT CAUSE
Explain which service is predicted as the root cause and why.

3. EVIDENCE
Describe the available logs, metrics, and traces evidence.
Mention unavailable evidence where applicable.

4. SERVICE IMPACT
Explain which dependent services may be affected.

5. POSSIBLE TECHNICAL REASON
Give a cautious explanation based only on available evidence.

6. RECOMMENDED ACTIONS
Give 3-5 practical investigation or remediation steps.

7. CONFIDENCE AND LIMITATIONS
Explain that this is an ML-assisted prediction and not a confirmed diagnosis.

Return clear headings and concise bullet points.
"""


def main():
    print("=" * 72)
    print("LLM-POWERED INCIDENT EXPLANATION")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # 1. Load input files
    # -----------------------------------------------------
    fusion = pd.read_csv(FUSION_FILE)
    rca = pd.read_csv(RCA_FILE)
    propagation = pd.read_csv(PROPAGATION_FILE)

    fusion = fusion[fusion["split"] == "test"].copy()
    rca = rca[rca["split"] == "test"].copy()

    print("Fusion rows:", len(fusion))
    print("RCA rows:", len(rca))
    print("Propagation requests:", len(propagation))

    # -----------------------------------------------------
    # 2. Verify Ollama availability
    # -----------------------------------------------------
    print("\nChecking Ollama connection...")

    tags_response = requests.get(
        "http://localhost:11434/api/tags",
        timeout=15,
    )
    tags_response.raise_for_status()

    available_models = [
        item["name"]
        for item in tags_response.json().get("models", [])
    ]

    if MODEL_NAME not in available_models:
        raise RuntimeError(
            f"{MODEL_NAME} is not available. "
            f"Available models: {available_models}"
        )

    print("Ollama connection: PASS")
    print("Model:", MODEL_NAME)

    # -----------------------------------------------------
    # 3. Prepare incidents
    # -----------------------------------------------------
    propagation_by_id = propagation.set_index("request_id").to_dict(
        orient="index"
    )

    incidents = []

    for request_id, group in rca.groupby("request_id", sort=False):

        positive = group[group["predicted_root_cause"] == 1]

        # No predicted root means no incident explanation.
        if positive.empty:
            continue

        selected = positive.sort_values(
            "root_cause_probability",
            ascending=False,
        ).iloc[0]

        predicted_root = selected["service"]
        root_probability = safe_float(
            selected["root_cause_probability"]
        )

        fusion_group = fusion[
            fusion["request_id"] == request_id
        ]

        if fusion_group.empty:
            raise ValueError(
                f"Missing fusion evidence for {request_id}"
            )

        evidence = []

        for _, row in fusion_group.iterrows():

            service = row["service"]

            if service != predicted_root and safe_float(
                row["fused_anomaly"]
            ) == 0:
                continue

            evidence.append({
                "service": service,
                "is_predicted_root": service == predicted_root,
                "logs": {
                    "available": bool(row["logs_available"]),
                    "anomaly_probability": safe_float(
                        row["logs_probability"]
                    ),
                    "predicted_anomaly": int(
                        row["logs_predicted"]
                    ),
                },
                "metrics": {
                    "available": bool(row["metrics_available"]),
                    "anomaly_probability": safe_float(
                        row["metrics_probability"]
                    ),
                    "predicted_anomaly": int(
                        row["metrics_predicted"]
                    ),
                },
                "traces": {
                    "available": bool(row["traces_available"]),
                    "anomaly_probability": safe_float(
                        row["traces_probability"]
                    ),
                    "predicted_anomaly": int(
                        row["traces_predicted"]
                    ),
                },
                "fusion": {
                    "anomaly_score": safe_float(row["fusion_score"]),
                    "positive_votes": int(row["positive_votes"]),
                    "available_modalities": int(
                        row["available_modalities"]
                    ),
                    "predicted_anomaly": int(row["fused_anomaly"]),
                },
            })

        propagation_result = propagation_by_id.get(
            request_id, {}
        )

        impacted_text = propagation_result.get(
            "predicted_impacted_services", ""
        )

        predicted_impacted = (
            str(impacted_text).split("|")
            if pd.notna(impacted_text) and str(impacted_text).strip()
            else []
        )

        incidents.append({
            "request_id": request_id,
            "predicted_root": predicted_root,
            "root_probability": root_probability,
            "predicted_impacted_services": predicted_impacted,
            "impact_precision": safe_float(
                propagation_result.get("impact_precision")
            ),
            "impact_recall": safe_float(
                propagation_result.get("impact_recall")
            ),
            "impact_f1": safe_float(
                propagation_result.get("impact_f1")
            ),
            "evidence": evidence,
        })

    print("\nPredicted incidents:", len(incidents))

    # -----------------------------------------------------
    # 4. Generate LLM explanations
    # -----------------------------------------------------
    results = []

    for index, incident in enumerate(incidents, start=1):

        print(
            f"\n[{index}/{len(incidents)}] "
            f"Explaining request: {incident['request_id']}"
        )

        print("Predicted root:", incident["predicted_root"])

        prompt = build_prompt(incident)

        try:
            start_time = time.time()
            explanation = call_ollama(prompt)
            elapsed = round(time.time() - start_time, 2)

            if not explanation:
                raise ValueError("Empty LLM response")

            status = "success"

            print("Explanation generated in", elapsed, "seconds")

        except Exception as error:
            explanation = ""
            elapsed = None
            status = "failed"

            print("LLM error:", str(error))

        results.append({
            "request_id": incident["request_id"],
            "predicted_root": incident["predicted_root"],
            "root_probability": incident["root_probability"],
            "predicted_impacted_services": "|".join(
                incident["predicted_impacted_services"]
            ),
            "impact_precision": incident["impact_precision"],
            "impact_recall": incident["impact_recall"],
            "impact_f1": incident["impact_f1"],
            "llm_model": MODEL_NAME,
            "generation_status": status,
            "generation_time_seconds": elapsed,
            "explanation": explanation,
        })

        # Save progress after each incident so completed
        # explanations are preserved if a later request fails.
        pd.DataFrame(results).to_csv(
            OUTPUT_DIR / "incident_explanations.csv",
            index=False,
        )

        with open(
            OUTPUT_DIR / "incident_explanations.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

    # -----------------------------------------------------
    # 5. Final summary
    # -----------------------------------------------------
    successful = sum(
        item["generation_status"] == "success"
        for item in results
    )

    failed = len(results) - successful

    summary = {
        "model": MODEL_NAME,
        "evaluation_split": "test",
        "total_predicted_incidents": len(incidents),
        "successful_explanations": successful,
        "failed_explanations": failed,
        "success_rate": round(
            successful / len(incidents), 4
        ) if incidents else 0.0,
        "outputs": [
            "incident_explanations.csv",
            "incident_explanations.json",
            "llm_explanation_summary.json",
        ],
    }

    with open(
        OUTPUT_DIR / "llm_explanation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 72)
    print("LLM EXPLANATION SUMMARY")
    print("=" * 72)

    print("Total predicted incidents:", len(incidents))
    print("Successful explanations:", successful)
    print("Failed explanations:", failed)
    print("Success rate:", summary["success_rate"])

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nLLM INCIDENT EXPLANATION COMPLETED")


if __name__ == "__main__":
    main()
