
import json
from pathlib import Path

import networkx as nx
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from simulator.core.topology_v2 import load_topology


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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/experiments/failure_propagation_v2_corrected"
)


def calculate_binary_metrics(actual, predicted):
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "precision": round(
            float(precision_score(actual, predicted, zero_division=0)), 4
        ),
        "recall": round(
            float(recall_score(actual, predicted, zero_division=0)), 4
        ),
        "f1": round(float(f1_score(actual, predicted, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).tolist(),
    }


def main():
    print("=" * 72)
    print("CORRECTED FAILURE PROPAGATION ANALYSIS")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load corrected test data
    # ---------------------------------------------------------
    fusion = pd.read_csv(FUSION_FILE)
    rca = pd.read_csv(RCA_FILE)

    required_fusion = {
        "request_id",
        "service",
        "split",
        "actual_root_cause",
        "actual_impacted",
    }

    required_rca = {
        "request_id",
        "service",
        "split",
        "actual_root_cause",
        "root_cause_probability",
        "predicted_root_cause",
    }

    if not required_fusion.issubset(fusion.columns):
        raise ValueError(
            f"Missing fusion columns: {required_fusion - set(fusion.columns)}"
        )

    if not required_rca.issubset(rca.columns):
        raise ValueError(
            f"Missing RCA columns: {required_rca - set(rca.columns)}"
        )

    fusion = fusion[fusion["split"] == "test"].copy()
    rca = rca[rca["split"] == "test"].copy()

    if fusion.empty or rca.empty:
        raise ValueError("Test data is empty.")

    if fusion.duplicated(["request_id", "service"]).any():
        raise ValueError("Duplicate request-service rows in fusion data.")

    if rca.duplicated(["request_id", "service"]).any():
        raise ValueError("Duplicate request-service rows in RCA predictions.")

    fusion_keys = set(zip(fusion.request_id, fusion.service))
    rca_keys = set(zip(rca.request_id, rca.service))

    if fusion_keys != rca_keys:
        raise ValueError("Fusion and RCA request-service rows do not align.")

    fusion_requests = set(fusion["request_id"])
    rca_requests = set(rca["request_id"])

    if fusion_requests != rca_requests:
        raise ValueError("Fusion and RCA request IDs do not match.")

    service_counts = fusion.groupby("request_id")["service"].nunique()

    if not (service_counts == 5).all():
        raise ValueError("Every request must contain exactly 5 services.")

    print(f"Fusion test rows : {len(fusion)}")
    print(f"RCA test rows    : {len(rca)}")
    print(f"Test requests    : {len(fusion_requests)}")
    print("Data alignment   : PASS")

    # ---------------------------------------------------------
    # 2. Load service dependency topology
    # ---------------------------------------------------------
    config, graph = load_topology()

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Service topology must be a DAG.")

    available_services = set(fusion["service"].unique())

    if not available_services.issubset(set(graph.nodes)):
        raise ValueError("Some dataset services are missing from topology.")

    print(f"Topology services: {len(graph.nodes)}")
    print("Topology validation: PASS")

    # ---------------------------------------------------------
    # 3. Prepare request-level ground truth and predictions
    # ---------------------------------------------------------
    request_results = []
    service_results = []

    for request_id, group in rca.groupby("request_id", sort=False):

        group = group.copy()
        truth_group = fusion[fusion["request_id"] == request_id].copy()

        actual_roots = group.loc[
            group["actual_root_cause"] == 1, "service"
        ].tolist()

        actual_impacted = set(
            truth_group.loc[
                truth_group["actual_impacted"] == 1, "service"
            ].tolist()
        )

        if len(actual_roots) > 1:
            raise ValueError(
                f"Multiple actual root causes for request {request_id}"
            )

        actual_root = actual_roots[0] if actual_roots else None

        # Select the highest-probability service among RCA-positive
        # predictions. If no service is predicted positive, root is None.
        positive_roots = group[group["predicted_root_cause"] == 1]

        predicted_root = None

        if not positive_roots.empty:
            selected = positive_roots.sort_values(
                "root_cause_probability", ascending=False
            ).iloc[0]

            predicted_root = selected["service"]

        # The topology uses service -> dependency edges.
        # Ancestors of the failed service are its upstream dependents.
        predicted_impacted = set()

        if predicted_root is not None:
            predicted_impacted = (
                nx.ancestors(graph, predicted_root)
                & set(group["service"])
            )

        # Root-cause evaluation
        actual_has_root = actual_root is not None
        predicted_has_root = predicted_root is not None

        root_detected_correctly = (
            actual_has_root and predicted_has_root
        )

        root_identified_correctly = (
            actual_has_root
            and predicted_has_root
            and actual_root == predicted_root
        )

        # Impact evaluation
        impact_tp = len(actual_impacted & predicted_impacted)
        impact_fp = len(predicted_impacted - actual_impacted)
        impact_fn = len(actual_impacted - predicted_impacted)

        impact_precision = (
            impact_tp / (impact_tp + impact_fp)
            if impact_tp + impact_fp else 0.0
        )

        impact_recall = (
            impact_tp / (impact_tp + impact_fn)
            if impact_tp + impact_fn else 0.0
        )

        impact_f1 = (
            2 * impact_precision * impact_recall
            / (impact_precision + impact_recall)
            if impact_precision + impact_recall else 0.0
        )

        request_results.append({
            "request_id": request_id,
            "actual_root": actual_root,
            "predicted_root": predicted_root,
            "root_detected_correctly": int(root_detected_correctly),
            "root_identified_correctly": int(root_identified_correctly),
            "actual_impacted_services": "|".join(sorted(actual_impacted)),
            "predicted_impacted_services": "|".join(
                sorted(predicted_impacted)
            ),
            "impact_tp": impact_tp,
            "impact_fp": impact_fp,
            "impact_fn": impact_fn,
            "impact_precision": round(impact_precision, 4),
            "impact_recall": round(impact_recall, 4),
            "impact_f1": round(impact_f1, 4),
            "exact_impact_match": int(
                actual_impacted == predicted_impacted
            ),
        })

        # One row per service for detailed inspection
        for _, row in group.iterrows():
            service = row["service"]

            service_results.append({
                "request_id": request_id,
                "service": service,
                "actual_root_cause": int(row["actual_root_cause"]),
                "root_cause_probability": float(
                    row["root_cause_probability"]
                ),
                "predicted_root_cause": int(
                    row["predicted_root_cause"]
                ),
                "actual_impacted": int(
                    truth_group.loc[
                        truth_group["service"] == service,
                        "actual_impacted"
                    ].iloc[0]
                ),
                "predicted_impacted": int(
                    service in predicted_impacted
                ),
                "selected_predicted_root": int(
                    service == predicted_root
                ),
            })

    # ---------------------------------------------------------
    # 4. Calculate overall root-cause metrics
    # ---------------------------------------------------------
    requests_df = pd.DataFrame(request_results)
    services_df = pd.DataFrame(service_results)

    incident_requests = requests_df[
        requests_df["actual_root"].notna()
    ]

    normal_requests = requests_df[
        requests_df["actual_root"].isna()
    ]

    incident_count = len(incident_requests)

    root_detection_recall = (
        float(incident_requests["root_detected_correctly"].mean())
        if incident_count else 0.0
    )

    root_identification_accuracy = (
        float(incident_requests["root_identified_correctly"].mean())
        if incident_count else 0.0
    )

    detected_incidents = incident_requests[
        incident_requests["predicted_root"].notna()
    ]

    conditional_root_accuracy = (
        float(detected_incidents["root_identified_correctly"].mean())
        if len(detected_incidents) else 0.0
    )

    normal_false_root_count = int(
        normal_requests["predicted_root"].notna().sum()
    )

    # ---------------------------------------------------------
    # 5. Calculate aggregate impact metrics
    # ---------------------------------------------------------
    total_tp = int(requests_df["impact_tp"].sum())
    total_fp = int(requests_df["impact_fp"].sum())
    total_fn = int(requests_df["impact_fn"].sum())

    impact_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    impact_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    impact_f1 = (
        2 * impact_precision * impact_recall
        / (impact_precision + impact_recall)
        if impact_precision + impact_recall else 0.0
    )

    summary = {
        "evaluation": "held_out_test_split",
        "test_requests": int(len(requests_df)),
        "test_service_rows": int(len(services_df)),
        "incident_requests": int(incident_count),
        "normal_requests": int(len(normal_requests)),

        "root_cause": {
            "detection_recall": round(root_detection_recall, 4),
            "identification_accuracy_all_incidents": round(
                root_identification_accuracy, 4
            ),
            "identification_accuracy_when_detected": round(
                conditional_root_accuracy, 4
            ),
            "correctly_detected_incidents": int(
                incident_requests["root_detected_correctly"].sum()
            ),
            "correctly_identified_roots": int(
                incident_requests["root_identified_correctly"].sum()
            ),
            "normal_requests_with_false_root": normal_false_root_count,
        },

        "failure_propagation": {
            "micro_precision": round(impact_precision, 4),
            "micro_recall": round(impact_recall, 4),
            "micro_f1": round(impact_f1, 4),
            "true_positive": total_tp,
            "false_positive": total_fp,
            "false_negative": total_fn,
            "exact_impact_match_requests": int(
                requests_df["exact_impact_match"].sum()
            ),
            "exact_impact_match_rate": round(
                float(requests_df["exact_impact_match"].mean()), 4
            ),
            "mean_request_impact_f1": round(
                float(requests_df["impact_f1"].mean()), 4
            ),
        },

        "topology": {
            "services": sorted(graph.nodes),
            "edges": int(graph.number_of_edges()),
        },
    }

    # ---------------------------------------------------------
    # 6. Save outputs
    # ---------------------------------------------------------
    requests_path = OUTPUT_DIR / "failure_propagation_test_requests.csv"
    services_path = OUTPUT_DIR / "failure_propagation_test_services.csv"
    summary_path = OUTPUT_DIR / "failure_propagation_summary.json"

    requests_df.to_csv(requests_path, index=False)
    services_df.to_csv(services_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # ---------------------------------------------------------
    # 7. Display results
    # ---------------------------------------------------------
    print("\n" + "=" * 72)
    print("ROOT CAUSE EVALUATION")
    print("=" * 72)

    print(f"Incident requests              : {incident_count}")
    print(
        f"Root detection recall          : "
        f"{root_detection_recall:.4f}"
    )
    print(
        f"Root identification accuracy  : "
        f"{root_identification_accuracy:.4f}"
    )
    print(
        f"Identification when detected  : "
        f"{conditional_root_accuracy:.4f}"
    )
    print(f"Normal requests with false root: {normal_false_root_count}")

    print("\n" + "=" * 72)
    print("FAILURE PROPAGATION EVALUATION")
    print("=" * 72)

    print(f"Impact precision : {impact_precision:.4f}")
    print(f"Impact recall    : {impact_recall:.4f}")
    print(f"Impact F1        : {impact_f1:.4f}")
    print(f"Exact impact match: {summary['failure_propagation']['exact_impact_match_rate']:.4f}")

    print("\n" + "=" * 72)
    print("SAMPLE REQUEST RESULTS")
    print("=" * 72)

    print(
        requests_df[
            [
                "request_id",
                "actual_root",
                "predicted_root",
                "impact_precision",
                "impact_recall",
                "impact_f1",
                "exact_impact_match",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nSaved outputs:")
    print(requests_path)
    print(services_path)
    print(summary_path)

    print("\nFAILURE PROPAGATION ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
