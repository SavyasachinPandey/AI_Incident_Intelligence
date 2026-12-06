from pathlib import Path
import json
import math
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "experiments" / "logs_v2_corrected" / "processed"
OUT = ROOT / "outputs" / "experiments" / "evidence_fusion_v2_corrected"
OUT.mkdir(parents=True, exist_ok=True)

splits = pd.read_csv(DATA / "request_splits_v2.csv")
split_map = splits.set_index("request_id")["split"]

specs = {
    "logs": ("logs_metadata.csv", ROOT / "outputs/experiments/evidence_fusion_v2_corrected/modality_predictions/logs_predictions_all_splits.csv"),
    "metrics": ("metrics_metadata.csv", ROOT / "outputs/experiments/evidence_fusion_v2_corrected/modality_predictions/metrics_predictions_all_splits.csv"),
    "traces": ("traces_metadata.csv", ROOT / "outputs/experiments/evidence_fusion_v2_corrected/modality_predictions/traces_predictions_all_splits.csv"),
}

frames = []
label_frames = []
for modality, (metadata_name, prediction_path) in specs.items():
    metadata = pd.read_csv(DATA / metadata_name)
    metadata = metadata.reset_index(drop=True)
    metadata["split"] = metadata["request_id"].map(split_map)
    predictions = pd.read_csv(prediction_path).reset_index(drop=True)

    if len(metadata) != len(predictions):
        raise ValueError(f"{modality}: metadata/prediction row count mismatch")
    if not (metadata["anomaly_label"].to_numpy() == predictions["actual_anomaly"].to_numpy()).all(): 
        raise ValueError(f"{modality}: row order or actual-label mismatch")

    required = ["request_id", "service", "scenario_id", "scenario_type",
                "root_cause_label", "impact_label", "anomaly_label"]
    missing = [c for c in required if c not in metadata.columns]
    if missing:
        raise ValueError(f"{modality}: missing metadata columns {missing}")

    if not (metadata["split"].to_numpy() == predictions["split"].to_numpy()).all():
        raise ValueError(f"{modality}: split alignment mismatch")

    combined = metadata[["request_id", "service"]].copy()
    combined["split"] = predictions["split"].to_numpy()
    combined["probability"] = predictions["anomaly_probability"].astype(float)
    combined["predicted"] = predictions["predicted_anomaly"].astype(int)
    combined["actual"] = predictions["actual_anomaly"].astype(int)
    grouped = combined.groupby(["request_id", "service", "split"], as_index=False).agg(
        probability=("probability", "max"),
        predicted=("predicted", "max"),
        actual=("actual", "max"),
        record_count=("actual", "size"),
    )
    grouped = grouped.rename(columns={
        "probability": f"{modality}_probability",
        "predicted": f"{modality}_predicted",
        "actual": f"{modality}_actual",
        "record_count": f"{modality}_record_count",
    })
    frames.append(grouped)

    labels = metadata[["request_id", "service", "split", "scenario_id", "scenario_type",
                       "root_cause_label", "impact_label", "anomaly_label"]].copy()
    label_frames.append(labels)

# Join model evidence by request and service.
fusion = frames[0]
for frame in frames[1:]:
    fusion = fusion.merge(frame, on=["request_id", "service", "split"], how="outer", validate="one_to_one")

# Build evaluation labels separately from model predictions.
all_labels = pd.concat(label_frames, ignore_index=True)
truth = all_labels.groupby(["request_id", "service", "split"], as_index=False).agg(
    scenario_id=("scenario_id", "first"),
    scenario_type=("scenario_type", "first"),
    actual_anomaly_any=("anomaly_label", "max"),
    actual_root_cause=("root_cause_label", "max"),
    actual_impacted=("impact_label", "max"),
)
fusion = fusion.merge(truth, on=["request_id", "service", "split"], how="left", validate="one_to_one")

modalities = ["logs", "metrics", "traces"]
for modality in modalities:
    fusion[f"{modality}_available"] = fusion[f"{modality}_record_count"].notna().astype(int)
    fusion[f"{modality}_predicted"] = fusion[f"{modality}_predicted"].fillna(0).astype(int)
    fusion[f"{modality}_probability"] = fusion[f"{modality}_probability"].fillna(0.0)

fusion["available_modalities"] = fusion[[f"{m}_available" for m in modalities]].sum(axis=1)
fusion["positive_votes"] = fusion[[f"{m}_predicted" for m in modalities]].sum(axis=1)
fusion["fusion_score"] = (
    fusion[[f"{m}_probability" for m in modalities]].sum(axis=1)
    / fusion["available_modalities"].replace(0, 1)
)
# Majority vote across modalities that actually have records for this request/service.
fusion["required_votes"] = (fusion["available_modalities"] // 2) + 1
fusion["fused_anomaly"] = (
    (fusion["available_modalities"] > 0) &
    (fusion["positive_votes"] >= fusion["required_votes"])
).astype(int)

fusion = fusion.sort_values(["split", "request_id", "service"]).reset_index(drop=True)
csv_path = OUT / "evidence_fusion_all_splits.csv"
fusion.to_csv(csv_path, index=False)

evaluation = fusion.loc[fusion["split"] == "test"].copy()
y_true = evaluation["actual_anomaly_any"].astype(int)
y_pred = evaluation["fused_anomaly"].astype(int)
metrics = {
    "test_requests": int(evaluation["request_id"].nunique()),
    "request_service_rows": int(len(evaluation)),
    "modalities": modalities,
    "fusion_rule": "majority vote across available modality predictions; ties are not positive",
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    "actual_anomaly_service_rows": int(y_true.sum()),
    "fused_anomaly_service_rows": int(y_pred.sum()),
    "root_cause_service_rows": int(evaluation["actual_root_cause"].sum()),
    "impacted_service_rows": int(evaluation["actual_impacted"].sum()),
    "scenario_report": {},
}
for scenario, group in evaluation.groupby("scenario_type"):
    metrics["scenario_report"][str(scenario)] = {
        "requests": int(group["request_id"].nunique()),
        "service_rows": int(len(group)),
        "actual_anomaly_services": int(group["actual_anomaly_any"].sum()),
        "fused_anomaly_services": int(group["fused_anomaly"].sum()),
        "root_cause_services": int(group["actual_root_cause"].sum()),
        "impacted_services": int(group["actual_impacted"].sum()),
    }

summary_path = OUT / "evidence_fusion_summary.json"
summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("=" * 65)
print("CORRECTED MULTI-MODAL EVIDENCE FUSION")
print("=" * 65)
print("Alignment checks: PASS for logs, metrics, traces")
print("Test requests:", metrics["test_requests"])
print("Request-service rows:", metrics["request_service_rows"])
print("Fusion rule:", metrics["fusion_rule"])
print("Accuracy:", round(metrics["accuracy"], 4))
print("Precision:", round(metrics["precision"], 4))
print("Recall:", round(metrics["recall"], 4))
print("F1:", round(metrics["f1"], 4))
print("Confusion matrix:", metrics["confusion_matrix"])
print("Scenario report:")
for scenario, result in metrics["scenario_report"].items():
    print(f"  {scenario}: requests={result['requests']}, actual_anomaly_services={result['actual_anomaly_services']}, fused_anomaly_services={result['fused_anomaly_services']}, root_causes={result['root_cause_services']}, impacted={result['impacted_services']}")
print("Saved:", csv_path)
print("Saved:", summary_path)
