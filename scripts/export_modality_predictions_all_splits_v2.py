from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "experiments" / "logs_v2_corrected" / "processed"
OUT = ROOT / "outputs" / "experiments" / "evidence_fusion_v2_corrected" / "modality_predictions"
OUT.mkdir(parents=True, exist_ok=True)

splits = pd.read_csv(DATA / "request_splits_v2.csv")
split_map = splits.set_index("request_id")["split"]

specs = {
    "logs": {
        "features": "logs_features.csv",
        "metadata": "logs_metadata.csv",
        "model": ROOT / "models/experiments/logs_v2_corrected/xgboost_logs_anomaly_v2_corrected.joblib",
        "columns": ["service", "cpu_max", "memory_max", "latency_max", "trace_duration_max",
                    "trace_error_count", "trace_degraded_count", "trace_span_count", "message_text"],
        "baseline": ROOT / "outputs/experiments/logs_v2_corrected/xgboost_logs_v2_corrected_test_predictions.csv",
    },
    "metrics": {
        "features": "metrics_features.csv",
        "metadata": "metrics_metadata.csv",
        "model": ROOT / "models/experiments/metrics_v2_corrected/xgboost_metrics_anomaly_v2_corrected.joblib",
        "columns": ["service", "metric_name", "metric_value"],
        "baseline": ROOT / "outputs/experiments/metrics_v2_corrected/xgboost_metrics_v2_corrected_test_predictions.csv",
    },
    "traces": {
        "features": "traces_features.csv",
        "metadata": "traces_metadata.csv",
        "model": ROOT / "models/experiments/traces_v2_corrected/xgboost_traces_with_status_v2.joblib",
        "columns": ["service", "duration_ms", "has_parent_span", "status"],
        "baseline": ROOT / "outputs/experiments/traces_v2_corrected/xgboost_traces_with_status_test_predictions.csv",
    },
}

print("=" * 68)
print("EXPORTING SAVED-MODEL PREDICTIONS FOR ALL DATA SPLITS")
print("=" * 68)

for modality, spec in specs.items():
    feature_path = DATA / spec["features"]
    metadata_path = DATA / spec["metadata"]
    for path in [feature_path, metadata_path, spec["model"]]:
        if not path.exists():
            raise FileNotFoundError(path)

    features = pd.read_csv(feature_path)
    metadata = pd.read_csv(metadata_path)
    if len(features) != len(metadata):
        raise ValueError(f"{modality}: feature/metadata row count mismatch")
    if not set(spec["columns"]).issubset(features.columns):
        raise ValueError(f"{modality}: missing feature columns")

    row_splits = metadata["request_id"].map(split_map)
    if row_splits.isna().any():
        raise ValueError(f"{modality}: request missing from split manifest")

    X = features[spec["columns"]].copy()
    if modality == "logs":
        X["message_text"] = X["message_text"].fillna("").astype(str)
        for col in spec["columns"][1:-1]:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    elif modality == "metrics":
        X["metric_value"] = pd.to_numeric(X["metric_value"], errors="coerce")
    else:
        X["duration_ms"] = pd.to_numeric(X["duration_ms"], errors="coerce")
        X["has_parent_span"] = pd.to_numeric(X["has_parent_span"], errors="coerce")

    model = joblib.load(spec["model"])
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    result = pd.DataFrame({
        "request_id": metadata["request_id"].to_numpy(),
        "actual_anomaly": metadata["anomaly_label"].astype(int).to_numpy(),
        "predicted_anomaly": predictions,
        "anomaly_probability": probabilities,
        "split": row_splits.to_numpy(),
    })

    test = result[result["split"] == "test"].reset_index(drop=True)
    baseline = pd.read_csv(spec["baseline"])
    if len(test) != len(baseline):
        raise ValueError(f"{modality}: test row count differs from saved baseline")
    if not np.array_equal(test["actual_anomaly"].to_numpy(), baseline["actual_anomaly"].to_numpy()):
        raise ValueError(f"{modality}: test actual labels differ from saved baseline")
    if not np.array_equal(test["predicted_anomaly"].to_numpy(), baseline["predicted_anomaly"].to_numpy()):
        raise ValueError(f"{modality}: test predictions differ from saved baseline")
    if not np.allclose(test["anomaly_probability"].to_numpy(), baseline["anomaly_probability"].to_numpy(), atol=1e-7, rtol=1e-6):
        delta = float(np.max(np.abs(test["anomaly_probability"].to_numpy() - baseline["anomaly_probability"].to_numpy())))
        raise ValueError(f"{modality}: test probabilities differ from saved baseline (max delta={delta})")

    output = OUT / f"{modality}_predictions_all_splits.csv"
    result.to_csv(output, index=False)
    print(f"{modality.upper()}: PASS | rows={len(result)} | train={(result.split == 'train').sum()} | validation={(result.split == 'validation').sum()} | test={len(test)} | test baseline match=YES")
    print("Saved:", output)

manifest = {
    "purpose": "Saved-model predictions for train, validation, and test; test outputs verified against existing corrected predictions",
    "models_retrained": False,
    "modalities": list(specs),
    "split_counts": {str(k): int(v) for k, v in splits["split"].value_counts().items()},
}
(OUT / "prediction_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("All modality exports and test-baseline checks passed.")
