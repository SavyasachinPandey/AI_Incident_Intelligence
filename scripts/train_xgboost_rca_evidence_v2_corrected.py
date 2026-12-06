from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/experiments/evidence_fusion_v2_corrected/evidence_fusion_all_splits.csv"
MODEL_DIR = ROOT / "models/experiments/rca_v2_corrected"
OUT_DIR = ROOT / "outputs/experiments/rca_v2_corrected"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
target = "actual_root_cause"
numeric_features = [
    "logs_probability", "logs_predicted", "logs_record_count",
    "metrics_probability", "metrics_predicted", "metrics_record_count",
    "traces_probability", "traces_predicted", "traces_record_count",
    "logs_available", "metrics_available", "traces_available",
    "available_modalities", "positive_votes", "fusion_score",
    "required_votes", "fused_anomaly",
]
required = ["request_id", "service", "split", target] + numeric_features
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")
if df[required].isna().any().any():
    raise ValueError("Missing values found in RCA input columns")
if set(df["split"].unique()) != {"train", "validation", "test"}:
    raise ValueError("Expected train, validation, and test splits")

# Only operational model evidence and service identity are features.
# Ground-truth anomaly/root-cause/impact labels are never model inputs.
X = pd.get_dummies(df[["service"] + numeric_features], columns=["service"], dtype=int)
y = df[target].astype(int)
train_mask = df["split"].eq("train")
val_mask = df["split"].eq("validation")
test_mask = df["split"].eq("test")

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_val, y_val = X.loc[val_mask], y.loc[val_mask]
X_test, y_test = X.loc[test_mask], y.loc[test_mask]

positives = int(y_train.sum())
negatives = int(len(y_train) - positives)
if positives == 0:
    raise ValueError("Training split contains no root-cause-positive services")
scale_pos_weight = negatives / positives

model = XGBClassifier(
    n_estimators=350,
    max_depth=3,
    learning_rate=0.04,
    min_child_weight=2,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=2.0,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)
model.fit(X_train, y_train)

def evaluate(name, X_part, y_part):
    probabilities = model.predict_proba(X_part)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    result = {
        "rows": int(len(y_part)),
        "actual_root_causes": int(y_part.sum()),
        "predicted_root_causes": int(predictions.sum()),
        "accuracy": float(accuracy_score(y_part, predictions)),
        "precision": float(precision_score(y_part, predictions, zero_division=0)),
        "recall": float(recall_score(y_part, predictions, zero_division=0)),
        "f1": float(f1_score(y_part, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_part, predictions).tolist(),
        "classification_report": classification_report(
            y_part, predictions, zero_division=0, output_dict=True
        ),
    }
    if y_part.nunique() == 2:
        result["roc_auc"] = float(roc_auc_score(y_part, probabilities))
    return result, probabilities, predictions

val_metrics, val_prob, val_pred = evaluate("validation", X_val, y_val)
test_metrics, test_prob, test_pred = evaluate("test", X_test, y_test)

model_path = MODEL_DIR / "xgboost_rca_evidence_v2_corrected.joblib"
joblib.dump({
    "model": model,
    "feature_columns": X.columns.tolist(),
    "target": target,
    "threshold": 0.5,
    "feature_policy": "No ground-truth labels, scenario identifiers, or request identifiers used as features",
}, model_path)

predictions = df.loc[test_mask, ["request_id", "service", "split", target]].copy()
predictions = predictions.rename(columns={target: "actual_root_cause"})
predictions["root_cause_probability"] = test_prob
predictions["predicted_root_cause"] = test_pred
predictions.to_csv(OUT_DIR / "rca_test_predictions.csv", index=False)

summary = {
    "model": "XGBoost binary root-cause service classifier",
    "data": str(DATA),
    "feature_columns": X.columns.tolist(),
    "feature_count": int(X.shape[1]),
    "target": target,
    "threshold": 0.5,
    "train": {
        "rows": int(len(y_train)),
        "positive_root_causes": positives,
        "negative_services": negatives,
        "scale_pos_weight": float(scale_pos_weight),
    },
    "validation": val_metrics,
    "test": test_metrics,
    "caution": "Base modality models generated in-sample predictions for RCA training rows; validation and test metrics are held-out. OOF stacking can be added later if needed.",
}
(OUT_DIR / "rca_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("=" * 68)
print("CORRECTED EVIDENCE-BASED ROOT CAUSE ANALYSIS")
print("=" * 68)
print("Train/validation/test rows:", len(y_train), len(y_val), len(y_test))
print("Training root causes:", positives, "| non-root services:", negatives)
print("Features:", X.shape[1])
print("Validation:", {k: round(val_metrics[k], 4) for k in ["accuracy", "precision", "recall", "f1"]})
print("Validation confusion matrix:", val_metrics["confusion_matrix"])
print("Test:", {k: round(test_metrics[k], 4) for k in ["accuracy", "precision", "recall", "f1"]})
print("Test confusion matrix:", test_metrics["confusion_matrix"])
if "roc_auc" in test_metrics:
    print("Test ROC-AUC:", round(test_metrics["roc_auc"], 4))
print("Saved model:", model_path)
print("Saved predictions:", OUT_DIR / "rca_test_predictions.csv")
print("Saved summary:", OUT_DIR / "rca_summary.json")
