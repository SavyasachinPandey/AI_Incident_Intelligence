
import json
import joblib
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets" / "experiments" / "logs_v2_corrected" / "processed"
MODEL_DIR = ROOT / "models" / "experiments" / "logs_v2_corrected"
OUTPUT_DIR = ROOT / "outputs" / "experiments" / "logs_v2_corrected"

FEATURE_FILE = DATA_DIR / "logs_features.csv"
METADATA_FILE = DATA_DIR / "logs_metadata.csv"
SPLIT_FILE = DATA_DIR / "request_splits_v2.csv"

TARGET = "anomaly_label"

# Removed log_level and constant event_category to prevent leakage.
CATEGORICAL = ["service"]
NUMERIC = ["cpu_max", "memory_max", "latency_max", "trace_duration_max", "trace_error_count", "trace_degraded_count", "trace_span_count"]
TEXT = "message_text"


def load_data():

    for path in [FEATURE_FILE, METADATA_FILE, SPLIT_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    features = pd.read_csv(FEATURE_FILE)
    metadata = pd.read_csv(METADATA_FILE)
    splits = pd.read_csv(SPLIT_FILE)

    if len(features) != len(metadata):
        raise ValueError("Features and metadata row counts do not match.")

    required = CATEGORICAL + NUMERIC + [TEXT, TARGET]

    for col in required:
        if col not in features.columns:
            raise ValueError(f"Missing feature: {col}")

    if "request_id" not in metadata.columns:
        raise ValueError("request_id missing from metadata.")

    if not {"request_id", "split"}.issubset(splits.columns):
        raise ValueError("Invalid split manifest.")

    if splits["request_id"].duplicated().any():
        raise ValueError("Duplicate request_id in split manifest.")

    if features[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    if not set(features[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must be binary.")

    split_map = splits.set_index("request_id")["split"]
    row_splits = metadata["request_id"].map(split_map)

    if row_splits.isna().any():
        raise ValueError("Some requests are missing from split manifest.")

    data = features[CATEGORICAL + NUMERIC + [TEXT, TARGET]].copy()
    data[TEXT] = data[TEXT].fillna("").astype(str)

    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in CATEGORICAL:
        data[col] = data[col].fillna("Unknown").astype(str)

    data["split"] = row_splits.to_numpy()

    return data, metadata


def build_pipeline(scale_pos_weight):

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                NUMERIC,
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                CATEGORICAL,
            ),
            (
                "text",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
                TEXT,
            ),
        ]
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=2,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", model),
    ])


def evaluate(name, model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "pr_auc": average_precision_score(y, probabilities),
    }


def main():

    print("=" * 65)
    print("XGBOOST LOGS ANOMALY DETECTION V2 CORRECTED")
    print("=" * 65)

    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    data, metadata = load_data()

    X = data[CATEGORICAL + NUMERIC + [TEXT]]
    y = data[TARGET]

    train = data["split"] == "train"
    validation = data["split"] == "validation"
    test = data["split"] == "test"

    X_train, y_train = X[train], y[train]
    X_val, y_val = X[validation], y[validation]
    X_test, y_test = X[test], y[test]

    print("\nDataset sizes:")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    print("\nTraining label distribution:")
    print(y_train.value_counts().sort_index().to_dict())

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    print("\nScale pos weight:", round(scale_pos_weight, 4))
    print("\nTraining XGBoost...")

    model = build_pipeline(scale_pos_weight)
    model.fit(X_train, y_train)

    print("\n" + "=" * 65)
    print("VALIDATION RESULTS")
    print("=" * 65)

    val_result = evaluate("XGBoost", model, X_val, y_val)

    for key, value in val_result.items():
        if key != "model":
            print(f"{key}: {value:.4f}")

    print("\n" + "=" * 65)
    print("FINAL TEST EVALUATION")
    print("=" * 65)

    test_predictions = model.predict(X_test)
    test_probabilities = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0,
    ))

    test_metrics = {
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "f1": f1_score(y_test, test_predictions, zero_division=0),
        "pr_auc": average_precision_score(y_test, test_probabilities),
    }

    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

    model_path = MODEL_DIR / "xgboost_logs_anomaly_v2_corrected.joblib"
    joblib.dump(model, model_path)

    test_metadata = metadata.loc[test.to_numpy()]

    predictions_df = pd.DataFrame({
        "request_id": test_metadata["request_id"].to_numpy(),
        "actual_anomaly": y_test.to_numpy(),
        "predicted_anomaly": test_predictions,
        "anomaly_probability": test_probabilities,
    })

    predictions_path = OUTPUT_DIR / "xgboost_logs_v2_corrected_test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    summary = {
        "model": "XGBoost",
        "features": CATEGORICAL + NUMERIC + [TEXT],
        "text_vectorizer": "TF-IDF",
        "validation": {
            key: float(value)
            for key, value in val_result.items()
            if key != "model"
        },
        "test": {
            key: float(value)
            for key, value in test_metrics.items()
        },
    }

    summary_path = OUTPUT_DIR / "xgboost_logs_v2_corrected_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved model:", model_path)
    print("Saved predictions:", predictions_path)
    print("Saved summary:", summary_path)

    print("\nXGBoost Logs training completed.")


if __name__ == "__main__":
    main()
