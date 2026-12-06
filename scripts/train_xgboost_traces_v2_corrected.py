
import json
import joblib
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
MODEL_DIR = ROOT / "models" / "experiments" / "traces_v2_corrected"
OUTPUT_DIR = ROOT / "outputs" / "experiments" / "traces_v2_corrected"

FEATURE_FILE = DATA_DIR / "traces_features.csv"
METADATA_FILE = DATA_DIR / "traces_metadata.csv"
SPLIT_FILE = DATA_DIR / "request_splits_v2.csv"

TARGET = "anomaly_label"

CATEGORICAL = ["service"]
NUMERIC = ["duration_ms", "has_parent_span"]

FEATURE_SETS = {
    "with_status": CATEGORICAL + NUMERIC + ["status"],
    "without_status": CATEGORICAL + NUMERIC,
}


def load_data():

    for path in [FEATURE_FILE, METADATA_FILE, SPLIT_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    features = pd.read_csv(FEATURE_FILE)
    metadata = pd.read_csv(METADATA_FILE)
    splits = pd.read_csv(SPLIT_FILE)

    if len(features) != len(metadata):
        raise ValueError("Features and metadata row counts do not match.")

    required = set(
        CATEGORICAL + NUMERIC + ["status", TARGET]
    )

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
        raise ValueError("Some requests missing from split manifest.")

    if set(row_splits.unique()) != {"train", "validation", "test"}:
        raise ValueError("Unexpected or missing split.")

    data = features[list(required)].copy()
    data["split"] = row_splits.to_numpy()

    return data, metadata


def build_pipeline(feature_columns):

    categorical = [
        col for col in feature_columns
        if col in ["service", "status"]
    ]

    numeric = [
        col for col in feature_columns
        if col in NUMERIC
    ]

    transformers = []

    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))

    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]),
            numeric,
        ))

    preprocessing = ColumnTransformer(
        transformers=transformers
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=2,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", model),
    ])


def calculate_metrics(name, model, X, y):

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
    print("XGBOOST TRACE ANOMALY DETECTION V2")
    print("=" * 65)

    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    data, metadata = load_data()

    y = data[TARGET]

    train = data["split"] == "train"
    validation = data["split"] == "validation"
    test = data["split"] == "test"

    y_train = y[train]
    y_val = y[validation]
    y_test = y[test]

    print("\nDataset sizes:")
    print("Train:", int(train.sum()))
    print("Validation:", int(validation.sum()))
    print("Test:", int(test.sum()))

    print("\nTraining labels:")
    print(y_train.value_counts().sort_index().to_dict())

    fitted_models = {}
    validation_results = {}

    for name, columns in FEATURE_SETS.items():

        print("\n" + "=" * 65)
        print("TRAINING:", name.upper())
        print("=" * 65)

        X_train = data.loc[train, columns]
        X_val = data.loc[validation, columns]

        model = build_pipeline(columns)
        model.fit(X_train, y_train)

        fitted_models[name] = model

        result = calculate_metrics(
            name, model, X_val, y_val
        )

        validation_results[name] = result

        print("\nValidation metrics:")
        for key, value in result.items():
            if key != "model":
                print(f"{key}: {value:.4f}")

    print("\n" + "=" * 65)
    print("VALIDATION COMPARISON")
    print("=" * 65)

    comparison = pd.DataFrame(
        validation_results.values()
    )

    print(comparison.to_string(index=False))

    # Final test evaluation of both pre-defined variants.
    # Do not tune using test results.
    test_results = {}

    for name, columns in FEATURE_SETS.items():

        print("\n" + "=" * 65)
        print("FINAL TEST:", name.upper())
        print("=" * 65)

        X_test = data.loc[test, columns]
        model = fitted_models[name]

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = calculate_metrics(
            name, model, X_test, y_test
        )

        test_results[name] = metrics

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ))

        print("\nTest metrics:")
        for key, value in metrics.items():
            if key != "model":
                print(f"{key}: {value:.4f}")

        prediction_df = pd.DataFrame({
            "request_id": metadata.loc[
                test, "request_id"
            ].to_numpy(),
            "actual_anomaly": y_test.to_numpy(),
            "predicted_anomaly": predictions,
            "anomaly_probability": probabilities,
        })

        prediction_path = (
            OUTPUT_DIR /
            f"xgboost_traces_{name}_test_predictions.csv"
        )

        prediction_df.to_csv(
            prediction_path, index=False
        )

        model_path = (
            MODEL_DIR /
            f"xgboost_traces_{name}_v2.joblib"
        )

        joblib.dump(model, model_path)

        print("\nSaved model:", model_path)
        print("Saved predictions:", prediction_path)

    summary = {
        "validation": {
            name: {
                key: float(value)
                for key, value in result.items()
                if key != "model"
            }
            for name, result in validation_results.items()
        },
        "test": {
            name: {
                key: float(value)
                for key, value in result.items()
                if key != "model"
            }
            for name, result in test_results.items()
        },
    }

    summary_path = (
        OUTPUT_DIR / "xgboost_traces_v2_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSaved summary:", summary_path)
    print("\nTrace model experiments completed.")


if __name__ == "__main__":
    main()
