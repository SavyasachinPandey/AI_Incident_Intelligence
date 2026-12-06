
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "datasets" / "experiments" / "logs_v2_corrected" / "raw"
OUTPUT_DIR = ROOT / "datasets" / "experiments" / "logs_v2_corrected" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "logs": RAW_DIR / "logs.jsonl",
    "metrics": RAW_DIR / "metrics.jsonl",
    "traces": RAW_DIR / "traces.jsonl",
}

LABEL_COLUMNS = [
    "anomaly_label",
    "root_cause_label",
    "impact_label",
]

METADATA_COLUMNS = [
    "timestamp",
    "trace_id",
    "request_id",
    "incident_id",
    "scenario_id",
    "scenario_type",
    "request_index",
    "request_type",
    "service",
    "is_incident_alert",
]


# ============================================================
# LOAD JSONL
# ============================================================

def load_jsonl(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path.name}, "
                    f"line {line_number}: {error}"
                ) from error

    if not records:
        raise ValueError(f"No records found in {path}")

    return pd.DataFrame(records)


# ============================================================
# COMMON VALIDATION
# ============================================================

def validate_common(df, name):

    required = [
        "request_id",
        "trace_id",
        "service",
        *LABEL_COLUMNS,
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: Missing required columns: {missing}"
        )

    if df[required].isnull().any().any():
        raise ValueError(
            f"{name}: Missing values in required columns"
        )

    for column in LABEL_COLUMNS:

        values = set(df[column].unique())

        if not values.issubset({0, 1}):
            raise ValueError(
                f"{name}: Invalid labels in {column}: {values}"
            )


# ============================================================
# METADATA
# ============================================================

def prepare_metadata(df):

    available = [
        column for column in METADATA_COLUMNS
        if column in df.columns
    ]

    metadata = df[available].copy()

    # Validate and fill incident IDs within the same request.
    if (
        "incident_id" in metadata.columns
        and "request_id" in metadata.columns
    ):

        incident_counts = (
            metadata.groupby("request_id")["incident_id"]
            .nunique()
        )

        conflicts = incident_counts[incident_counts > 1]

        if not conflicts.empty:
            raise ValueError(
                "Conflicting incident IDs found for requests: "
                f"{conflicts.index.tolist()[:10]}"
            )

        metadata["incident_id"] = (
            metadata.groupby("request_id")["incident_id"]
            .transform(lambda values: values.ffill().bfill())
        )

    for column in LABEL_COLUMNS:

        metadata[column] = (
            df[column].astype(int)
        )

    if "is_incident_alert" not in metadata.columns:
        metadata["is_incident_alert"] = 0

    metadata["is_incident_alert"] = (
        metadata["is_incident_alert"]
        .fillna(0)
        .astype(int)
    )

    return metadata


# ============================================================
# LOG FEATURES
# ============================================================

def sanitize_log_message(message, is_alert=False):

    if is_alert:
        return "incident detected"

    message = str(message).strip().lower()

    return message if message else "empty log message"


def prepare_logs(df):

    validate_common(df, "LOGS")

    required = [
        "message",
        "level",
        "event_type",
    ]

    for column in required:

        if column not in df.columns:
            raise ValueError(f"Logs missing {column}")

    if "is_incident_alert" in df.columns:

        alert_flags = (
            df["is_incident_alert"]
            .fillna(0)
            .astype(int)
        )

    else:

        alert_flags = pd.Series(
            0,
            index=df.index
        )

    if not set(alert_flags.unique()).issubset({0, 1}):

        raise ValueError(
            "Invalid is_incident_alert values"
        )

    # Exclude incident alerts from model-training features.
    data = df.loc[alert_flags == 0].copy()

    alert_flags = alert_flags.loc[data.index]

    if data.empty:
        raise ValueError("No log records available")

    result = pd.DataFrame(index=data.index)

    result["service"] = (
        data["service"].astype(str)
    )

    result["log_level"] = (
        data["level"].astype(str).str.upper()
    )

    # Normalize event types.
    # Exact fault names are not exposed as model features.
    result["event_category"] = (
        data["event_type"]
        .map({
            "request_start": "request_lifecycle",
            "request_complete": "request_lifecycle",
            "cpu_spike": "incident_signal",
            "memory_pressure": "incident_signal",
            "database_slowdown": "incident_signal",
            "network_delay": "incident_signal",
            "service_crash": "incident_signal",
            "dependency_failure": "incident_signal",
        })
        .fillna("other")
    )

    result["message_text"] = [
        sanitize_log_message(message, bool(alert))
        for message, alert in zip(
            data["message"],
            alert_flags,
        )
    ]

    evidence_columns = ["cpu_max", "memory_max", "latency_max", "trace_duration_max", "trace_error_count", "trace_degraded_count", "trace_span_count"]
    for column in evidence_columns:
        if column not in data.columns:
            raise ValueError(f"Missing telemetry evidence column: {column}")
        result[column] = pd.to_numeric(data[column], errors="coerce").fillna(0.0)

    for column in LABEL_COLUMNS:

        result[column] = (
            data[column].astype(int)
        )

    # Alert flag remains in metadata, not model features.
    metadata = prepare_metadata(data)

    if len(result) != len(metadata):

        raise ValueError(
            "Log feature and metadata row counts do not match"
        )

    if not result.index.equals(metadata.index):

        raise ValueError(
            "Log feature and metadata indices do not match"
        )

    result = result.reset_index(drop=True)

    metadata = metadata.reset_index(drop=True)

    print(
        "Incident alert records included:",
        int(alert_flags.sum())
    )

    print(
        "Operational log records retained:",
        len(data) - int(alert_flags.sum())
    )

    print(
        "Total log records retained:",
        len(result)
    )

    print("\nLog anomaly label distribution:")

    print(
        result["anomaly_label"]
        .value_counts()
        .to_dict()
    )

    print("\nLog event category distribution:")

    print(
        result["event_category"]
        .value_counts()
        .to_dict()
    )

    return result, metadata


# ============================================================
# METRIC FEATURES
# ============================================================

def prepare_metrics(df):

    validate_common(df, "METRICS")

    required = [
        "metric_name",
        "metric_value",
        "unit",
    ]

    for column in required:

        if column not in df.columns:
            raise ValueError(f"Metrics missing {column}")

    result = pd.DataFrame()

    result["service"] = (
        df["service"].astype(str)
    )

    result["metric_name"] = (
        df["metric_name"].astype(str)
    )

    result["metric_value"] = pd.to_numeric(
        df["metric_value"],
        errors="coerce",
    )

    result["unit"] = (
        df["unit"].astype(str)
    )

    if result["metric_value"].isnull().any():

        raise ValueError(
            "Invalid metric values found"
        )

    if not result["metric_value"].map(
        lambda value: (
            pd.notna(value)
            and abs(value) != float("inf")
        )
    ).all():

        raise ValueError(
            "Infinite metric values found"
        )

    for column in LABEL_COLUMNS:

        result[column] = (
            df[column].astype(int)
        )

    metadata = prepare_metadata(df)

    return result, metadata


# ============================================================
# TRACE FEATURES
# ============================================================

def prepare_traces(df):

    validate_common(df, "TRACES")

    required = [
        "duration_ms",
        "status",
        "operation",
        "parent_span_id",
    ]

    for column in required:

        if column not in df.columns:
            raise ValueError(f"Traces missing {column}")

    result = pd.DataFrame()

    result["service"] = (
        df["service"].astype(str)
    )

    result["operation"] = (
        df["operation"].astype(str)
    )

    result["duration_ms"] = pd.to_numeric(
        df["duration_ms"],
        errors="coerce",
    )

    result["status"] = (
        df["status"].astype(str)
    )

    result["has_parent_span"] = (
        df["parent_span_id"]
        .notna()
        .astype(int)
    )

    if result["duration_ms"].isnull().any():

        raise ValueError(
            "Invalid trace durations found"
        )

    if (result["duration_ms"] < 0).any():

        raise ValueError(
            "Negative trace durations found"
        )

    for column in LABEL_COLUMNS:

        result[column] = (
            df[column].astype(int)
        )

    metadata = prepare_metadata(df)

    return result, metadata


# ============================================================
# SAVE AND REPORT
# ============================================================

def attach_log_telemetry(logs, metrics, traces):
    keys = ["request_id", "service"]
    metric_map = {"cpu_percent": "cpu_max", "memory_mb": "memory_max", "latency_ms": "latency_max"}
    mv = metrics.pivot_table(index=keys, columns="metric_name", values="metric_value", aggfunc="max")
    missing = [name for name in metric_map if name not in mv.columns]
    if missing:
        raise ValueError(f"Missing metric types: {missing}")
    mv = mv[list(metric_map)].rename(columns=metric_map).reset_index()
    tv = traces.groupby(keys).agg(trace_duration_max=("duration_ms", "max"), trace_error_count=("status", lambda x: int((x == "ERROR").sum())), trace_degraded_count=("status", lambda x: int((x == "DEGRADED").sum())), trace_span_count=("span_id", "count")).reset_index()
    telemetry = mv.merge(tv, on=keys, validate="one_to_one")
    evidence = list(metric_map.values()) + ["trace_duration_max", "trace_error_count", "trace_degraded_count", "trace_span_count"]
    enriched = logs.drop(columns=evidence, errors="ignore").merge(telemetry, on=keys, how="left", validate="many_to_one")
    missing_rows = int(enriched[evidence].isna().any(axis=1).sum())
    if missing_rows:
        raise ValueError(f"Telemetry missing for {missing_rows} log rows")
    return enriched


def save_dataset(name, features, metadata):

    if len(features) != len(metadata):

        raise ValueError(
            f"{name}: Feature and metadata row counts differ"
        )

    if not features.index.equals(metadata.index):

        raise ValueError(
            f"{name}: Feature and metadata indices differ"
        )

    feature_path = (
        OUTPUT_DIR / f"{name}_features.csv"
    )

    metadata_path = (
        OUTPUT_DIR / f"{name}_metadata.csv"
    )

    features.to_csv(
        feature_path,
        index=False,
    )

    metadata.to_csv(
        metadata_path,
        index=False,
    )

    print(f"\n{name.upper()} DATASET")
    print("-" * 50)

    print("Feature records:", len(features))

    print(
        "Feature columns:",
        list(features.columns)
    )

    print("Metadata records:", len(metadata))

    print("Anomaly labels:")

    print(
        features["anomaly_label"]
        .value_counts()
        .to_dict()
    )

    print("Root cause labels:")

    print(
        features["root_cause_label"]
        .value_counts()
        .to_dict()
    )

    print("Impact labels:")

    print(
        features["impact_label"]
        .value_counts()
        .to_dict()
    )

    print("Saved:", feature_path)

    print("Saved:", metadata_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("FEATURE ENGINEERING V2")
    print("=" * 60)

    raw_data = {}

    for name, path in FILES.items():

        raw_data[name] = load_jsonl(path)

        print(
            f"{name.upper()} loaded:",
            len(raw_data[name])
        )

    raw_data["logs"] = attach_log_telemetry(raw_data["logs"], raw_data["metrics"], raw_data["traces"])
    print("Logs enriched with telemetry:", len(raw_data["logs"]), "rows")

    logs, logs_meta = prepare_logs(
        raw_data["logs"]
    )

    metrics, metrics_meta = prepare_metrics(
        raw_data["metrics"]
    )

    traces, traces_meta = prepare_traces(
        raw_data["traces"]
    )

    save_dataset(
        "logs",
        logs,
        logs_meta,
    )

    save_dataset(
        "metrics",
        metrics,
        metrics_meta,
    )

    save_dataset(
        "traces",
        traces,
        traces_meta,
    )

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 60)

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
