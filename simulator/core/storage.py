
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FILE_MAP = {
    "logs": OUTPUT_DIR / "logs" / "logs.jsonl",
    "metrics": OUTPUT_DIR / "metrics" / "metrics.jsonl",
    "traces": OUTPUT_DIR / "traces" / "traces.jsonl",
}


def save_events(event_type, events):
    """Append structured events to a JSON Lines file."""

    if event_type not in FILE_MAP:
        raise ValueError(f"Unsupported event type: {event_type}")

    output_file = FILE_MAP[event_type]
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("a", encoding="utf-8") as file:
        for event in events:
            file.write(
                json.dumps(event, ensure_ascii=False) + "\n"
            )

    return output_file


def save_request(result):
    """Persist all observability events from one request."""

    saved_files = {}

    for event_type in ("logs", "metrics", "traces"):
        saved_files[event_type] = save_events(
            event_type,
            result[event_type],
        )

    return saved_files
