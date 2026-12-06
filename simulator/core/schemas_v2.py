
from dataclasses import dataclass, asdict, field
from typing import Optional


@dataclass
class LogEvent:
    timestamp: str
    trace_id: str
    request_id: str
    service: str
    level: str
    message: str
    event_type: str

    incident_id: Optional[str] = None
    anomaly_label: int = 0
    root_cause_label: int = 0
    impact_label: int = 0


@dataclass
class MetricEvent:
    timestamp: str
    trace_id: str
    request_id: str
    service: str
    metric_name: str
    metric_value: float
    unit: str

    incident_id: Optional[str] = None
    anomaly_label: int = 0
    root_cause_label: int = 0
    impact_label: int = 0


@dataclass
class TraceSpan:
    timestamp: str
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    request_id: str
    service: str
    operation: str
    duration_ms: float
    status: str

    start_time: Optional[str] = None
    end_time: Optional[str] = None
    incident_id: Optional[str] = None
    anomaly_label: int = 0
    root_cause_label: int = 0
    impact_label: int = 0


@dataclass
class Incident:
    incident_id: str
    fault_type: str
    root_cause_service: str
    injection_timestamp: str
    severity: str

    end_timestamp: Optional[str] = None
    affected_services: list = field(default_factory=list)
    impacted_services: list = field(default_factory=list)
    scenario_id: Optional[str] = None
    impact_summary: Optional[str] = None


def to_dict(event):
    """Convert a schema object into a serializable dictionary."""
    return asdict(event)
