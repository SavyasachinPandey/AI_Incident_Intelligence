
import random
import uuid
from datetime import datetime, timezone, timedelta

from simulator.core.schemas_v2 import (
    LogEvent,
    MetricEvent,
    TraceSpan,
    to_dict,
)


class SimulationEngineV2:
    """Generate timed microservice traces with sequential and parallel execution."""

    BASE_LATENCY = {
        "api_gateway": 12,
        "user_service": 25,
        "order_service": 35,
        "payment_service": 45,
        "database_service": 18,
    }

    REQUEST_FLOWS = {
        "login": {
            "service": "api_gateway",
            "children": [
                {
                    "service": "user_service",
                    "children": [
                        {
                            "service": "database_service",
                            "children": [],
                        }
                    ],
                }
            ],
        },
        "create_order": {
            "service": "api_gateway",
            "children": [
                {
                    "service": "user_service",
                    "children": [
                        {
                            "service": "database_service",
                            "children": [],
                        }
                    ],
                },
                {
                    "service": "order_service",
                    "children": [
                        {
                            "service": "database_service",
                            "children": [],
                        },
                        {
                            "service": "payment_service",
                            "children": [
                                {
                                    "service": "database_service",
                                    "children": [],
                                }
                            ],
                        },
                    ],
                },
            ],
        },
    }

    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    @staticmethod
    def now():
        return datetime.now(timezone.utc)

    @staticmethod
    def new_id():
        return str(uuid.uuid4())

    def generate_request(self, operation="create_order"):
        if operation not in self.REQUEST_FLOWS:
            raise ValueError(f"Unsupported operation: {operation}")

        trace_id = self.new_id()
        request_id = self.new_id()

        logs = []
        metrics = []
        spans = []

        def generate_span(node, parent_span_id=None, start_time=None):
            service = node["service"]
            span_id = self.new_id()

            start_time = start_time or self.now()

            base_latency = self.BASE_LATENCY[service]

            duration = round(
                max(
                    1.0,
                    self.rng.gauss(
                        base_latency,
                        base_latency * 0.10
                    )
                ),
                3,
            )

            end_time = start_time + timedelta(
                milliseconds=duration
            )

            cpu = round(self.rng.uniform(10.0, 45.0), 3)
            memory = round(self.rng.uniform(100.0, 600.0), 3)

            start_iso = start_time.isoformat()
            end_iso = end_time.isoformat()

            logs.append(
                LogEvent(
                    timestamp=start_iso,
                    trace_id=trace_id,
                    request_id=request_id,
                    service=service,
                    level="INFO",
                    message=f"{operation} started in {service}",
                    event_type="request_start",
                )
            )

            span = TraceSpan(
                timestamp=start_iso,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                request_id=request_id,
                service=service,
                operation=operation,
                duration_ms=duration,
                status="SUCCESS",
                start_time=start_iso,
                end_time=end_iso,
            )

            spans.append(span)

            for name, value, unit in [
                ("cpu_percent", cpu, "percent"),
                ("memory_mb", memory, "MB"),
                ("latency_ms", duration, "ms"),
            ]:
                metrics.append(
                    MetricEvent(
                        timestamp=start_iso,
                        trace_id=trace_id,
                        request_id=request_id,
                        service=service,
                        metric_name=name,
                        metric_value=value,
                        unit=unit,
                    )
                )

            # Children begin after this service's own processing.
            child_start = end_time

            # Sibling branches share the same child start time.
            child_completion_times = []

            for child in node["children"]:
                child_end = generate_span(
                    child,
                    parent_span_id=span_id,
                    start_time=child_start,
                )
                child_completion_times.append(child_end)

            completion_time = max(
                [end_time] + child_completion_times
            )

            logs.append(
                LogEvent(
                    timestamp=completion_time.isoformat(),
                    trace_id=trace_id,
                    request_id=request_id,
                    service=service,
                    level="INFO",
                    message=f"{operation} completed in {service}",
                    event_type="request_complete",
                )
            )

            # The parent span covers its own processing and child execution.
            span.end_time = completion_time.isoformat()
            span.duration_ms = round(
                (completion_time - start_time).total_seconds() * 1000,
                3,
            )

            return completion_time

        request_start = self.now()

        request_end = generate_span(
            self.REQUEST_FLOWS[operation],
            start_time=request_start,
        )

        critical_path_ms = (
            request_end - request_start
        ).total_seconds() * 1000

        total_service_work_ms = sum(
            metric["metric_value"]
            for metric in [to_dict(item) for item in metrics]
            if metric["metric_name"] == "latency_ms"
        )

        return {
            "trace_id": trace_id,
            "request_id": request_id,
            "operation": operation,
            "request_start": request_start.isoformat(),
            "request_end": request_end.isoformat(),
            "total_latency_ms": round(critical_path_ms, 3),
            "total_service_work_ms": round(
                total_service_work_ms, 3
            ),
            "logs": [to_dict(item) for item in logs],
            "metrics": [to_dict(item) for item in metrics],
            "traces": [to_dict(item) for item in spans],
        }


if __name__ == "__main__":
    engine = SimulationEngineV2(seed=42)

    for operation in ["login", "create_order"]:
        result = engine.generate_request(operation)

        print("\n" + "=" * 55)
        print("OPERATION:", operation)
        print("=" * 55)

        print("Critical path latency:", result["total_latency_ms"], "ms")
        print("Total service work:", result["total_service_work_ms"], "ms")
        print("Trace spans:", len(result["traces"]))

        print("\nSpan hierarchy:")

        for span in result["traces"]:
            print(
                span["service"],
                "| Parent:", span["parent_span_id"],
                "| Duration:", span["duration_ms"],
                "| Start:", span["start_time"],
                "| End:", span["end_time"],
            )

        print("\nLogs:", len(result["logs"]))
        print("Metrics:", len(result["metrics"]))
