
from datetime import datetime, timedelta

from simulator.core.engine_v2 import SimulationEngineV2


def parse_time(value):
    return datetime.fromisoformat(value)


def validate_operation(operation):
    engine = SimulationEngineV2(seed=42)
    result = engine.generate_request(operation)

    spans = result["traces"]
    span_map = {span["span_id"]: span for span in spans}

    assert spans, "No trace spans generated."

    # 1. Validate parent-child timing.
    for span in spans:
        parent_id = span["parent_span_id"]

        if parent_id is None:
            continue

        assert parent_id in span_map, "Parent span not found."

        parent = span_map[parent_id]

        assert (
            parse_time(span["start_time"])
            >= parse_time(parent["start_time"])
        ), "Child starts before parent."

        assert (
            parse_time(span["end_time"])
            <= parse_time(parent["end_time"])
        ), "Child ends after parent."

    # 2. Validate create_order execution.
    if operation == "create_order":

        payment = next(
            span for span in spans
            if span["service"] == "payment_service"
        )

        payment_latency = next(
            metric["metric_value"]
            for metric in result["metrics"]
            if metric["service"] == "payment_service"
            and metric["metric_name"] == "latency_ms"
        )

        # Payment's own processing completion time.
        payment_processing_end = (
            parse_time(payment["start_time"])
            + timedelta(milliseconds=payment_latency)
        )

        database = next(
            span for span in spans
            if span["service"] == "database_service"
            and span["parent_span_id"] == payment["span_id"]
        )

        assert (
            parse_time(database["start_time"])
            >= payment_processing_end
        ), "Payment database operation is not sequential."

        # Parallel branches must start together.
        user = next(
            span for span in spans
            if span["service"] == "user_service"
        )

        order = next(
            span for span in spans
            if span["service"] == "order_service"
        )

        assert (
            user["start_time"] == order["start_time"]
        ), "Parallel branches do not start together."

    # 3. Validate log and metric counts.
    assert len(result["logs"]) == len(spans) * 2
    assert len(result["metrics"]) == len(spans) * 3

    # 4. Validate total exclusive service work.
    exclusive_work = sum(
        metric["metric_value"]
        for metric in result["metrics"]
        if metric["metric_name"] == "latency_ms"
    )

    assert abs(
        exclusive_work - result["total_service_work_ms"]
    ) < 0.01, "Total service work mismatch."

    # 5. Validate critical path.
    calculated_latency = (
        parse_time(result["request_end"])
        - parse_time(result["request_start"])
    ).total_seconds() * 1000

    assert abs(
        calculated_latency - result["total_latency_ms"]
    ) < 0.01, "Critical path latency mismatch."

    print(f"\n{operation}: ALL CHECKS PASSED")
    print("  Trace spans:", len(spans))
    print("  Logs:", len(result["logs"]))
    print("  Metrics:", len(result["metrics"]))
    print("  Critical path:", result["total_latency_ms"], "ms")
    print("  Total service work:", result["total_service_work_ms"], "ms")


if __name__ == "__main__":
    print("=" * 55)
    print("ENGINE V2 AUTOMATED VALIDATION")
    print("=" * 55)

    validate_operation("login")
    validate_operation("create_order")

    print("\n" + "=" * 55)
    print("ENGINE V2 VALIDATION SUCCESSFUL")
    print("=" * 55)
