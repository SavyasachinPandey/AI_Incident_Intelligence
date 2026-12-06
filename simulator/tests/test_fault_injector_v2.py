from copy import deepcopy

from simulator.core.engine_v2 import SimulationEngineV2
from simulator.faults.injector_v2 import FaultInjectorV2
import simulator.core.topology_v2 as topology


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def get_metric_records(result, service, metric_name):
    return [
        metric
        for metric in result["metrics"]
        if metric["service"] == service
        and metric["metric_name"] == metric_name
    ]


def get_metric(result, service, metric_name):
    return [
        metric["metric_value"]
        for metric in get_metric_records(
            result, service, metric_name
        )
    ]


def run_fault_test(
    injector,
    engine,
    fault_type,
    target_service,
    operation="create_order",
    fault_value=None,
):
    original = engine.generate_request(operation)
    original_copy = deepcopy(original)

    injected = injector.inject(
        request_result=original,
        fault_type=fault_type,
        target_service=target_service,
        severity="high",
        incident_id=f"TEST-{fault_type}",
        fault_value=fault_value,
    )

    # 1. Fault injection confirmation.
    check(
        injected["fault_injected"] is True,
        f"{fault_type}: injection flag missing",
    )

    check(
        injected["incident"]["fault_type"] == fault_type,
        f"{fault_type}: incorrect incident type",
    )

    # 2. Original request must remain unchanged.
    check(
        original == original_copy,
        f"{fault_type}: original request was modified",
    )

    # 3. Root cause identification.
    root_spans = [
        span for span in injected["traces"]
        if span["service"] == target_service
    ]

    check(
        bool(root_spans),
        f"{fault_type}: target span missing",
    )

    check(
        all(span["root_cause_label"] == 1 for span in root_spans),
        f"{fault_type}: root cause label incorrect",
    )

    # Root cause and anomaly are separate labels.
    for collection in ("traces", "metrics", "logs"):
        root_records = [
            record for record in injected[collection]
            if record["service"] == target_service
        ]

        check(
            bool(root_records),
            f"{fault_type}: root {collection} missing",
        )

        check(
            all(
                record["root_cause_label"] == 1
                for record in root_records
            ),
            f"{fault_type}: root {collection} label incorrect",
        )

    # 4. Root cause must not be included in upstream impact list.
    impacted = injected["incident"]["impacted_services"]

    check(
        target_service not in impacted,
        f"{fault_type}: root cause incorrectly marked as impacted",
    )

    # 5. Impact labels must match actual impacted services.
    for collection in ("traces", "metrics", "logs"):
        for record in injected[collection]:
            if record["service"] in impacted:
                check(
                    record["impact_label"] == 1,
                    f"{fault_type}: {collection} impact label missing",
                )

    # 6. Fault-specific anomaly validation.
    if fault_type == "cpu_spike":
        records = get_metric_records(
            injected, target_service, "cpu_percent"
        )

        check(
            bool(records),
            "CPU spike metrics missing",
        )

        check(
            all(record["anomaly_label"] == 1 for record in records),
            "CPU spike anomaly labels missing",
        )

        values = get_metric(
            injected, target_service, "cpu_percent"
        )

        check(
            all(value > 0 for value in values),
            "CPU spike metrics invalid",
        )

    elif fault_type == "memory_leak":
        original_values = get_metric(
            original, target_service, "memory_mb"
        )

        new_values = get_metric(
            injected, target_service, "memory_mb"
        )

        records = get_metric_records(
            injected, target_service, "memory_mb"
        )

        check(
            bool(records),
            "Memory metrics missing",
        )

        check(
            all(
                new > old
                for old, new in zip(original_values, new_values)
            ),
            "Memory pressure was not applied",
        )

        check(
            all(record["anomaly_label"] == 1 for record in records),
            "Memory anomaly labels missing",
        )

    elif fault_type in {"database_slowdown", "network_delay"}:
        check(
            injected["total_latency_ms"]
            > original["total_latency_ms"],
            f"{fault_type}: critical path did not increase",
        )

        check(
            injected["total_service_work_ms"]
            > original["total_service_work_ms"],
            f"{fault_type}: total service work did not increase",
        )

        latency_records = get_metric_records(
            injected, target_service, "latency_ms"
        )

        check(
            bool(latency_records),
            f"{fault_type}: latency metrics missing",
        )

        check(
            all(
                record["anomaly_label"] == 1
                for record in latency_records
            ),
            f"{fault_type}: latency anomaly labels missing",
        )

        check(
            all(
                span["anomaly_label"] == 1
                for span in root_spans
            ),
            f"{fault_type}: target span anomaly missing",
        )

    elif fault_type in {"service_crash", "dependency_failure"}:
        check(
            all(span["status"] == "ERROR" for span in root_spans),
            f"{fault_type}: target service status is not ERROR",
        )

        check(
            all(span["anomaly_label"] == 1 for span in root_spans),
            f"{fault_type}: target anomaly labels missing",
        )

        for span in injected["traces"]:
            if span["service"] in impacted:
                check(
                    span["status"] == "DEGRADED",
                    f"{fault_type}: upstream status is not DEGRADED",
                )

                check(
                    span["anomaly_label"] == 1,
                    f"{fault_type}: impacted anomaly label missing",
                )

    # 7. Incident alert validation.
    alerts = [
        log for log in injected["logs"]
        if log.get("is_incident_alert") == 1
    ]

    check(
        bool(alerts),
        f"{fault_type}: incident alert missing",
    )

    check(
        all(log["anomaly_label"] == 1 for log in alerts),
        f"{fault_type}: alert anomaly label incorrect",
    )

    print(f"\n{fault_type}: PASS")
    print("  Root cause:", target_service)
    print("  Impacted services:", impacted)
    print("  Critical path:", injected["total_latency_ms"], "ms")
    print("  Total service work:", injected["total_service_work_ms"], "ms")


def main():
    print("=" * 60)
    print("FAULT INJECTOR V2 AUTOMATED VALIDATION")
    print("=" * 60)

    engine = SimulationEngineV2(seed=42)
    injector = FaultInjectorV2(topology)

    tests = [
        ("cpu_spike", "payment_service", 3.0),
        ("memory_leak", "order_service", 100.0),
        ("database_slowdown", "database_service", 5.0),
        ("service_crash", "payment_service", None),
        ("network_delay", "user_service", 500.0),
        ("dependency_failure", "database_service", None),
    ]

    passed = 0

    for fault_type, target, value in tests:
        run_fault_test(
            injector=injector,
            engine=engine,
            fault_type=fault_type,
            target_service=target,
            operation="create_order",
            fault_value=value,
        )

        passed += 1

    print("\n" + "=" * 60)
    print(f"RESULT: {passed}/{len(tests)} FAULT TESTS PASSED")
    print("FAULT INJECTOR V2 VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()