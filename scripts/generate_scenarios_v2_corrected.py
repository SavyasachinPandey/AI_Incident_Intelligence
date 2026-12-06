
import json
from pathlib import Path

from simulator.core.engine_v2 import SimulationEngineV2
from simulator.faults.injector_v2 import FaultInjectorV2
import simulator.core.topology_v2 as topology


BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    BASE_DIR
    / "simulator"
    / "scenarios"
    / "scenario_config_v2.json"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "experiments" / "logs_v2_corrected" / "raw"
GROUND_TRUTH_DIR = BASE_DIR / "datasets" / "experiments" / "logs_v2_corrected" / "ground_truth"


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def add_metadata(records, metadata):
    updated = []

    for record in records:
        item = dict(record)
        item.update(metadata)
        updated.append(item)

    return updated


def generate_dataset():

    print("=" * 65)
    print("AI INCIDENT INTELLIGENCE - SCENARIO GENERATOR V2")
    print("=" * 65)

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)

    engine = SimulationEngineV2(
        seed=config["random_seed"]
    )

    injector = FaultInjectorV2(topology)

    all_logs = []
    all_metrics = []
    all_traces = []
    ground_truth = []

    normal_count = 0
    fault_count = 0
    request_counter = 0

    settings = config["scenario_settings"]

    # --------------------------------------------------
    # COMMON REQUEST TYPE
    # --------------------------------------------------

    # Same request type for normal and fault traffic.
    # This prevents request-type leakage.
    common_request_type = "create_order"

    # --------------------------------------------------
    # 1. NORMAL TRAFFIC
    # --------------------------------------------------

    print("\nGenerating normal traffic...")

    normal_scenario = next(
        scenario
        for scenario in config["scenarios"]
        if scenario["scenario_type"] == "normal"
    )

    for index in range(settings["normal_requests"]):

        result = engine.generate_request(common_request_type)

        request_counter += 1

        metadata = {
            "scenario_id": normal_scenario["scenario_id"],
            "scenario_type": "normal",
            "request_index": request_counter,
            "request_type": common_request_type
        }

        all_logs.extend(add_metadata(result["logs"], metadata))
        all_metrics.extend(add_metadata(result["metrics"], metadata))
        all_traces.extend(add_metadata(result["traces"], metadata))

        ground_truth.append({
            **metadata,
            "incident_id": None,
            "fault_injected": False,
            "fault_type": None,
            "root_cause_service": None,
            "affected_services": [],
            "impacted_services": [],
            "request_latency_ms": result["total_latency_ms"],
            "total_service_work_ms": result["total_service_work_ms"]
        })

        normal_count += 1

    # --------------------------------------------------
    # 2. FAULT SCENARIOS
    # --------------------------------------------------

    print("\nGenerating fault scenarios...")

    fault_scenarios = [
        scenario
        for scenario in config["scenarios"]
        if scenario["scenario_type"] == "fault"
    ]

    for scenario in fault_scenarios:

        print(
            f"\nScenario: {scenario['scenario_id']}"
            f" | Fault: {scenario['fault_type']}"
        )

        for index in range(settings["fault_requests_per_scenario"]):

            baseline = engine.generate_request(common_request_type)

            request_counter += 1

            incident_id = (
                f"{scenario['scenario_id']}_INC_{index + 1:03d}"
            )

            result = injector.inject(
                request_result=baseline,
                fault_type=scenario["fault_type"],
                target_service=scenario["target_service"],
                severity=scenario["severity"],
                incident_id=incident_id,
                fault_value=scenario["fault_value"]
            )

            metadata = {
                "scenario_id": scenario["scenario_id"],
                "scenario_type": "fault",
                "request_index": request_counter,
                "request_type": common_request_type
            }

            all_logs.extend(add_metadata(result["logs"], metadata))
            all_metrics.extend(add_metadata(result["metrics"], metadata))
            all_traces.extend(add_metadata(result["traces"], metadata))

            incident = result["incident"]

            ground_truth.append({
                **metadata,
                "incident_id": incident_id,
                "fault_injected": True,
                "fault_type": scenario["fault_type"],
                "root_cause_service": incident["root_cause_service"],
                "affected_services": incident["affected_services"],
                "impacted_services": incident["impacted_services"],
                "request_latency_ms": result["total_latency_ms"],
                "total_service_work_ms": result["total_service_work_ms"]
            })

            fault_count += 1

    # --------------------------------------------------
    # 3. SAVE DATASETS
    # --------------------------------------------------

    print("\nSaving generated datasets...")

    write_jsonl(OUTPUT_DIR / "logs.jsonl", all_logs)
    write_jsonl(OUTPUT_DIR / "metrics.jsonl", all_metrics)
    write_jsonl(OUTPUT_DIR / "traces.jsonl", all_traces)

    write_jsonl(
        GROUND_TRUTH_DIR / "scenario_ground_truth.jsonl",
        ground_truth
    )

    # --------------------------------------------------
    # 4. VALIDATE COUNTS
    # --------------------------------------------------

    expected_requests = (
        settings["normal_requests"]
        + len(fault_scenarios) * settings["fault_requests_per_scenario"]
    )

    assert request_counter == expected_requests
    assert len(ground_truth) == expected_requests

    # Verify all records use the common request type.
    assert all(
        record["request_type"] == common_request_type
        for record in ground_truth
    )

    # --------------------------------------------------
    # 5. SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("DATASET GENERATION SUMMARY")
    print("=" * 65)

    print("Normal requests:", normal_count)
    print("Fault requests:", fault_count)
    print("Total requests:", request_counter)

    print("Total logs:", len(all_logs))
    print("Total metrics:", len(all_metrics))
    print("Total traces:", len(all_traces))
    print("Ground-truth records:", len(ground_truth))

    print("\nRequest type:", common_request_type)

    print("\nOutput locations:")
    print("Logs:", OUTPUT_DIR / "logs.jsonl")
    print("Metrics:", OUTPUT_DIR / "metrics.jsonl")
    print("Traces:", OUTPUT_DIR / "traces.jsonl")
    print(
        "Ground truth:",
        GROUND_TRUTH_DIR / "scenario_ground_truth.jsonl"
    )

    print("\nSCENARIO GENERATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    generate_dataset()
