
import json
from pathlib import Path

import networkx as nx


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY_FILE = PROJECT_ROOT / "config" / "topology.json"


def load_topology():
    """Load and validate the microservice dependency graph."""

    if not TOPOLOGY_FILE.exists():
        raise FileNotFoundError(
            f"Topology file not found: {TOPOLOGY_FILE}"
        )

    with TOPOLOGY_FILE.open("r", encoding="utf-8") as file:
        config = json.load(file)

    services = config.get("services")

    if not isinstance(services, list) or not services:
        raise ValueError("Services list is empty or invalid.")

    names = [service.get("name") for service in services]

    if any(not name for name in names):
        raise ValueError("Every service must have a name.")

    if len(names) != len(set(names)):
        raise ValueError("Duplicate service names found.")

    registered = set(names)
    graph = nx.DiGraph()

    for service in services:
        name = service["name"]
        dependencies = service.get("dependencies", [])

        if not isinstance(dependencies, list):
            raise ValueError(f"Invalid dependencies for {name}")

        graph.add_node(
            name,
            service_type=service.get("type", "unknown")
        )

        for dependency in dependencies:
            if dependency not in registered:
                raise ValueError(
                    f"Unknown dependency: {name} -> {dependency}"
                )

            graph.add_edge(name, dependency)

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Circular dependency detected.")

    return config, graph


def get_impacted_services(failed_service, graph):
    """Return upstream services that depend on the failed service."""

    if failed_service not in graph:
        raise ValueError(f"Unknown service: {failed_service}")

    impacted = nx.ancestors(graph, failed_service)
    impacted.add(failed_service)

    return sorted(impacted)


def get_request_path_services(trace_spans):
    """Return services actually present in a request trace."""

    return sorted({
        span["service"] for span in trace_spans
    })


if __name__ == "__main__":
    config, graph = load_topology()

    print("=" * 55)
    print("TOPOLOGY V2 VALIDATION")
    print("=" * 55)

    print("System:", config["system_name"])
    print("Services:", graph.number_of_nodes())
    print("Dependencies:", graph.number_of_edges())
    print("DAG valid:", nx.is_directed_acyclic_graph(graph))

    print("\nDependency relationships:")

    for service in graph.nodes:
        print(
            f"{service} -> {list(graph.successors(service))}"
        )

    print("\nDatabase failure impact:")

    print(
        get_impacted_services(
            "database_service",
            graph
        )
    )

    print("\nTOPOLOGY V2 VALIDATION PASSED")
