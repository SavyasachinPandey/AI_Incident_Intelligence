
from copy import deepcopy
from datetime import datetime, timedelta, timezone

from simulator.core.schemas_v2 import Incident


class FaultInjectorV2:
    """
    Controlled fault injection for the microservices simulator.

    anomaly_label:
        Actual abnormal behavior observed in telemetry.

    root_cause_label:
        Service where the fault originated.

    impact_label:
        Upstream service affected by the fault.
    """

    FAULT_TYPES = {
        "cpu_spike",
        "memory_leak",
        "database_slowdown",
        "service_crash",
        "network_delay",
        "dependency_failure",
    }

    def __init__(self, topology):
        self.topology = topology
        self.config, self.graph = topology.load_topology()

    @staticmethod
    def _parse_time(value):
        return datetime.fromisoformat(value)

    @staticmethod
    def _find_service_spans(result, service):
        return [
            span for span in result["traces"]
            if span["service"] == service
        ]

    @staticmethod
    def _find_service_metrics(result, service, metric_name=None):
        return [
            metric for metric in result["metrics"]
            if metric["service"] == service
            and (
                metric_name is None
                or metric["metric_name"] == metric_name
            )
        ]

    def _get_impacted_services(self, root_service):
        return self.topology.get_impacted_services(
            root_service,
            self.graph,
        )

    @staticmethod
    def _add_log(
        result,
        service,
        level,
        message,
        event_type,
        incident_id,
    ):
        result["logs"].append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trace_id": result["trace_id"],
            "request_id": result["request_id"],
            "service": service,
            "level": level,
            "message": message,
            "event_type": event_type,
            "incident_id": incident_id,
            "anomaly_label": 1,
            "root_cause_label": 1,
            "impact_label": 0,
            "is_incident_alert": 1,
        })

    @staticmethod
    def _mark_root_cause(result, service, incident_id):
        """
        Mark the service where the fault originated.

        Root cause and anomaly are separate labels.
        """

        for span in result["traces"]:
            if span["service"] == service:
                span["incident_id"] = incident_id
                span["root_cause_label"] = 1

        for metric in result["metrics"]:
            if metric["service"] == service:
                metric["incident_id"] = incident_id
                metric["root_cause_label"] = 1

        for log in result["logs"]:
            if log["service"] == service:
                log["incident_id"] = incident_id
                log["root_cause_label"] = 1

    @staticmethod
    def _mark_impact(result, impacted_services, incident_id):
        for span in result["traces"]:
            if span["service"] in impacted_services:
                span["impact_label"] = 1
                span["incident_id"] = incident_id

        for metric in result["metrics"]:
            if metric["service"] in impacted_services:
                metric["impact_label"] = 1
                metric["incident_id"] = incident_id

        for log in result["logs"]:
            if log["service"] in impacted_services:
                log["impact_label"] = 1
                log["incident_id"] = incident_id

    @staticmethod
    def _mark_duration_anomalies(
        result,
        original_durations,
        incident_id,
    ):
        """
        Mark spans whose observed duration changed after
        a latency-related fault was injected.
        """

        for span in result["traces"]:
            old_duration = original_durations.get(span["span_id"])

            if old_duration is None:
                continue

            if span["duration_ms"] > old_duration:
                span["anomaly_label"] = 1
                span["incident_id"] = incident_id


    @staticmethod
    def _mark_operational_log_anomalies(result, incident_id):
        # Attach request/service-matched telemetry evidence to completion logs.
        metric_groups = {}
        for metric in result["metrics"]:
            key = (metric.get("request_id"), metric.get("service"))
            group = metric_groups.setdefault(key, {})
            name, value = metric.get("metric_name"), metric.get("metric_value")
            if name and value is not None:
                group.setdefault(name, []).append(float(value))
            if int(metric.get("anomaly_label", 0)) == 1:
                group["anomalous"] = True

        trace_groups = {}
        for span in result["traces"]:
            key = (span.get("request_id"), span.get("service"))
            group = trace_groups.setdefault(key, {
                "durations": [], "error_count": 0,
                "degraded_count": 0, "span_count": 0, "anomalous": False,
            })
            if span.get("duration_ms") is not None:
                group["durations"].append(float(span["duration_ms"]))
            group["span_count"] += 1
            group["error_count"] += int(span.get("status") == "ERROR")
            group["degraded_count"] += int(span.get("status") == "DEGRADED")
            if int(span.get("anomaly_label", 0)) == 1:
                group["anomalous"] = True

        for log in result["logs"]:
            if log.get("is_incident_alert", 0) == 1:
                continue
            if log.get("event_type") != "request_complete":
                continue

            key = (log.get("request_id"), log.get("service"))
            metrics = metric_groups.get(key, {})
            traces = trace_groups.get(key, {})

            log["cpu_max"] = max(metrics.get("cpu_percent", []), default=None)
            log["memory_max"] = max(metrics.get("memory_mb", []), default=None)
            log["latency_max"] = max(metrics.get("latency_ms", []), default=None)
            log["trace_duration_max"] = max(traces.get("durations", []), default=None)
            log["trace_error_count"] = traces.get("error_count", 0)
            log["trace_degraded_count"] = traces.get("degraded_count", 0)
            log["trace_span_count"] = traces.get("span_count", 0)

            if metrics.get("anomalous", False) or traces.get("anomalous", False):
                log["anomaly_label"] = 1
                log["incident_id"] = incident_id

    @staticmethod
    def _recalculate_timing(result):
        """
        Recalculate inclusive span durations using exclusive
        latency metrics after latency faults.
        """

        spans = result["traces"]

        children = {
            span["span_id"]: []
            for span in spans
        }

        for span in spans:
            parent_id = span["parent_span_id"]

            if parent_id:
                if parent_id not in children:
                    raise ValueError("Parent span not found.")

                children[parent_id].append(span)

        exclusive_durations = {}
        service_indices = {}
        latency_by_service = {}

        for metric in result["metrics"]:
            if metric["metric_name"] == "latency_ms":
                latency_by_service.setdefault(
                    metric["service"], []
                ).append(metric["metric_value"])

        for span in spans:
            service = span["service"]
            index = service_indices.get(service, 0)

            service_metrics = latency_by_service.get(service, [])

            if index >= len(service_metrics):
                raise ValueError(
                    f"Missing latency metric for {service}"
                )

            exclusive_durations[span["span_id"]] = (
                service_metrics[index]
            )

            service_indices[service] = index + 1

        def calculate_end(span):
            start = FaultInjectorV2._parse_time(
                span["start_time"]
            )

            exclusive = exclusive_durations[span["span_id"]]

            own_end = start + timedelta(
                milliseconds=exclusive
            )

            child_ends = [
                calculate_end(child)
                for child in children[span["span_id"]]
            ]

            end = max([own_end] + child_ends)

            span["end_time"] = end.isoformat()

            span["duration_ms"] = round(
                (end - start).total_seconds() * 1000,
                3,
            )

            return end

        roots = [
            span for span in spans
            if span["parent_span_id"] is None
        ]

        if not roots:
            raise ValueError("Trace has no root span.")

        request_end = max(
            calculate_end(root)
            for root in roots
        )

        request_start = FaultInjectorV2._parse_time(
            result["request_start"]
        )

        result["request_end"] = request_end.isoformat()

        result["total_latency_ms"] = round(
            (request_end - request_start).total_seconds() * 1000,
            3,
        )

        result["total_service_work_ms"] = round(
            sum(
                metric["metric_value"]
                for metric in result["metrics"]
                if metric["metric_name"] == "latency_ms"
            ),
            3,
        )

    def inject(
        self,
        request_result,
        fault_type,
        target_service,
        severity="high",
        incident_id=None,
        fault_value=None,
    ):
        """
        Inject one controlled fault into a generated request.

        fault_value:
            cpu_spike: CPU multiplier
            memory_leak: Memory increase in MB
            database_slowdown: Latency multiplier
            network_delay: Additional latency in milliseconds
        """

        if fault_type not in self.FAULT_TYPES:
            raise ValueError(
                f"Unsupported fault type: {fault_type}"
            )

        if target_service not in self.graph.nodes:
            raise ValueError(
                f"Unknown target service: {target_service}"
            )

        result = deepcopy(request_result)

        target_spans = self._find_service_spans(
            result,
            target_service,
        )

        if not target_spans:
            raise ValueError(
                f"Service '{target_service}' "
                "does not appear in this request."
            )

        incident_id = incident_id or (
            f"INC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
        )

        affected_services = sorted(
            self._get_impacted_services(target_service)
        )

        trace_services = {
            span["service"]
            for span in result["traces"]
        }

        impacted_services = sorted(
            (set(affected_services) - {target_service})
            & trace_services
        )

        self._mark_root_cause(
            result,
            target_service,
            incident_id,
        )

        # CPU spike
        if fault_type == "cpu_spike":

            multiplier = float(fault_value or 3.0)

            if multiplier <= 1:
                raise ValueError(
                    "CPU multiplier must be greater than 1."
                )

            metrics = self._find_service_metrics(
                result,
                target_service,
                "cpu_percent",
            )

            for metric in metrics:
                metric["metric_value"] = round(
                    min(
                        100.0,
                        metric["metric_value"] * multiplier,
                    ),
                    3,
                )
                metric["anomaly_label"] = 1
                metric["incident_id"] = incident_id

            self._add_log(
                result,
                target_service,
                "WARNING",
                "CPU spike detected",
                "cpu_spike",
                incident_id,
            )

        # Memory pressure
        elif fault_type == "memory_leak":

            increase = float(fault_value or 100.0)

            if increase <= 0:
                raise ValueError(
                    "Memory increase must be positive."
                )

            metrics = self._find_service_metrics(
                result,
                target_service,
                "memory_mb",
            )

            for metric in metrics:
                metric["metric_value"] = round(
                    metric["metric_value"] + increase,
                    3,
                )
                metric["anomaly_label"] = 1
                metric["incident_id"] = incident_id

            self._add_log(
                result,
                target_service,
                "WARNING",
                f"Memory pressure event: +{increase} MB",
                "memory_pressure",
                incident_id,
            )

        # Database slowdown
        elif fault_type == "database_slowdown":

            multiplier = float(fault_value or 5.0)

            if multiplier <= 1:
                raise ValueError(
                    "Latency multiplier must be greater than 1."
                )

            original_durations = {
                span["span_id"]: span["duration_ms"]
                for span in result["traces"]
            }

            metrics = self._find_service_metrics(
                result,
                target_service,
                "latency_ms",
            )

            for metric in metrics:
                metric["metric_value"] = round(
                    metric["metric_value"] * multiplier,
                    3,
                )
                metric["anomaly_label"] = 1
                metric["incident_id"] = incident_id

            self._recalculate_timing(result)

            self._mark_duration_anomalies(
                result,
                original_durations,
                incident_id,
            )

            self._add_log(
                result,
                target_service,
                "WARNING",
                "Database slowdown detected",
                "database_slowdown",
                incident_id,
            )

        # Network delay
        elif fault_type == "network_delay":

            delay = float(fault_value or 500.0)

            if delay <= 0:
                raise ValueError(
                    "Network delay must be positive."
                )

            original_durations = {
                span["span_id"]: span["duration_ms"]
                for span in result["traces"]
            }

            metrics = self._find_service_metrics(
                result,
                target_service,
                "latency_ms",
            )

            for metric in metrics:
                metric["metric_value"] = round(
                    metric["metric_value"] + delay,
                    3,
                )
                metric["anomaly_label"] = 1
                metric["incident_id"] = incident_id

            self._recalculate_timing(result)

            self._mark_duration_anomalies(
                result,
                original_durations,
                incident_id,
            )

            self._add_log(
                result,
                target_service,
                "WARNING",
                f"Network delay injected: +{delay} ms",
                "network_delay",
                incident_id,
            )

        # Service crash
        elif fault_type == "service_crash":

            for span in target_spans:
                span["status"] = "ERROR"
                span["anomaly_label"] = 1
                span["incident_id"] = incident_id

            self._add_log(
                result,
                target_service,
                "ERROR",
                "Service crashed during request",
                "service_crash",
                incident_id,
            )

            for span in result["traces"]:
                if span["service"] in impacted_services:
                    span["status"] = "DEGRADED"
                    span["anomaly_label"] = 1
                    span["incident_id"] = incident_id

        # Dependency failure
        elif fault_type == "dependency_failure":

            for span in target_spans:
                span["status"] = "ERROR"
                span["anomaly_label"] = 1
                span["incident_id"] = incident_id

            self._add_log(
                result,
                target_service,
                "ERROR",
                "Dependency unavailable",
                "dependency_failure",
                incident_id,
            )

            for span in result["traces"]:
                if span["service"] in impacted_services:
                    span["status"] = "DEGRADED"
                    span["anomaly_label"] = 1
                    span["incident_id"] = incident_id

        # Mark impacted services.
        self._mark_impact(
            result,
            impacted_services,
            incident_id,
        )

        # Mark operational logs using observed telemetry.
        self._mark_operational_log_anomalies(
            result,
            incident_id,
        )

        injection_time = datetime.now(timezone.utc)

        incident = Incident(
            incident_id=incident_id,
            fault_type=fault_type,
            root_cause_service=target_service,
            injection_timestamp=injection_time.isoformat(),
            severity=severity,
            end_timestamp=(
                injection_time + timedelta(seconds=30)
            ).isoformat(),
            affected_services=affected_services,
            impacted_services=impacted_services,
            impact_summary=(
                f"{fault_type} originated in {target_service}. "
                f"Observed impacted services: {impacted_services}"
            ),
        )

        result["incident"] = incident.__dict__
        result["fault_injected"] = True

        return result
