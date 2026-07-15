from __future__ import annotations

from uuid import uuid4

from .models import Evidence, Recommendation, RecommendationType, ResourceSummary


def _money(value: float) -> float:
    return round(max(value, 0), 2)


def _rec(
    resource: ResourceSummary,
    kind: RecommendationType,
    savings_rate: float,
    confidence: float,
    reasoning: str,
    evidence: list[Evidence],
    recommended_state: dict[str, object],
    *,
    effort: str = "low",
    risk: str = "low",
    prerequisites: list[str] | None = None,
    rollback: str | None = None,
) -> Recommendation:
    monthly = _money(resource.forecast_monthly_cost_usd * savings_rate)
    return Recommendation(
        recommendation_id=str(uuid4()),
        type=kind,
        resource_id=resource.resource_id,
        service=resource.service,
        project_id=resource.project_id,
        region=resource.region,
        current_state={"forecast_monthly_cost_usd": resource.forecast_monthly_cost_usd},
        recommended_state=recommended_state,
        monthly_savings_usd=monthly,
        annual_savings_usd=round(monthly * 12, 2),
        confidence=confidence,
        effort=effort,
        risk_level=risk,
        reasoning=reasoning,
        evidence=evidence,
        prerequisites=prerequisites or [],
        rollback_plan=rollback,
    )


def optimize_resource(resource: ResourceSummary) -> list[Recommendation]:
    if resource.resource_id.startswith("unattributed:") or resource.forecast_monthly_cost_usd <= 0:
        return []
    util = resource.utilization
    service = resource.service.lower()
    sku = resource.sku.lower()
    billing = Evidence(
        description="Monthly cost forecast from the uploaded billing period",
        source="billing_export",
        data={
            "observed_cost_usd": resource.observed_cost_usd,
            "observed_days": resource.observed_days,
            "forecast_monthly_cost_usd": resource.forecast_monthly_cost_usd,
        },
    )

    if util and ("persistent disk" in service or "persistent disk" in sku or "storage" in sku) and util.attached is False:
        return [
            _rec(
                resource,
                RecommendationType.DELETE_ORPHANED,
                1.0,
                0.96,
                "Resource metadata marks this billed disk as unattached; snapshot it if needed, then delete it.",
                [billing, Evidence(description="Attachment state", source="resource_metadata", data={"attached": False})],
                {"lifecycle": "snapshot_then_delete"},
                prerequisites=["Confirm no instance or recovery workflow references the disk", "Create a final snapshot if retention is required"],
                rollback="Restore a disk from the retained snapshot.",
            )
        ]

    is_compute = "compute engine" in service or "compute" in service
    if is_compute and util:
        cpu = util.cpu_p95
        net = util.network_gb_per_day
        if cpu is not None and cpu < 5 and net is not None and net < 0.1:
            return [
                _rec(
                    resource,
                    RecommendationType.TERMINATE_IDLE,
                    0.9,
                    0.9,
                    f"CPU p95 is {cpu:.1f}% and network is {net:.2f} GB/day, indicating an idle VM.",
                    [billing, Evidence(description="Idle signals", source="cloud_monitoring", data={"cpu_p95_percent": cpu, "network_gb_per_day": net, "measurement_days": util.measurement_days})],
                    {"lifecycle": "snapshot_then_stop_or_delete"},
                    risk="medium",
                    prerequisites=["Confirm ownership and maintenance windows", "Snapshot boot and data disks"],
                    rollback="Recreate or restart the VM from the snapshot.",
                )
            ]

        memory = util.memory_p95
        if cpu is not None and cpu < 20 and (memory is None or memory < 50):
            return [
                _rec(
                    resource,
                    RecommendationType.RIGHTSIZE,
                    0.45,
                    0.84 if memory is not None else 0.72,
                    "Sustained p95 utilization leaves enough headroom to test a machine type with roughly half the current capacity.",
                    [billing, Evidence(description="Rightsizing signals", source="cloud_monitoring", data={"cpu_p95_percent": cpu, "memory_p95_percent": memory, "measurement_days": util.measurement_days}), Evidence(description="Rightsizing policy", source="policy", data={"target_cpu_ceiling_percent": 60, "estimated_savings_rate": 0.45})],
                    {"machine_shape": "approximately_50_percent_smaller", "validation_window_days": 14},
                    effort="medium",
                    risk="medium",
                    prerequisites=["Validate CPU, memory, disk and network headroom", "Load-test the candidate machine type"],
                    rollback="Stop the VM and restore the original machine type.",
                )
            ]

        env = (util.environment or resource.labels.get("environment") or resource.labels.get("env") or "").lower()
        if env in {"dev", "development", "test", "qa", "sandbox"}:
            return [
                _rec(
                    resource,
                    RecommendationType.SCHEDULE_SHUTDOWN,
                    0.65,
                    0.82,
                    f"This VM is labeled {env}; a weekday working-hours schedule can remove most off-hours runtime.",
                    [billing, Evidence(description="Environment classification", source="resource_metadata", data={"environment": env}), Evidence(description="Schedule policy", source="policy", data={"assumed_runtime_reduction_percent": 65})],
                    {"schedule": "weekdays_08:00_to_19:00", "timezone": "project_local"},
                    prerequisites=["Confirm team working hours and timezone", "Exclude batch windows and on-call systems"],
                    rollback="Disable the resource policy schedule.",
                )
            ]

        if resource.usage_hours >= 600 and cpu is not None and cpu >= 20:
            return [
                _rec(
                    resource,
                    RecommendationType.PURCHASE_COMMITMENT,
                    0.2,
                    0.68,
                    "The VM shows steady monthly usage and is not underutilized; evaluate a 1-year Compute Engine commitment.",
                    [billing, Evidence(description="Steady usage", source="billing_export", data={"usage_hours": resource.usage_hours}), Evidence(description="Commitment estimate", source="policy", data={"conservative_savings_rate": 0.20})],
                    {"commercial_model": "1_year_flexible_cud", "coverage_target_percent": 70},
                    effort="medium",
                    risk="medium",
                    prerequisites=["Model aggregate eligible spend by region", "Confirm a 12-month demand floor"],
                )
            ]

    if "cloud sql" in service and util and util.cpu_p95 is not None and util.cpu_p95 < 25:
        return [
            _rec(
                resource,
                RecommendationType.RIGHTSIZE,
                0.3,
                0.76,
                "Cloud SQL CPU p95 is below 25%; test the next smaller tier while preserving memory and I/O headroom.",
                [billing, Evidence(description="Database utilization", source="cloud_monitoring", data={"cpu_p95_percent": util.cpu_p95, "memory_p95_percent": util.memory_p95})],
                {"tier": "next_smaller_supported_tier", "validation_window_days": 14},
                effort="medium",
                risk="medium",
                prerequisites=["Review memory, connections, storage throughput and replica load"],
                rollback="Resize the instance back to its original tier.",
            )
        ]

    if "cloud storage" in service and util and util.last_access_days is not None and util.last_access_days >= 90:
        return [
            _rec(
                resource,
                RecommendationType.STORAGE_TIER_TRANSITION,
                0.4,
                0.78,
                f"Objects have not been accessed for {util.last_access_days} days; apply lifecycle transitions after checking retrieval needs.",
                [billing, Evidence(description="Object access age", source="resource_metadata", data={"last_access_days": util.last_access_days}), Evidence(description="Tiering estimate", source="policy", data={"estimated_savings_rate": 0.40})],
                {"storage_class": "Nearline_or_Coldline", "lifecycle_rule": True},
                prerequisites=["Model retrieval and early-deletion charges", "Exclude legal-hold and latency-sensitive prefixes"],
                rollback="Remove the lifecycle rule and restore the storage class for active objects.",
            )
        ]
    return []


def optimize(resources: list[ResourceSummary]) -> list[Recommendation]:
    recs = [rec for resource in resources for rec in optimize_resource(resource)]
    return sorted(recs, key=lambda x: x.monthly_savings_usd, reverse=True)
