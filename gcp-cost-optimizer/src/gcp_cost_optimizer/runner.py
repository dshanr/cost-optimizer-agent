from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .ingest import aggregate, parse_billing_csv, parse_utilization_csv
from .models import AnalysisResult
from .optimizer import optimize


def analyze(billing_csv: Path, utilization_csv: Path | None = None, top_n: int = 100) -> AnalysisResult:
    items = parse_billing_csv(billing_csv)
    utilization = parse_utilization_csv(utilization_csv)
    resources = aggregate(items, utilization)[:top_n]
    recommendations = optimize(resources)
    observed = round(sum(item.net_cost_usd for item in items), 2)
    forecast = round(sum(resource.forecast_monthly_cost_usd for resource in resources), 2)
    savings = round(sum(rec.monthly_savings_usd for rec in recommendations), 2)
    attributed = sum(r.forecast_monthly_cost_usd for r in resources if not r.resource_id.startswith("unattributed:"))
    covered = sum(r.forecast_monthly_cost_usd for r in resources if r.utilization is not None)
    warnings: list[str] = []
    if not utilization:
        warnings.append("No utilization export supplied; recommendations requiring Cloud Monitoring evidence are skipped.")
    if any(r.resource_id.startswith("unattributed:") for r in resources):
        warnings.append("Some billing rows lack resource identifiers and cannot receive resource-level recommendations.")
    return AnalysisResult(
        generated_at=datetime.now(timezone.utc),
        observed_cost_usd=observed,
        forecast_monthly_cost_usd=forecast,
        potential_monthly_savings_usd=savings,
        potential_annual_savings_usd=round(savings * 12, 2),
        coverage_percent=round(100 * covered / attributed, 1) if attributed else 0,
        resources=resources,
        recommendations=recommendations,
        warnings=warnings,
    )
