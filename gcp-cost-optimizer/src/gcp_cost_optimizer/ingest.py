from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .models import BillingLineItem, ResourceSummary, Utilization


class IngestError(ValueError):
    pass


ALIASES = {
    "service": ("service.description", "service", "service_description"),
    "sku": ("sku.description", "sku", "sku_description"),
    "project": ("project.id", "project_id", "project"),
    "resource": ("resource.name", "resource.global_name", "resource_id", "resource"),
    "region": ("location.region", "region", "location.location"),
    "start": ("usage_start_time", "usage_start", "start_time"),
    "end": ("usage_end_time", "usage_end", "end_time"),
    "amount": ("usage.amount", "usage_amount", "amount"),
    "unit": ("usage.unit", "usage_unit", "unit"),
    "cost": ("cost", "gross_cost", "cost_usd"),
    "credits": ("credits", "credits_usd", "credit"),
}


def _column(fieldnames: list[str], name: str, required: bool = True) -> str | None:
    for alias in ALIASES[name]:
        if alias in fieldnames:
            return alias
    if required:
        raise IngestError(f"missing {name} column; accepted names: {', '.join(ALIASES[name])}")
    return None


def _dt(value: str) -> datetime:
    value = value.strip()
    if not value:
        raise ValueError("empty timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _credit(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return float(value)
    if isinstance(parsed, list):
        return sum(float(item.get("amount", 0)) for item in parsed if isinstance(item, dict))
    if isinstance(parsed, dict):
        return float(parsed.get("amount", 0))
    return float(parsed)


def _labels(row: dict[str, str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    raw = row.get("labels") or row.get("resource.labels")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                labels.update({str(k): str(v) for k, v in parsed.items()})
            elif isinstance(parsed, list):
                labels.update(
                    {str(x["key"]): str(x["value"]) for x in parsed if "key" in x and "value" in x}
                )
        except json.JSONDecodeError:
            pass
    for key, value in row.items():
        if key.startswith("label:") and value:
            labels[key.removeprefix("label:")] = value
    return labels


def parse_billing_csv(path: Path) -> list[BillingLineItem]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise IngestError("billing CSV is empty")
        fields = list(reader.fieldnames)
        cols = {name: _column(fields, name, required=name != "credits") for name in ALIASES}
        items: list[BillingLineItem] = []
        for line_no, row in enumerate(reader, start=2):
            try:
                resource = (row.get(cols["resource"] or "") or "").strip()
                project = (row.get(cols["project"] or "") or "unknown-project").strip()
                sku = (row.get(cols["sku"] or "") or "Unknown SKU").strip()
                if not resource:
                    resource = f"unattributed:{project}:{sku}"
                gross = float(row[cols["cost"] or "cost"] or 0)
                credits = _credit(row.get(cols["credits"] or ""))
                digest = hashlib.sha1(
                    f"{line_no}:{resource}:{row.get(cols['start'] or '', '')}".encode()
                ).hexdigest()[:16]
                items.append(
                    BillingLineItem(
                        line_item_id=digest,
                        service=(row.get(cols["service"] or "") or "Unknown").strip(),
                        sku=sku,
                        project_id=project,
                        resource_id=resource,
                        region=(row.get(cols["region"] or "") or "global").strip(),
                        usage_start=_dt(row[cols["start"] or "usage_start_time"]),
                        usage_end=_dt(row[cols["end"] or "usage_end_time"]),
                        usage_amount=float(row[cols["amount"] or "usage.amount"] or 0),
                        usage_unit=(row.get(cols["unit"] or "") or "unit").strip(),
                        gross_cost_usd=round(gross, 6),
                        credits_usd=round(credits, 6),
                        net_cost_usd=round(gross + credits, 6),
                        labels=_labels(row),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise IngestError(f"line {line_no}: {exc}") from exc
    return items


def parse_utilization_csv(path: Path | None) -> dict[str, Utilization]:
    if path is None:
        return {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "resource_id" not in reader.fieldnames:
            raise IngestError("utilization CSV must contain resource_id")
        result: dict[str, Utilization] = {}
        for line_no, row in enumerate(reader, start=2):
            try:
                data: dict[str, object] = {"resource_id": row["resource_id"]}
                for key in ("cpu_p95", "memory_p95", "network_gb_per_day"):
                    if row.get(key, "").strip():
                        data[key] = float(row[key])
                for key in ("measurement_days", "last_access_days"):
                    if row.get(key, "").strip():
                        data[key] = int(row[key])
                if row.get("attached", "").strip():
                    data["attached"] = row["attached"].strip().lower() in {"1", "true", "yes"}
                if row.get("environment", "").strip():
                    data["environment"] = row["environment"].strip().lower()
                item = Utilization.model_validate(data)
                result[item.resource_id] = item
            except (TypeError, ValueError) as exc:
                raise IngestError(f"utilization line {line_no}: {exc}") from exc
    return result


def aggregate(
    items: list[BillingLineItem], utilization: dict[str, Utilization] | None = None
) -> list[ResourceSummary]:
    if not items:
        return []
    utilization = utilization or {}
    grouped: dict[tuple[str, str, str], list[BillingLineItem]] = defaultdict(list)
    for item in items:
        grouped[(item.project_id, item.resource_id, item.service)].append(item)
    min_start = min(item.usage_start for item in items)
    max_end = max(item.usage_end for item in items)
    observed_days = max((max_end - min_start).total_seconds() / 86400, 1.0)
    month_factor = 30.44 / observed_days
    summaries: list[ResourceSummary] = []
    for (project, resource, service), group in grouped.items():
        cost = sum(x.net_cost_usd for x in group)
        hours = sum(
            x.usage_amount
            for x in group
            if x.usage_unit.lower() in {"h", "hr", "hrs", "hour", "hours"}
        )
        labels: dict[str, str] = {}
        for item in group:
            labels.update(item.labels)
        summaries.append(
            ResourceSummary(
                resource_id=resource,
                service=service,
                sku=max(group, key=lambda x: x.net_cost_usd).sku,
                project_id=project,
                region=group[0].region,
                observed_cost_usd=round(cost, 2),
                forecast_monthly_cost_usd=round(max(cost * month_factor, 0), 2),
                usage_hours=round(hours, 2),
                observed_days=round(observed_days, 2),
                labels=labels,
                utilization=utilization.get(resource),
            )
        )
    return sorted(summaries, key=lambda x: x.forecast_monthly_cost_usd, reverse=True)
