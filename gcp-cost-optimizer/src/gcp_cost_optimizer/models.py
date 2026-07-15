from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BillingLineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_item_id: str
    service: str
    sku: str
    project_id: str
    resource_id: str
    region: str
    usage_start: datetime
    usage_end: datetime
    usage_amount: float
    usage_unit: str
    gross_cost_usd: float
    credits_usd: float = 0.0
    net_cost_usd: float
    labels: dict[str, str] = Field(default_factory=dict)


class Utilization(BaseModel):
    model_config = ConfigDict(extra="ignore")

    resource_id: str
    cpu_p95: float | None = Field(default=None, ge=0, le=100)
    memory_p95: float | None = Field(default=None, ge=0, le=100)
    network_gb_per_day: float | None = Field(default=None, ge=0)
    measurement_days: int = Field(default=30, ge=1)
    attached: bool | None = None
    last_access_days: int | None = Field(default=None, ge=0)
    environment: str | None = None


class ResourceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resource_id: str
    service: str
    sku: str
    project_id: str
    region: str
    observed_cost_usd: float
    forecast_monthly_cost_usd: float
    usage_hours: float
    observed_days: float
    labels: dict[str, str] = Field(default_factory=dict)
    utilization: Utilization | None = None


class RecommendationType(str, Enum):
    TERMINATE_IDLE = "terminate_idle"
    RIGHTSIZE = "rightsize"
    DELETE_ORPHANED = "delete_orphaned"
    SCHEDULE_SHUTDOWN = "schedule_shutdown"
    PURCHASE_COMMITMENT = "purchase_commitment"
    STORAGE_TIER_TRANSITION = "storage_tier_transition"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    source: Literal["billing_export", "cloud_monitoring", "resource_metadata", "policy"]
    data: dict[str, Any]


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommendation_id: str
    type: RecommendationType
    resource_id: str
    service: str
    project_id: str
    region: str
    current_state: dict[str, Any]
    recommended_state: dict[str, Any]
    monthly_savings_usd: float = Field(ge=0)
    annual_savings_usd: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    effort: Literal["low", "medium", "high"]
    risk_level: Literal["low", "medium", "high"]
    reasoning: str
    evidence: list[Evidence]
    prerequisites: list[str] = Field(default_factory=list)
    rollback_plan: str | None = None

    @model_validator(mode="after")
    def validate_savings(self) -> "Recommendation":
        if abs(self.annual_savings_usd - self.monthly_savings_usd * 12) > 0.02:
            raise ValueError("annual savings must equal monthly savings x 12")
        return self


class AnalysisResult(BaseModel):
    generated_at: datetime
    observed_cost_usd: float
    forecast_monthly_cost_usd: float
    potential_monthly_savings_usd: float
    potential_annual_savings_usd: float
    coverage_percent: float
    resources: list[ResourceSummary]
    recommendations: list[Recommendation]
    warnings: list[str] = Field(default_factory=list)
