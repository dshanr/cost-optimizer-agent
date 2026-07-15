import pytest
from pydantic import ValidationError

from gcp_cost_optimizer.models import Evidence, Recommendation, RecommendationType


def test_annual_savings_must_match_monthly() -> None:
    with pytest.raises(ValidationError):
        Recommendation(
            recommendation_id="x",
            type=RecommendationType.RIGHTSIZE,
            resource_id="r",
            service="Compute Engine",
            project_id="p",
            region="us-central1",
            current_state={},
            recommended_state={},
            monthly_savings_usd=10,
            annual_savings_usd=100,
            confidence=0.8,
            effort="low",
            risk_level="low",
            reasoning="test",
            evidence=[Evidence(description="test", source="policy", data={})],
        )
