from pathlib import Path

from gcp_cost_optimizer.models import RecommendationType
from gcp_cost_optimizer.runner import analyze

ROOT = Path(__file__).resolve().parents[1]


def test_expected_recommendations_and_savings() -> None:
    result = analyze(
        ROOT / "data" / "sample_gcp_billing.csv",
        ROOT / "data" / "sample_utilization.csv",
    )
    by_resource = {r.resource_id: r for r in result.recommendations}

    assert by_resource["idle-batch-01"].type == RecommendationType.TERMINATE_IDLE
    assert by_resource["orphan-disk-17"].type == RecommendationType.DELETE_ORPHANED
    assert by_resource["orders-db"].type == RecommendationType.RIGHTSIZE
    assert by_resource["archive-bucket"].type == RecommendationType.STORAGE_TIER_TRANSITION
    assert by_resource["dev-worker-01"].type == RecommendationType.SCHEDULE_SHUTDOWN
    assert result.potential_monthly_savings_usd > 500
    assert result.coverage_percent > 80


def test_no_utilization_means_no_speculative_recommendations() -> None:
    result = analyze(ROOT / "data" / "sample_gcp_billing.csv")
    assert result.recommendations == []
    assert result.warnings
