from pathlib import Path

from gcp_cost_optimizer.ingest import aggregate, parse_billing_csv, parse_utilization_csv

ROOT = Path(__file__).resolve().parents[1]


def test_parse_and_aggregate_sample() -> None:
    items = parse_billing_csv(ROOT / "data" / "sample_gcp_billing.csv")
    util = parse_utilization_csv(ROOT / "data" / "sample_utilization.csv")
    resources = aggregate(items, util)

    assert len(items) == 7
    assert len(resources) == 7
    assert sum(i.net_cost_usd for i in items) == 1850
    assert resources[0].resource_id == "orders-db"
    assert resources[0].utilization is not None


def test_unattributed_rows_are_retained() -> None:
    items = parse_billing_csv(ROOT / "data" / "sample_gcp_billing.csv")
    resources = aggregate(items)
    assert any(r.resource_id.startswith("unattributed:shop-analytics") for r in resources)
