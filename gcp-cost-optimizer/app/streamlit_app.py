from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcp_cost_optimizer.runner import analyze  # noqa: E402


def _temp_file(upload, suffix: str) -> Path:
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    handle.write(upload.getvalue())
    handle.close()
    return Path(handle.name)


def _money(value: float) -> str:
    return f"${value:,.0f}"


def main() -> None:
    st.set_page_config(page_title="GCP Cost Optimizer", page_icon="◈", layout="wide")
    st.title("GCP Cost Optimizer")
    st.caption("Forecast Cloud spend and rank evidence-backed savings opportunities.")

    with st.sidebar:
        st.header("Analysis input")
        use_sample = st.toggle("Use included sample", value=True)
        billing_upload = st.file_uploader("Cloud Billing export CSV", type="csv", disabled=use_sample)
        utilization_upload = st.file_uploader(
            "Utilization + metadata CSV (optional)", type="csv", disabled=use_sample
        )
        top_n = st.slider("Resources to analyze", 1, 500, 100)
        run = st.button("Analyze spend", type="primary", use_container_width=True)
        st.divider()
        st.caption("Estimates are directional. Validate SKU prices, commitments, quotas, and workload SLOs before applying changes.")

    if not run:
        st.info("Use the included sample or upload exports, then select **Analyze spend**.")
        st.code(
            "Billing: service.description, sku.description, project.id, resource.name, "
            "location.region, usage_start_time, usage_end_time, usage.amount, usage.unit, cost\n"
            "Utilization: resource_id, cpu_p95, memory_p95, network_gb_per_day, attached, "
            "last_access_days, environment",
            language="text",
        )
        return

    if use_sample:
        billing_path = ROOT / "data" / "sample_gcp_billing.csv"
        utilization_path = ROOT / "data" / "sample_utilization.csv"
    else:
        if billing_upload is None:
            st.error("Upload a Cloud Billing export CSV.")
            return
        billing_path = _temp_file(billing_upload, ".csv")
        utilization_path = _temp_file(utilization_upload, ".csv") if utilization_upload else None

    try:
        with st.spinner("Normalizing spend and evaluating optimization policies..."):
            result = analyze(billing_path, utilization_path, top_n)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        return

    a, b, c, d = st.columns(4)
    a.metric("Observed spend", _money(result.observed_cost_usd))
    b.metric("Monthly forecast", _money(result.forecast_monthly_cost_usd))
    c.metric("Potential monthly savings", _money(result.potential_monthly_savings_usd))
    d.metric("Monitoring coverage", f"{result.coverage_percent:.1f}%")

    for warning in result.warnings:
        st.warning(warning)

    overview, recommendations, inventory, export = st.tabs(
        ["Overview", "Recommendations", "Resource inventory", "Export"]
    )
    with overview:
        st.subheader("Spend by service")
        by_service: dict[str, float] = {}
        for resource in result.resources:
            by_service[resource.service] = by_service.get(resource.service, 0) + resource.forecast_monthly_cost_usd
        st.bar_chart(by_service, horizontal=True)
        st.subheader("Savings by action")
        by_action: dict[str, float] = {}
        for rec in result.recommendations:
            by_action[rec.type.value] = by_action.get(rec.type.value, 0) + rec.monthly_savings_usd
        if by_action:
            st.bar_chart(by_action, horizontal=True)
        else:
            st.info("No evidence-backed savings opportunities were found.")

    with recommendations:
        if not result.recommendations:
            st.info("No recommendations for the supplied evidence.")
        for rec in result.recommendations:
            with st.expander(
                f"{rec.type.value.replace('_', ' ').title()} · {rec.resource_id} · {_money(rec.monthly_savings_usd)}/mo",
                expanded=True,
            ):
                left, right = st.columns([2, 1])
                left.write(rec.reasoning)
                right.metric("Annual savings", _money(rec.annual_savings_usd))
                right.write(f"Confidence: **{rec.confidence:.0%}**")
                right.write(f"Risk: **{rec.risk_level}** · Effort: **{rec.effort}**")
                st.write("Recommended state", rec.recommended_state)
                if rec.prerequisites:
                    st.write("Prerequisites")
                    for item in rec.prerequisites:
                        st.write(f"- {item}")
                with st.popover("View evidence"):
                    st.json([e.model_dump(mode="json") for e in rec.evidence])

    with inventory:
        st.dataframe(
            [
                {
                    "project": r.project_id,
                    "resource": r.resource_id,
                    "service": r.service,
                    "region": r.region,
                    "observed_cost": r.observed_cost_usd,
                    "monthly_forecast": r.forecast_monthly_cost_usd,
                    "has_utilization": r.utilization is not None,
                }
                for r in result.resources
            ],
            use_container_width=True,
            hide_index=True,
        )

    with export:
        payload = json.dumps(result.model_dump(mode="json"), indent=2)
        st.download_button(
            "Download JSON report",
            payload,
            file_name="gcp-cost-optimization-report.json",
            mime="application/json",
        )
        st.json(result.model_dump(mode="json"), expanded=False)


if __name__ == "__main__":
    main()
