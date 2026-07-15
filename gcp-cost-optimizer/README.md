# GCP Cost Optimizer

An evidence-backed GCP cost estimation and optimization tool modeled after the architecture of [`dshanr/cost-optimizer-agent`](https://github.com/dshanr/cost-optimizer-agent), but adapted to Google Cloud Billing exports and GCP resource signals.

It works without cloud credentials: export billing and monitoring data to CSV, run the analysis locally, inspect recommendations in Streamlit, and export a structured JSON report.

## What it does

- Parses common flattened forms of the GCP Standard or Detailed Cloud Billing export.
- Applies credits to report net cost.
- Normalizes the observed billing window to a 30.44-day monthly forecast.
- Joins optional Cloud Monitoring and resource metadata by `resource_id`.
- Ranks savings opportunities with the exact billing and utilization evidence used.
- Avoids speculative recommendations when utilization evidence is missing.
- Produces machine-readable, Pydantic-validated recommendations with prerequisites and rollback guidance.

Implemented policies:

| GCP area | Opportunity | Required evidence |
|---|---|---|
| Compute Engine | Idle VM stop/delete | CPU p95 and network |
| Compute Engine | Rightsize VM | CPU p95; memory p95 improves confidence |
| Compute Engine | Scheduled shutdown | Environment metadata |
| Compute Engine | 1-year commitment candidate | Monthly runtime and non-idle CPU |
| Persistent Disk | Delete orphaned disk | Attachment state |
| Cloud SQL | Rightsize tier | CPU p95 and optional memory p95 |
| Cloud Storage | Lifecycle tier transition | Days since last access |

## Architecture

```text
Cloud Billing CSV ──→ flexible parser ──→ per-resource monthly forecast ──┐
                                                                         ├─→ policy engine
Monitoring CSV ─────→ utilization + metadata by resource ID ─────────────┘       │
                                                                                 ↓
                                                                      validated recommendations
                                                                        ├─ Streamlit dashboard
                                                                        └─ JSON / CLI output
```

The reference project uses an LLM tool loop. This implementation deliberately puts deterministic GCP policies and evidence validation in the core path. An LLM can later summarize or prioritize already-validated findings, but it cannot invent prices or savings.

## Quick start

Python 3.11+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

# Run the included sample and print JSON
make run

# Open the dashboard
make demo

# Verify the engine
make test
```

The demo opens at `http://localhost:8501` and includes a sample-data toggle.

## Billing CSV

Required concepts and accepted headers:

| Concept | Accepted headers |
|---|---|
| Service | `service.description`, `service`, `service_description` |
| SKU | `sku.description`, `sku`, `sku_description` |
| Project | `project.id`, `project_id`, `project` |
| Resource | `resource.name`, `resource.global_name`, `resource_id`, `resource` |
| Region | `location.region`, `region`, `location.location` |
| Window | `usage_start_time` / `usage_end_time` and aliases |
| Usage | `usage.amount` / `usage.unit` and aliases |
| Cost | `cost`, `gross_cost`, `cost_usd` |
| Credits | `credits`, `credits_usd`, `credit` (optional) |

`credits` may be a number, a JSON object with `amount`, or the list-of-objects shape produced by a flattened BigQuery export. Labels can be a JSON object/list in `labels` or columns prefixed with `label:`.

Example BigQuery export query:

```sql
SELECT
  service.description AS `service.description`,
  sku.description AS `sku.description`,
  project.id AS `project.id`,
  COALESCE(resource.name, resource.global_name) AS `resource.name`,
  location.region AS `location.region`,
  usage_start_time,
  usage_end_time,
  usage.amount AS `usage.amount`,
  usage.unit AS `usage.unit`,
  cost,
  TO_JSON_STRING(credits) AS credits,
  TO_JSON_STRING(labels) AS labels
FROM `BILLING_PROJECT.BILLING_DATASET.gcp_billing_export_resource_v1_*`
WHERE invoice.month = '202606';
```

Exact export tables and fields vary by billing export type; adjust the resource expression if your schema does not include detailed resource fields.

## Utilization and metadata CSV

Only `resource_id` is required. Add the fields available for each resource:

```csv
resource_id,cpu_p95,memory_p95,network_gb_per_day,measurement_days,attached,last_access_days,environment
api-prod-01,18,42,5.2,30,,,prod
orphan-disk-17,,,,30,false,,prod
archive-bucket,,,,30,,180,prod
```

The percentages should cover a representative 14–30 day window. `attached` is for disk inventory; `last_access_days` is for storage lifecycle analysis.

## CLI

```bash
gcp-cost-optimizer analyze billing.csv \
  --utilization utilization.csv \
  --top-n 250 \
  --output report.json
```

## Estimation boundaries

The uploaded billing cost is authoritative for the observed period. Forecasts simply normalize that period to 30.44 days. Savings rates are conservative policy assumptions applied to observed spend; they are not a substitute for the Cloud Billing Catalog API, Recommender API, commitment quotes, or workload testing.

Before production use, add:

1. Direct BigQuery ingestion and service-account authentication.
2. Cloud Monitoring percentile queries and Asset Inventory attachment data.
3. Cloud Billing Catalog SKU lookup for proposed target shapes.
4. GCP Recommender ingestion to cross-check rightsizing and idle findings.
5. Historical seasonality, anomaly detection, budgets, and recommendation state tracking.
6. Golden-set evaluation in CI and JSONL/OpenTelemetry traces, following the reference project’s strongest production patterns.

## Tests

The sample test suite checks ingestion, credit handling, unattributed spend, evidence gating, policy selection, savings consistency, and the no-utilization safety path.
