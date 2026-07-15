.PHONY: install test run demo

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

run:
	gcp-cost-optimizer analyze data/sample_gcp_billing.csv --utilization data/sample_utilization.csv

demo:
	streamlit run app/streamlit_app.py
