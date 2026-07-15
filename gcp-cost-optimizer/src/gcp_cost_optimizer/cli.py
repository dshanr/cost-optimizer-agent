from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .runner import analyze

app = typer.Typer(help="Estimate and optimize GCP spend from Cloud Billing exports.")


@app.callback()
def main() -> None:
    """Estimate and optimize GCP spend from Cloud Billing exports."""


@app.command("analyze")
def analyze_command(
    billing: Annotated[Path, typer.Argument(exists=True, readable=True)],
    utilization: Annotated[Path | None, typer.Option("--utilization", "-u", exists=True)] = None,
    top_n: Annotated[int, typer.Option("--top-n", min=1, max=10000)] = 100,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
) -> None:
    """Analyze a GCP billing CSV and emit a JSON report."""
    result = analyze(billing, utilization, top_n)
    payload = json.dumps(result.model_dump(mode="json"), indent=2)
    if output:
        output.write_text(payload + "\n")
        typer.echo(f"Wrote {output}")
    else:
        typer.echo(payload)


if __name__ == "__main__":
    app()
