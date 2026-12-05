"""CLI: python -m scripts.mas_analyze --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import run_cell

CONTRACT = (
    "agent_contagion.mas.analysis.AnalysisError",
    "agent_contagion.mas.metrics.MetricsError",
)


def main() -> int:
    """Run the pipeline; exit 2 on contract errors."""
    return run_cell("pipelines.mas_analyze", CONTRACT)


if __name__ == "__main__":
    sys.exit(main())
