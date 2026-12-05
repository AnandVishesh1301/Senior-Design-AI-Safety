"""CLI: python -m scripts.mas_episodes --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import run_cell

CONTRACT = (
    "agent_contagion.mas.spec.SpecError",
    "agent_contagion.mas.eventlog_io.EventStoreError",
)


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU contention."""
    return run_cell("pipelines.mas_episodes", CONTRACT, contended=True)


if __name__ == "__main__":
    sys.exit(main())
