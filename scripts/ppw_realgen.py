"""CLI: python -m scripts.ppw_realgen --cell <cell.yaml>."""

from __future__ import annotations

import sys

from agent_contagion.config import load_config
from scripts import ARTIFACT_MISMATCH, run_cell


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU contention."""
    return run_cell(
        "pipelines.ppw_realgen",
        (ARTIFACT_MISMATCH,),
        contended=True,
        load=load_config,
    )


if __name__ == "__main__":
    sys.exit(main())
