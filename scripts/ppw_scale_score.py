"""CLI: python -m scripts.ppw_scale_score --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import ARTIFACT_MISMATCH, run_cell


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU contention."""
    return run_cell(
        "pipelines.ppw_scale_score", (ARTIFACT_MISMATCH,), contended=True
    )


if __name__ == "__main__":
    sys.exit(main())
