"""CLI: python -m scripts.ppw_nullscore --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import ARTIFACT_MISMATCH, run_cell


def main() -> int:
    """Run the pipeline; exit 2 on contract errors (incl. pin mismatch)."""
    return run_cell("pipelines.ppw_nullscore", (ARTIFACT_MISMATCH,))


if __name__ == "__main__":
    sys.exit(main())
