"""CLI: python -m scripts.ppw_nullprep --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import run_cell


def main() -> int:
    """Run the pipeline; exit 2 on contract errors (incl. pin mismatch)."""
    return run_cell("pipelines.ppw_nullprep")


if __name__ == "__main__":
    sys.exit(main())
