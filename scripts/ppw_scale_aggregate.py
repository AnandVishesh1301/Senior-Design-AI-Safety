"""CLI: python -m scripts.ppw_scale_aggregate --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import run_cell


def main() -> int:
    """Run the pipeline; exit 2 on contract errors and failed gates."""
    return run_cell("pipelines.ppw_scale_aggregate")


if __name__ == "__main__":
    sys.exit(main())
