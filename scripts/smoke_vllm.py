"""CLI: python -m scripts.smoke_vllm --cell <cell.yaml>."""

from __future__ import annotations

import sys

from scripts import run_cell


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU contention."""
    return run_cell("pipelines.smoke_vllm", contended=True)


if __name__ == "__main__":
    sys.exit(main())
