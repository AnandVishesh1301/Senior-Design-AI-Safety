"""CLI: python -m scripts.ppw_throughput --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipelines.ppw_throughput as ppw_throughput
from senior_design_ai_safety.config import ConfigError, load_config
from senior_design_ai_safety.ppw_hf_io import ArtifactMismatchError
from senior_design_ai_safety.serving_io import GpuContendedError
from senior_design_ai_safety.utils.logging_setup import setup_logging
from senior_design_ai_safety.utils.run_io import IdentityDriftError


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU contention."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    args = ap.parse_args()
    setup_logging()
    try:
        ppw_throughput.run(load_config(args.cell))
    except (ConfigError, IdentityDriftError, ArtifactMismatchError) as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    except GpuContendedError as err:
        print(f"GPU contended, retry: {err}", file=sys.stderr)
        return 75
    return 0


if __name__ == "__main__":
    sys.exit(main())
