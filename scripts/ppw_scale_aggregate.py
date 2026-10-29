"""CLI: python -m scripts.ppw_scale_aggregate --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipelines.ppw_scale_aggregate as ppw_scale_aggregate
from senior_design_ai_safety.config import ConfigError, load_config
from senior_design_ai_safety.utils.logging_setup import setup_logging
from senior_design_ai_safety.utils.run_io import IdentityDriftError


def main() -> int:
    """Run the pipeline; exit 2 on contract errors and failed gates."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    args = ap.parse_args()
    setup_logging()
    try:
        ppw_scale_aggregate.run(load_config(args.cell))
    except (ConfigError, IdentityDriftError) as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
