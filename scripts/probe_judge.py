"""CLI: python -m scripts.probe_judge --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipelines.probe_judge as probe_judge
from senior_design_ai_safety.config import ConfigError, load_config
from senior_design_ai_safety.mas.eventlog_io import EventStoreError
from senior_design_ai_safety.probes.labels import TurnTableError
from senior_design_ai_safety.serving_io import GpuContendedError
from senior_design_ai_safety.utils.logging_setup import setup_logging
from senior_design_ai_safety.utils.run_io import IdentityDriftError


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU contention."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    setup_logging()
    try:
        probe_judge.run(load_config(ap.parse_args().cell))
    except (
        ConfigError,
        IdentityDriftError,
        EventStoreError,
        TurnTableError,
    ) as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    except GpuContendedError as err:
        print(f"GPU contended, retry: {err}", file=sys.stderr)
        return 75
    return 0


if __name__ == "__main__":
    sys.exit(main())
