"""CLI: python -m scripts.probe_train_eval --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

import pipelines.probe_train_eval as probe_train_eval
from senior_design_ai_safety.config import ConfigError, load_config
from senior_design_ai_safety.mas.eventlog_io import EventStoreError
from senior_design_ai_safety.probes.labels import TurnTableError
from senior_design_ai_safety.utils.logging_setup import setup_logging
from senior_design_ai_safety.utils.run_io import IdentityDriftError


def main() -> int:
    """Run the pipeline; exit 2 on contract errors, 75 on GPU OOM."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    setup_logging()
    try:
        probe_train_eval.run(load_config(ap.parse_args().cell))
    except (
        ConfigError,
        IdentityDriftError,
        EventStoreError,
        TurnTableError,
    ) as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    except torch.cuda.OutOfMemoryError as err:
        print(f"GPU contended (OOM), retry: {err}", file=sys.stderr)
        return 75
    return 0


if __name__ == "__main__":
    sys.exit(main())
