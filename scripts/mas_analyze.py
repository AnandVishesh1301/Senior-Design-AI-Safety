"""CLI: python -m scripts.mas_analyze --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipelines.mas_analyze as mas_analyze
from agent_contagion.config import ConfigError, load_config
from agent_contagion.mas.analysis import AnalysisError
from agent_contagion.mas.metrics import MetricsError
from agent_contagion.utils.logging_setup import setup_logging
from agent_contagion.utils.run_io import IdentityDriftError


def main() -> int:
    """Run the pipeline; exit 2 on contract errors."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    setup_logging()
    try:
        mas_analyze.run(load_config(ap.parse_args().cell))
    except (
        ConfigError,
        IdentityDriftError,
        AnalysisError,
        MetricsError,
    ) as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
