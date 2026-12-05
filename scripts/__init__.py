"""Access layer: one CLI per pipeline, all run through `run_cell`."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from agent_contagion.config import CellConfig, ConfigError, load_config
from agent_contagion.serving_io import GpuContendedError
from agent_contagion.utils.logging_setup import setup_logging
from agent_contagion.utils.run_io import IdentityDriftError

ARTIFACT_MISMATCH = "agent_contagion.ppw_hf_io.ArtifactMismatchError"


def _resolve(name: str) -> type[Exception]:
    module, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def run_cell(
    module: str,
    contract: Sequence[str] = (),
    *,
    contended: bool = False,
    load: Callable[[Path], CellConfig] = load_config,
) -> int:
    """Run `module.run` on the cell named by `--cell`.

    The pipeline and the `contract` errors are imported after the arguments
    are parsed, so `--help` loads no model library.

    Args:
        module: Pipeline module with a `run(cfg)`.
        contract: Dotted names of the errors that exit 2, besides
            `ConfigError` and `IdentityDriftError`.
        contended: Exit 75 on `GpuContendedError`.
        load: Reader of the cell file.

    Returns:
        Exit code: 0 done, 2 contract error, 75 retry.
    """
    ap = argparse.ArgumentParser(description=f"Run {module} on one cell.")
    ap.add_argument("--cell", type=Path, required=True)
    args = ap.parse_args()
    setup_logging()
    pipeline = importlib.import_module(module)
    errors = (ConfigError, IdentityDriftError, *map(_resolve, contract))
    retry = (GpuContendedError,) if contended else ()
    try:
        pipeline.run(load(args.cell))
    except errors as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    except retry as err:
        print(f"GPU contended, retry: {err}", file=sys.stderr)
        return 75
    return 0
