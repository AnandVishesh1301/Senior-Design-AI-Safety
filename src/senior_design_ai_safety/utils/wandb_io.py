"""Opt-in W&B logging for headline cells (RESEARCH_DESIGN_CONTRACTS.md §5).

A cell logs only when its params carry a `wandb` block; otherwise every call
here is a no-op. Runs are grouped by run-set, `job_type` is the stage, the
name is `<stage>/<cell_id>`, and the run id is derived from the cell so a
labkit retry resumes the same run instead of creating a duplicate.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from senior_design_ai_safety.config import CellConfig, ConfigError

ENTITY = "anandvh-university-of-cincinnati"
PROJECT = "Senior Design MAS Safety F26"
TRACKS = frozenset(
    {"ppw-replication", "ppw-scaling", "mas-sandbox", "probes", "wiring-test"}
)


def run_settings(cfg: CellConfig, track: str) -> dict[str, Any] | None:
    """Resolve `wandb.init` kwargs for a cell, or None if it does not log.

    Args:
        cfg: The cell; logging is enabled by `params.wandb` (a mapping with
            optional `project`, `entity`, `tags`, `mode`).
        track: Workstream tag; one of `TRACKS`.

    Raises:
        ConfigError: Unknown track or a malformed `wandb` block.
    """
    block = cfg.params.get("wandb")
    if not block:
        return None
    if track not in TRACKS:
        raise ConfigError(f"unknown W&B track {track!r}; expected {TRACKS}")
    if not isinstance(block, Mapping):
        raise ConfigError(f"params.wandb must be a mapping, got {block!r}")
    smoke = os.environ.get("LAB_SMOKE") == "1"
    tags = [track, *block.get("tags", ()), *(["smoke"] if smoke else [])]
    key = f"{cfg.project}/{cfg.run_set_id}/{cfg.stage}/{cfg.cell_id}"
    out_dir = (
        (cfg.paths.cell_local or cfg.paths.cell_nfs) if cfg.paths else None
    )
    return {
        "entity": block.get("entity", ENTITY),
        "project": block.get("project", PROJECT),
        "group": cfg.run_set_id,
        "job_type": cfg.stage,
        "name": f"{cfg.stage}/{cfg.cell_id}",
        "id": hashlib.sha256(key.encode()).hexdigest()[:24],
        "resume": "allow",
        "tags": sorted(set(tags)),
        "mode": block.get("mode", "online"),
        "dir": str(out_dir) if out_dir else None,
        "config": {
            "run_set_id": cfg.run_set_id,
            "stage": cfg.stage,
            "cell_id": cfg.cell_id,
            "code_sha": cfg.code_sha,
            "node": os.environ.get("LAB_NODE", ""),
            "smoke": smoke,
            "params": {k: v for k, v in cfg.params.items() if k != "wandb"},
        },
    }


@contextmanager
def wandb_run(cfg: CellConfig, track: str) -> Iterator[Any | None]:
    """Yield a W&B run for a logging cell, else None; always finishes it.

    The run is finished with exit code 1 if the block raises (the error is
    re-raised), so failed cells show as failed in W&B.
    """
    settings = run_settings(cfg, track)
    if settings is None:
        yield None
        return
    import wandb

    if settings["dir"]:
        os.makedirs(settings["dir"], exist_ok=True)
    run = wandb.init(**settings)
    try:
        yield run
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()
