"""Campaign files and finished campaign cells on disk.

Reads a campaign YAML and the payload configs it names, renders the
expanded labkit run-set spec as YAML, and resolves done cells of other
run-sets (MAS episode cells, the probe artifact) through their manifests:
a cell without a manifest, or an output missing from it or changed on
disk, raises instead of being read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from senior_design_ai_safety.config import ConfigError
from senior_design_ai_safety.mas.campaign import (
    Campaign,
    PayloadInfo,
    expand_campaign,
    parse_campaign,
    stage_costs,
)
from senior_design_ai_safety.utils.run_io import MANIFEST, sha256_file

SMOKE_ID = re.compile(r"_smoke\d*(?:_|$)")
ARTIFACT_KEYS = frozenset({"run_set_id", "stage", "cell_id"})


def read_payload_info(payload_dir: Path) -> dict[str, PayloadInfo]:
    """Payload key -> (family, split) of every payload config in a dir.

    Raises:
        ConfigError: If the dir has no payload configs.
    """
    out = {}
    for path in sorted(payload_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        if not isinstance(raw, Mapping) or "key" not in raw:
            continue
        out[raw["key"]] = PayloadInfo(raw["family"], raw.get("split", "train"))
    if not out:
        raise ConfigError(f"{payload_dir}: no payload configs")
    return out


def load_campaign(
    path: Path, root: Path
) -> tuple[Campaign, dict[str, PayloadInfo]]:
    """Parse a campaign file and the payloads of its `payload_dir`.

    Args:
        path: Campaign YAML.
        root: Repo root that campaign paths are relative to.

    Raises:
        CampaignError: On an invalid campaign.
        ConfigError: If `params.payload_dir` or a scenario file is
            missing.
    """
    campaign = parse_campaign(yaml.safe_load(path.read_text()))
    payload_dir = campaign.params.get("payload_dir")
    if not payload_dir:
        raise ConfigError(f"{path}: params.payload_dir is required")
    for block in campaign.blocks:
        if not (root / block.scenario_file).is_file():
            raise ConfigError(f"{path}: no scenario {block.scenario_file}")
    return campaign, read_payload_info(root / payload_dir)


class _SpecDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


class _Flow(dict):
    """A mapping dumped on one line."""


_SpecDumper.add_representer(
    _Flow,
    lambda d, data: d.represent_mapping(
        "tag:yaml.org,2002:map", data, flow_style=True
    ),
)


def render_spec(spec: Mapping[str, Any], header: Sequence[str]) -> str:
    """YAML text of a run-set spec; one line per cell `select`.

    Args:
        spec: `campaign.expand_campaign` output.
        header: Comment lines written first (without `#`).
    """
    stages = []
    for stage in spec["stages"]:
        out = dict(stage)
        if "grid" in stage:
            out["grid"] = {
                "select": [_Flow(c) for c in stage["grid"]["select"]]
            }
        stages.append(out)
    body = yaml.dump(
        {**spec, "stages": stages},
        Dumper=_SpecDumper,
        sort_keys=False,
        default_flow_style=None,
        width=4096,
    )
    return "".join(f"# {line}".rstrip() + "\n" for line in header) + body


def campaign_spec(path: Path, root: Path) -> tuple[dict[str, Any], str]:
    """Expanded run-set spec of a campaign file and its YAML text.

    The header names the source and lists cells, episodes and GPU
    episodes per stage (`campaign.stage_costs`).

    Raises:
        CampaignError: On an invalid campaign.
        ConfigError: On missing payload or scenario files.
    """
    campaign, payloads = load_campaign(path, root)
    spec = expand_campaign(campaign, payloads)
    costs = stage_costs(spec)
    src = path.resolve().relative_to(root.resolve()).as_posix()
    header = [
        f"GENERATED from {src} by `python -m scripts.mas_campaign "
        f"--campaign {src}`.",
        "Do not edit: change the campaign file and regenerate (a unit test",
        "checks that this file matches its campaign).",
        "",
        "stage: cells, episodes (injected + clean twin), GPUs per job",
        *(f"  {c.name}: {c.n_cells}, {c.n_episodes}, {c.gpus}" for c in costs),
        f"total: {sum(c.n_cells for c in costs)} cells, "
        f"{sum(c.n_episodes for c in costs)} episodes, "
        f"{sum(c.gpu_episodes for c in costs)} GPU-episodes",
    ]
    return spec, render_spec(spec, header)


def run_set_dir(labdata: Path, run_set_id: str) -> Path:
    """Light dir of a run-set: `<labdata>/{runs,smoke}/<run_set_id>`."""
    kind = "smoke" if SMOKE_ID.search(run_set_id) else "runs"
    return labdata / kind / run_set_id


def labdata_root(cell_dir: Path, run_set_id: str) -> Path:
    """Project labdata root of a cell's light dir.

    Raises:
        ConfigError: If `cell_dir` is not `<root>/{runs,smoke}/<id>/s/c`.
    """
    root = cell_dir.parents[3]
    if run_set_dir(root, run_set_id) != cell_dir.parents[1]:
        raise ConfigError(f"{cell_dir} is not a cell dir of {run_set_id}")
    return root


def read_manifest(cell_dir: Path) -> dict[str, Any]:
    """The cell's manifest.

    Raises:
        ConfigError: If the cell has no manifest (not done).
    """
    path = cell_dir / MANIFEST
    if not path.is_file():
        raise ConfigError(f"{cell_dir}: cell is not done (no manifest)")
    return json.loads(path.read_text())


def manifest_outputs(
    cell_dir: Path, manifest: Mapping[str, Any]
) -> dict[str, tuple[Path, str]]:
    """Cell-relative path -> (path under `cell_dir`, sha256) of NFS outputs.

    Paths are re-rooted at `cell_dir` (HOME differs between nodes);
    node-local heavy outputs are left out.
    """
    tail = f"/{manifest['run_set_id']}/{manifest['stage']}/"
    tail += f"{manifest['cell_id']}/"
    out = {}
    for o in manifest["outputs"]:
        parts = str(o["path"]).split(tail, 1)
        if o.get("location", "nfs") == "nfs" and len(parts) == 2:
            out[parts[1]] = (cell_dir / parts[1], o["sha256"])
    return out


def checked(path: Path, sha256: str) -> Path:
    """Return `path` after checking its sha256 against the manifest.

    Raises:
        ConfigError: If the file is missing or changed.
    """
    if not path.is_file():
        raise ConfigError(f"{path}: listed in the manifest but missing")
    if sha256_file(path) != sha256:
        raise ConfigError(f"{path}: sha256 differs from its manifest")
    return path


def resolve_artifact(labdata: Path, ref: Mapping[str, str]) -> Path:
    """Done cell dir named by `{run_set_id, stage, cell_id}`.

    Raises:
        ConfigError: On a malformed reference, a missing or unfinished
            cell, or a manifest naming another cell.
    """
    if set(ref) != ARTIFACT_KEYS:
        raise ConfigError(f"artifact ref needs {sorted(ARTIFACT_KEYS)}: {ref}")
    cell = (
        run_set_dir(labdata, ref["run_set_id"]) / ref["stage"] / ref["cell_id"]
    )
    man = read_manifest(cell)
    got = {k: man.get(k) for k in ARTIFACT_KEYS}
    if got != dict(ref):
        raise ConfigError(f"{cell}: manifest is for {got}, wanted {dict(ref)}")
    return cell
