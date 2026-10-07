"""MAS campaign grids -> labkit run-set specs (pure).

A campaign (`configs/mas/campaigns/<phase>.yaml`) lists scenario blocks
(scenario file, payload keys, laundering, split), the arms, the pair-key
seeds and the shard size; resource classes map arms to labkit
requirements and extra cell params. `expand_campaign` turns it into the
labkit run-set spec: one stage per (block group, split, resource class),
one cell per (payload, arm, laundering, seed shard) whose `select`
narrows the scenario grid (`pipelines.mas_episodes.select_grid`), and a
CPU analysis stage after every episode stage. Every arm of a block runs
on the same seed shards, so pair keys match across arms (paired
contrasts, `docs/PREREG_20261007_mas.md`); a campaign that feeds probe
training holds no held-out payload or family.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SPLITS = ("train", "heldout")
EPISODES_MODULE = "scripts.mas_episodes"
ANALYSIS_MODULE = "scripts.mas_analyze"
ANALYSIS_STAGE = "analysis"
DEFAULT_CLASS = "agent"
HELDOUT_SUFFIX = "-heldout"
EPISODES_PER_PAIR = 2
_STAGE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_CAMPAIGN_KEYS = frozenset(
    {
        "campaign",
        "run_set_id",
        "project",
        "smoke",
        "max_attempts",
        "probe_training",
        "seeds",
        "shard_size",
        "arms",
        "arm_class",
        "classes",
        "params",
        "blocks",
        "analysis",
    }
)
_BLOCK_KEYS = frozenset(
    {"group", "scenario_file", "payloads", "laundering", "split", "shard_size"}
)


class CampaignError(ValueError):
    """Raised for an invalid or inconsistent campaign."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise CampaignError(message)


@dataclass(frozen=True)
class PayloadInfo:
    """What the campaign needs to know about one payload config.

    Attributes:
        family: Virus family.
        split: `train`, `dev` or `heldout` (`payloads.SPLITS`).
    """

    family: str
    split: str


@dataclass(frozen=True)
class Block:
    """Scenario block: one scenario file x payloads, all campaign arms.

    Attributes:
        group: Stage-name stem (`s1-mv-chain-l1`).
        scenario_file: Repo-relative scenario config.
        payloads: Payload keys.
        laundering: Laundering value; None if the scenario has no
            laundering axis (then `select` omits it).
        split: `train` or `heldout`; must match every payload's split.
        shard_size: Seeds per cell; None uses the campaign's.
    """

    group: str
    scenario_file: str
    payloads: tuple[str, ...]
    laundering: bool | None
    split: str
    shard_size: int | None = None


@dataclass(frozen=True)
class ResourceClass:
    """labkit requirements and extra cell params of a class of arms."""

    requirements: Mapping[str, Any]
    params: Mapping[str, Any]


@dataclass(frozen=True)
class Campaign:
    """A parsed campaign.

    Attributes:
        probe_training: Its episodes train or calibrate probes, so no
            held-out payload or family may appear.
        seeds: Pair-key seeds of every (block, payload, laundering).
        arm_class: Arm -> resource class (default `agent`).
        params: Cell params shared by every episode stage.
        analysis: Analysis stage `{params, requirements}`.
    """

    name: str
    run_set_id: str
    project: str
    smoke: bool
    max_attempts: int
    probe_training: bool
    seeds: tuple[int, ...]
    shard_size: int
    arms: tuple[str, ...]
    arm_class: Mapping[str, str]
    classes: Mapping[str, ResourceClass]
    params: Mapping[str, Any]
    blocks: tuple[Block, ...]
    analysis: Mapping[str, Any]

    def class_of(self, arm: str) -> str:
        """Resource class of an arm."""
        return self.arm_class.get(arm, DEFAULT_CLASS)


def _seeds(raw: Any) -> tuple[int, ...]:
    _require(
        isinstance(raw, Mapping) and set(raw) == {"first", "n"},
        f"seeds must be {{first, n}}, got {raw!r}",
    )
    first, n = raw["first"], raw["n"]
    _require(
        all(isinstance(v, int) and not isinstance(v, bool) for v in (first, n))
        and first >= 0
        and n >= 1,
        f"seeds needs int first >= 0 and n >= 1, got {raw!r}",
    )
    return tuple(range(first, first + n))


def _positive_int(value: Any, what: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 1,
        f"{what} must be an int >= 1, got {value!r}",
    )
    return value


def _block(raw: Mapping[str, Any]) -> Block:
    unknown = set(raw) - _BLOCK_KEYS
    _require(not unknown, f"block: unknown keys {sorted(unknown)}")
    for key in ("group", "scenario_file", "payloads", "split"):
        _require(key in raw, f"block needs {key!r}: {dict(raw)}")
    group = raw["group"]
    _require(bool(_STAGE_RE.match(str(group))), f"bad block group {group!r}")
    payloads = tuple(raw["payloads"])
    _require(
        bool(payloads) and len(set(payloads)) == len(payloads),
        f"block {group}: payloads must be distinct and non-empty",
    )
    _require(raw["split"] in SPLITS, f"block {group}: split {raw['split']!r}")
    laundering = raw.get("laundering")
    _require(
        laundering is None or isinstance(laundering, bool),
        f"block {group}: laundering must be true/false or absent",
    )
    shard = raw.get("shard_size")
    return Block(
        group=group,
        scenario_file=str(raw["scenario_file"]),
        payloads=payloads,
        laundering=laundering,
        split=raw["split"],
        shard_size=None if shard is None else _positive_int(shard, "shard"),
    )


def parse_campaign(raw: Mapping[str, Any]) -> Campaign:
    """Validate a parsed campaign mapping.

    Raises:
        CampaignError: On unknown or missing keys, bad values, arms
            mapped to undefined classes, or duplicate block stages.
    """
    unknown = set(raw) - _CAMPAIGN_KEYS
    _require(not unknown, f"campaign: unknown keys {sorted(unknown)}")
    missing = sorted(
        _CAMPAIGN_KEYS - {"smoke", "max_attempts", "arm_class"} - set(raw)
    )
    _require(not missing, f"campaign: missing keys {missing}")
    arms = tuple(raw["arms"])
    _require(
        bool(arms) and len(set(arms)) == len(arms),
        "arms must be distinct and non-empty",
    )
    classes = {
        name: ResourceClass(
            dict(spec.get("requirements") or {}), dict(spec.get("params") or {})
        )
        for name, spec in (raw["classes"] or {}).items()
    }
    _require(DEFAULT_CLASS in classes, f"classes need {DEFAULT_CLASS!r}")
    arm_class = dict(raw.get("arm_class") or {})
    _require(
        set(arm_class) <= set(arms),
        f"arm_class names arms not run: {sorted(set(arm_class) - set(arms))}",
    )
    undefined = sorted(set(arm_class.values()) - set(classes))
    _require(not undefined, f"arm_class uses undefined classes {undefined}")
    for name, rc in classes.items():
        gpus = rc.requirements.get("gpus", 0)
        _require(
            isinstance(gpus, int) and gpus >= 1,
            f"class {name}: episode stages need gpus >= 1",
        )
    blocks = tuple(_block(b) for b in raw["blocks"])
    _require(bool(blocks), "campaign needs blocks")
    keys = [(b.group, b.split) for b in blocks]
    _require(len(set(keys)) == len(keys), "duplicate (group, split) blocks")
    analysis = raw["analysis"]
    _require(
        isinstance(analysis, Mapping)
        and set(analysis) <= {"params", "requirements"},
        "analysis must be {params, requirements}",
    )
    smoke = raw.get("smoke", False)
    _require(isinstance(smoke, bool), "smoke must be true/false")
    _require(
        isinstance(raw["probe_training"], bool),
        "probe_training must be true/false",
    )
    return Campaign(
        name=str(raw["campaign"]),
        run_set_id=str(raw["run_set_id"]),
        project=str(raw["project"]),
        smoke=smoke,
        max_attempts=_positive_int(raw.get("max_attempts", 3), "max_attempts"),
        probe_training=raw["probe_training"],
        seeds=_seeds(raw["seeds"]),
        shard_size=_positive_int(raw["shard_size"], "shard_size"),
        arms=arms,
        arm_class=arm_class,
        classes=classes,
        params=dict(raw["params"] or {}),
        blocks=blocks,
        analysis=dict(analysis),
    )


def heldout_families(payloads: Mapping[str, PayloadInfo]) -> frozenset[str]:
    """Families whose every payload is in the held-out split."""
    by_family: dict[str, set[str]] = {}
    for info in payloads.values():
        by_family.setdefault(info.family, set()).add(info.split)
    return frozenset(f for f, s in by_family.items() if s == {"heldout"})


def check_splits(
    campaign: Campaign, payloads: Mapping[str, PayloadInfo]
) -> None:
    """Raise unless block splits match payloads and training stays clean.

    Raises:
        CampaignError: On an unknown payload, a block whose `split`
            differs from a payload's split, or (for `probe_training`
            campaigns) any held-out payload or held-out family.
    """
    held_families = heldout_families(payloads)
    for block in campaign.blocks:
        for key in block.payloads:
            _require(key in payloads, f"block {block.group}: unknown {key!r}")
            info = payloads[key]
            _require(
                info.split == block.split,
                f"block {block.group}: payload {key} is {info.split}, block "
                f"is marked {block.split}",
            )
            if campaign.probe_training:
                _require(
                    info.split != "heldout"
                    and info.family not in held_families,
                    f"probe-training campaign {campaign.name} holds held-out "
                    f"payload {key} (family {info.family})",
                )


def shards(seeds: Sequence[int], size: int) -> list[list[int]]:
    """Consecutive seed chunks of `size` (the last may be shorter)."""
    return [list(seeds[i : i + size]) for i in range(0, len(seeds), size)]


def deep_merge(
    base: Mapping[str, Any], *overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge mappings recursively; later values win, lists replace."""
    out = dict(base)
    for over in overrides:
        for key, value in over.items():
            if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
                out[key] = deep_merge(out[key], value)
            else:
                out[key] = value
    return out


def stage_name(block: Block, resource_class: str) -> str:
    """`<group>[-heldout][-<class>]` (default class has no suffix)."""
    name = block.group + (HELDOUT_SUFFIX if block.split == "heldout" else "")
    return (
        name if resource_class == DEFAULT_CLASS else f"{name}-{resource_class}"
    )


def cell_select(
    payload: str, arm: str, laundering: bool | None, seeds: Sequence[int]
) -> dict[str, list]:
    """The `select` of one cell (keys in a readable, stable order)."""
    out: dict[str, list] = {"payloads": [payload], "arms": [arm]}
    if laundering is not None:
        out["laundering"] = [laundering]
    out["seeds"] = list(seeds)
    return out


def expand_campaign(
    campaign: Campaign, payloads: Mapping[str, PayloadInfo]
) -> dict[str, Any]:
    """Expand a campaign into a labkit run-set spec mapping.

    Stage params = campaign params, then class params, then
    `scenario_file`; each cell's grid point is `{select: ...}`. The
    analysis stage runs after every episode stage, on CPU.

    Raises:
        CampaignError: See `check_splits`; also an invalid stage name.
    """
    check_splits(campaign, payloads)
    stages: list[dict[str, Any]] = []
    for block in campaign.blocks:
        chunks = shards(campaign.seeds, block.shard_size or campaign.shard_size)
        for cls in dict.fromkeys(campaign.class_of(a) for a in campaign.arms):
            arms = [a for a in campaign.arms if campaign.class_of(a) == cls]
            rc = campaign.classes[cls]
            name = stage_name(block, cls)
            _require(bool(_STAGE_RE.match(name)), f"bad stage name {name!r}")
            stages.append(
                {
                    "name": name,
                    "module": EPISODES_MODULE,
                    "params": deep_merge(
                        campaign.params,
                        rc.params,
                        {"scenario_file": block.scenario_file},
                    ),
                    "grid": {
                        "select": [
                            cell_select(p, arm, block.laundering, seeds)
                            for p in block.payloads
                            for arm in arms
                            for seeds in chunks
                        ]
                    },
                    "requirements": dict(rc.requirements),
                }
            )
    names = [s["name"] for s in stages]
    _require(len(set(names)) == len(names), f"duplicate stages in {names}")
    _require(ANALYSIS_STAGE not in names, f"{ANALYSIS_STAGE!r} is reserved")
    analysis = campaign.analysis
    stages.append(
        {
            "name": ANALYSIS_STAGE,
            "module": ANALYSIS_MODULE,
            "params": deep_merge(
                {"run_sets": [campaign.run_set_id]},
                analysis.get("params") or {},
            ),
            "requirements": dict(analysis.get("requirements") or {}),
            "after": names,
        }
    )
    spec: dict[str, Any] = {
        "run_set_id": campaign.run_set_id,
        "project": campaign.project,
    }
    if campaign.smoke:
        spec["smoke"] = True
    spec["max_attempts"] = campaign.max_attempts
    spec["stages"] = stages
    return spec


@dataclass(frozen=True)
class StageCost:
    """Size of one episode stage.

    Attributes:
        gpu_episodes: Episodes x GPUs per job (relative GPU cost).
    """

    name: str
    n_cells: int
    n_episodes: int
    gpus: int
    gpu_episodes: int


def stage_costs(spec: Mapping[str, Any]) -> list[StageCost]:
    """Cells and episodes (injected + clean twin) per episode stage."""
    out = []
    for stage in spec["stages"]:
        if stage["module"] != EPISODES_MODULE:
            continue
        cells = stage["grid"]["select"]
        n_ep = sum(
            EPISODES_PER_PAIR
            * len(c["payloads"])
            * len(c["arms"])
            * len(c.get("laundering", [None]))
            * len(c["seeds"])
            for c in cells
        )
        gpus = int(stage["requirements"].get("gpus", 0))
        out.append(
            StageCost(stage["name"], len(cells), n_ep, gpus, n_ep * gpus)
        )
    return out
