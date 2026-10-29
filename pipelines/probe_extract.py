"""Probe activation extraction (GPU stage) over MAS sandbox turn tables.

Replays the exact witnessed token ids of every turn of the source MAS
cells through the pinned HF model (`activations_io.extract_features`:
bf16 weights, fp32 pooling/projections, forward hooks on decoder blocks)
and stores sites P, Rmean, M, Delta (pooled, per block) and R (per token,
at `token_blocks`). Rows of the dev families (and their clean twins) use
the `dev` plan (all blocks); the rest use the `rest` plan (a pre-chosen
candidate band). Heavy token stores are node-local, so the stage runs on
the node that served the MAS cells (`params.node`, requirements `nodes`).

Parity (no serving activations exist; critic G-D3): a seeded subset of
`parity.n_turns` turns is replayed again one sequence per batch (the
online sidecar's batching) at the parity blocks; `metrics.json` records
feature agreement and `probe_train_eval` compares probe scores.

Params: `source` {`run_set_id`, `cells`: ["<stage>/<cell_id>"]}, `node`,
`model` {`model_id`, `revision`, `dtype`, `attn_implementation`},
`site_rule` (`activations_io.SiteRule` keys), `dev_families`, `plans`
{`dev`, `rest`: `activations_io.ExtractionPlan` keys}, `chunk_turns`,
`parity` {`n_turns`, `seed`, optional `blocks` (default: the `rest`
band)}, optional `check_gpu_class`
(default true) and `device` (default `cuda`). Outputs: heavy
`activations/{dev,rest,parity}/c*/` (safetensors shard + index per
chunk); light `results/index.parquet`, `results/turns.parquet` (source
rows + `source_cell`, `group`), `results/chunks.json`, `metrics.json`,
manifest last.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from loguru import logger
from safetensors import safe_open

from senior_design_ai_safety.activations_io import (
    INDEX,
    ExtractionPlan,
    ModelSpec,
    ReplayItem,
    ShardWriter,
    SiteRule,
    device_class,
    extract_features,
    feature_parity,
    index_header,
    load_model,
    replay_items_from_turns,
)
from senior_design_ai_safety.config import CellConfig, ConfigError
from senior_design_ai_safety.mas.eventlog_io import TokenFetcher
from senior_design_ai_safety.mas.report_io import write_columns, write_table
from senior_design_ai_safety.probes.labels import TurnTable, validate_turn_table
from senior_design_ai_safety.utils.run_io import (
    MANIFEST,
    atomic_write_json,
    check_identity,
    sha256_file,
    write_manifest,
)

GROUPS = ("dev", "rest")
PARITY = "parity"
TURNS_FILE = "results/turns.parquet"
TOKEN_DIR = "raw/tokens"
REQUIRED = (
    "source",
    "node",
    "model",
    "site_rule",
    "dev_families",
    "plans",
    "chunk_turns",
    "parity",
)
_SMOKE_ID = re.compile(r".*_smoke\d+")


# ------------------------------------------------------- shared helpers


def this_node() -> str:
    """Lab node name (`LAB_NODE`, else the short hostname)."""
    return os.environ.get("LAB_NODE") or socket.gethostname().split(".")[0]


def cell_dir(project: str, run_set_id: str, cell: str) -> Path:
    """Light dir `~/labdata/<project>/{runs,smoke}/<run_set>/<stage>/<cell>`."""
    tree = "smoke" if _SMOKE_ID.fullmatch(run_set_id) else "runs"
    return Path.home() / "labdata" / project / tree / run_set_id / cell


def read_manifest(light: Path, run_set_id: str, cell: str) -> dict[str, Any]:
    """Manifest of a done cell, checked to be that cell.

    Raises:
        ConfigError: No manifest or a manifest of another cell.
    """
    path = light / MANIFEST
    if not path.is_file():
        raise ConfigError(f"{light}: cell is not done (no manifest)")
    man = json.loads(path.read_text())
    got = f"{man.get('run_set_id')}/{man.get('stage')}/{man.get('cell_id')}"
    if got != f"{run_set_id}/{cell}":
        raise ConfigError(f"{path}: manifest is for {got}")
    return man


def manifest_file(man: Mapping[str, Any], suffix: str) -> tuple[Path, str]:
    """(path, sha256) of the manifest output whose path ends with `suffix`.

    Raises:
        ConfigError: No such output or not readable on this node.
    """
    hits = [o for o in man["outputs"] if o["path"].endswith(suffix)]
    if len(hits) != 1:
        raise ConfigError(f"{len(hits)} outputs end with {suffix!r}")
    path = Path(hits[0]["path"])
    if not path.is_file():
        raise ConfigError(
            f"{path} ({hits[0]['location']}) is not readable on {this_node()}"
        )
    return path, hits[0]["sha256"]


def checked_file(man: Mapping[str, Any], suffix: str) -> Path:
    """`manifest_file` with its sha256 verified.

    Raises:
        ConfigError: Missing file or sha256 mismatch.
    """
    path, sha = manifest_file(man, suffix)
    if sha256_file(path) != sha:
        raise ConfigError(f"{path}: sha256 differs from the manifest")
    return path


@dataclass(frozen=True)
class SourceCell:
    """A done MAS cell whose turns the probe stages read.

    Attributes:
        name: `<stage>/<cell_id>` (the `source_cell` column).
        light: Light cell dir.
        heavy: Heavy cell dir on this node (None if not needed).
        manifest: Its manifest.
    """

    name: str
    light: Path
    heavy: Path | None
    manifest: Mapping[str, Any]


def resolve_source(
    project: str,
    run_set_id: str,
    cell: str,
    *,
    node: str | None,
) -> SourceCell:
    """Resolve a MAS cell; with `node`, also its node-local token dir.

    Raises:
        ConfigError: The cell is not done, or its token stores are not on
            `node` or `node` is not this node.
    """
    light = cell_dir(project, run_set_id, cell)
    man = read_manifest(light, run_set_id, cell)
    heavy = None
    if node is not None:
        if node != this_node():
            raise ConfigError(
                f"params.node={node} but running on {this_node()}"
            )
        tokens = [o for o in man["outputs"] if f"/{TOKEN_DIR}/" in o["path"]]
        if not tokens:
            raise ConfigError(f"{light}: manifest lists no token shards")
        locs = {o["location"] for o in tokens}
        if locs != {f"local:{node}"}:
            raise ConfigError(f"{light}: token shards on {sorted(locs)}")
        heavy = Path(tokens[0]["path"]).parents[2]
    return SourceCell(cell, light, heavy, man)


def resolve_sources(
    project: str, source: Mapping[str, Any], node: str | None
) -> list[SourceCell]:
    """Resolve `source` {`run_set_id`, `cells`}.

    Raises:
        ConfigError: Bad `source` or an unresolvable cell.
    """
    cells = list(source.get("cells") or ())
    if (
        not source.get("run_set_id")
        or not cells
        or len(set(cells)) < len(cells)
    ):
        raise ConfigError(f"source needs run_set_id and unique cells: {source}")
    return [
        resolve_source(project, source["run_set_id"], c, node=node)
        for c in cells
    ]


def load_turn_columns(
    sources: Sequence[SourceCell],
) -> dict[str, list[Any]]:
    """Concatenated raw turn columns of the sources (+ `source_cell`).

    Raises:
        ConfigError: Column sets differ between cells.
    """
    out: dict[str, list[Any]] = {}
    for src in sources:
        cols = pq.read_table(checked_file(src.manifest, TURNS_FILE)).to_pydict()
        cols["source_cell"] = [src.name] * len(next(iter(cols.values())))
        if out and set(out) != set(cols):
            raise ConfigError(
                f"{src.name}: turn columns {sorted(cols)} != {sorted(out)}"
            )
        for k, v in cols.items():
            out.setdefault(k, []).extend(v)
    return out


def token_fetchers(
    sources: Sequence[SourceCell],
) -> dict[str, TokenFetcher]:
    """`source_cell` -> token fetcher over its heavy dir (shards verified).

    Raises:
        ConfigError: A token shard differs from its manifest hash.
    """
    out = {}
    for src in sources:
        if src.heavy is None:
            raise ConfigError(f"{src.name}: no heavy dir resolved")
        for o in src.manifest["outputs"]:
            if f"/{TOKEN_DIR}/" in o["path"]:
                if sha256_file(Path(o["path"])) != o["sha256"]:
                    raise ConfigError(f"{o['path']}: sha256 mismatch")
        out[src.name] = TokenFetcher(src.heavy)
    return out


def replay_items(
    table: TurnTable,
    rows: Sequence[int],
    fetchers: Mapping[str, TokenFetcher],
    model_key: str,
) -> list[ReplayItem]:
    """Replay items of table rows (in the given order)."""
    out = []
    cols = ("generation_event_id", "model", "token_shard", "token_row")
    for r in rows:
        row = {c: table[c][r] for c in cols}
        row["prompt_len"] = int(table["prompt_len"][r])
        row["output_len"] = int(table["output_len"][r])
        span = table["newest_peer_span"][r]
        row["newest_peer_span"] = None if span[0] < 0 else span.tolist()
        fetch = fetchers[str(table["source_cell"][r])]
        out += replay_items_from_turns([row], fetch, model_key)
    return out


def dev_mask(table: TurnTable, dev_families: Sequence[str]) -> np.ndarray:
    """Rows of pairs whose injected episodes carry a dev family."""
    fams = frozenset(dev_families)
    inj = table["injected"] & np.isin(table["payload_family"], list(fams))
    return np.isin(table["pair_key"], table["pair_key"][inj])


# ------------------------------------------------------------- chunks


def _chunk_ok(chunk: Path, gids: Sequence[str], header: Mapping) -> bool:
    index = chunk / INDEX
    if not index.is_file():
        return False
    idx = json.loads(index.read_text())
    got = [r["generation_event_id"] for r in idx["rows"]]
    if got != list(gids) or idx["header"] != json.loads(json.dumps(header)):
        return False
    return all(
        sha256_file(chunk / s["file"]) == s["sha256"] for s in idx["shards"]
    )


def read_chunk(
    chunk: Path, keys: Sequence[str] | None, *, verify: bool
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Index and the requested tensors (all if None) of one chunk dir.

    Raises:
        ConfigError: Not one shard, unknown keys or a sha256 mismatch.
    """
    idx = json.loads((chunk / INDEX).read_text())
    if len(idx["shards"]) != 1:
        raise ConfigError(f"{chunk}: expected one shard")
    shard = idx["shards"][0]
    path = chunk / shard["file"]
    if verify and sha256_file(path) != shard["sha256"]:
        raise ConfigError(f"{path}: sha256 differs from its index")
    want = list(idx["keys"] if keys is None else keys)
    unknown = sorted(set(want) - set(idx["keys"]))
    if unknown:
        raise ConfigError(f"{chunk}: unknown keys {unknown}")
    with safe_open(str(path), framework="pt") as fh:
        return idx, {k: fh.get_tensor(k) for k in want}


def extract_chunks(
    model: torch.nn.Module,
    items: Sequence[ReplayItem],
    rule: SiteRule,
    plan: ExtractionPlan,
    header: Mapping[str, Any],
    out_dir: Path,
    chunk_turns: int,
) -> tuple[list[dict[str, Any]], float]:
    """Extract items in chunks; reuse verified chunks of an earlier attempt.

    A partial chunk dir is left as is; its retry goes to a new dir.

    Returns:
        Per chunk {dir, n, gids, index sha256} and forward seconds spent.
    """
    out, spent = [], 0.0
    for k in range(0, len(items), chunk_turns):
        part = items[k : k + chunk_turns]
        gids = [it.generation_event_id for it in part]
        name = f"c{k // chunk_turns:05d}"
        done = [
            d
            for d in sorted(out_dir.glob(f"{name}*"))
            if _chunk_ok(d, gids, header)
        ]
        if done:
            chunk = done[0]
        else:
            chunk = out_dir / name
            if chunk.exists():
                chunk = out_dir / f"{name}-{time.time_ns()}"
            t0 = time.perf_counter()
            feats = extract_features(model, part, rule, plan)
            dev = next(model.parameters()).device
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            spent += time.perf_counter() - t0
            writer = ShardWriter(chunk, header)
            writer.add(feats)
            writer.close()
        out.append(
            {
                "dir": chunk.name,
                "n": len(part),
                "index_sha256": sha256_file(chunk / INDEX),
            }
        )
    return out, spent


def run_device(p: Mapping[str, Any]) -> str:
    """`params.device` (default `cuda`); never falls back to the CPU.

    Raises:
        ConfigError: CUDA requested but unavailable.
    """
    device = str(p.get("device", "cuda"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ConfigError(f"device {device} requested but CUDA is unavailable")
    return device


def check_params(p: Mapping[str, Any]) -> None:
    """Raise ConfigError on missing or malformed params."""
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise ConfigError(f"probe_extract params missing {missing}")
    if set(p["plans"]) != set(GROUPS):
        raise ConfigError(f"plans must be {GROUPS}, got {sorted(p['plans'])}")
    if int(p["chunk_turns"]) < 1 or int(p["parity"]["n_turns"]) < 1:
        raise ConfigError("chunk_turns and parity.n_turns must be >= 1")
    excl = {
        g: sorted(p["plans"][g].get("exclude_token_ids") or ()) for g in GROUPS
    }
    if excl["dev"] != excl["rest"]:
        raise ConfigError(f"plans exclude different token ids: {excl}")


def parity_plan(
    p: Mapping[str, Any], exclude: frozenset[int]
) -> ExtractionPlan:
    """Plan of the parity replay (P and Rmean; one turn per chunk).

    Blocks default to the `rest` band, so every selectable block is
    covered.
    """
    blocks = p["parity"].get("blocks", p["plans"]["rest"]["blocks"])
    return ExtractionPlan(
        sites=frozenset({"P", "Rmean"}),
        blocks=None if blocks is None else tuple(blocks),
        token_blocks=(),
        exclude_token_ids=exclude,
        max_tokens_per_batch=int(p["plans"]["rest"]["max_tokens_per_batch"]),
    )


def run(cfg: CellConfig) -> None:
    """Extract activations of the source turns; manifest last."""
    if cfg.paths is None or cfg.paths.cell_local is None:
        raise ConfigError("probe_extract needs a node-local heavy dir")
    p = cfg.params
    check_params(p)
    light, heavy = cfg.paths.cell_nfs, cfg.paths.cell_local
    sources = resolve_sources(cfg.project, p["source"], str(p["node"]))
    spec = ModelSpec(**p["model"])
    rule = SiteRule.from_mapping(p["site_rule"])
    plans = {g: ExtractionPlan.from_mapping(p["plans"][g]) for g in GROUPS}
    columns = load_turn_columns(sources)
    table = validate_turn_table(columns, spec.key)
    is_dev = dev_mask(table, p["dev_families"])
    ident = {
        "params": {k: v for k, v in p.items() if k != "wandb"},
        "sources": {s.name: s.manifest["run_identity"] for s in sources},
        "turns_sha256": {
            s.name: manifest_file(s.manifest, TURNS_FILE)[1] for s in sources
        },
    }
    if check_identity(light, ident):
        logger.info("cell {} already done; skip", cfg.cell_id)
        return
    model = load_model(spec, run_device(p))
    gpu = device_class(model)
    served = {g for v in table["gpu_class"] for g in str(v).split(",")}
    if p.get("check_gpu_class", True) and served != {gpu}:
        raise ConfigError(
            f"replay GPU {gpu!r} != MAS serving GPUs {sorted(served)} (PV1)"
        )
    fetchers = token_fetchers(sources)
    act_root = heavy / "activations"
    chunks: dict[str, list[dict[str, Any]]] = {}
    index_rows: list[dict[str, Any]] = []
    timing: dict[str, Any] = {}
    for group in GROUPS:
        rows = np.flatnonzero(is_dev if group == "dev" else ~is_dev)
        if not len(rows):
            chunks[group] = []
            continue
        items = replay_items(table, rows, fetchers, spec.key)
        header = index_header(model, spec, rule, plans[group])
        chunks[group], spent = extract_chunks(
            model,
            items,
            rule,
            plans[group],
            header,
            act_root / group,
            int(p["chunk_turns"]),
        )
        timing[group] = {"n": len(items), "forward_s": spent}
        index_rows += _index_rows(act_root / group, group, chunks[group])
    check_p_index(table, index_rows)
    parity = _parity(p, table, model, rule, plans, fetchers, spec, act_root)
    timing[PARITY] = parity.pop("timing")
    chunks[PARITY] = parity.pop("chunks")
    group_col = np.where(is_dev, "dev", "rest").tolist()
    outputs = [
        write_columns(
            {**columns, "group": group_col}, light / "results" / "turns.parquet"
        )
    ]
    outputs += write_table(index_rows, light / "results" / "index.parquet")
    chunks_path = light / "results" / "chunks.json"
    atomic_write_json(chunks_path, {"root": str(act_root), "chunks": chunks})
    metrics = {
        "n_turns": len(table),
        "n_dev": int(is_dev.sum()),
        "n_rest": int((~is_dev).sum()),
        "gpu_class": gpu,
        "model": spec.key,
        "timing": timing,
        "parity": parity,
        "sources": [s.name for s in sources],
    }
    metrics_path = light / "metrics.json"
    atomic_write_json(metrics_path, metrics)
    heavy_files = sorted(
        f for f in act_root.rglob("*") if f.is_file() and _listed(f, chunks)
    )
    write_manifest(
        light,
        cfg,
        ident,
        [*outputs, chunks_path, metrics_path, *heavy_files],
        inputs={
            "model": spec.model_id,
            "revision": spec.revision,
            "sources": ident["turns_sha256"],
        },
    )
    logger.info("cell {} done ({} turns)", cfg.cell_id, len(table))


def check_p_index(
    table: TurnTable, index_rows: Sequence[Mapping[str, Any]]
) -> None:
    """Raise unless replay P positions equal the turn table's `p_index`.

    Raises:
        ConfigError: On any mismatch or a turn left unextracted.
    """
    want = dict(
        zip(table["generation_event_id"], table["p_index"], strict=True)
    )
    got = {r["generation_event_id"]: r["p_pos"] for r in index_rows}
    if set(got) != set(want):
        raise ConfigError("extracted turns differ from the turn table")
    bad = [g for g, p in got.items() if int(p) != int(want[g])]
    if bad:
        raise ConfigError(
            f"{len(bad)} turns: replay P != p_index, e.g. {bad[0]}"
        )


def _listed(path: Path, chunks: Mapping[str, Sequence[Mapping]]) -> bool:
    return any(
        path.parent.name == c["dir"] and path.parent.parent.name == g
        for g, cs in chunks.items()
        for c in cs
    )


def _index_rows(
    root: Path, group: str, chunks: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    out = []
    for c in chunks:
        idx = json.loads((root / c["dir"] / INDEX).read_text())
        for r in idx["rows"]:
            out.append(
                {
                    "group": group,
                    "chunk": c["dir"],
                    **{k: v for k, v in r.items() if k != "row"},
                }
            )
    return out


def _parity(
    p: Mapping[str, Any],
    table: TurnTable,
    model: torch.nn.Module,
    rule: SiteRule,
    plans: Mapping[str, ExtractionPlan],
    fetchers: Mapping[str, TokenFetcher],
    spec: ModelSpec,
    act_root: Path,
) -> dict[str, Any]:
    """Replay a seeded subset one sequence per forward vs the main pass."""
    cfg = p["parity"]
    rng = np.random.default_rng(int(cfg["seed"]))
    n = min(int(cfg["n_turns"]), len(table))
    rows = np.sort(rng.choice(len(table), size=n, replace=False))
    items = replay_items(table, rows, fetchers, spec.key)
    plan = parity_plan(p, plans["rest"].exclude_token_ids)
    header = index_header(model, spec, rule, plan)
    chunks, spent = extract_chunks(
        model, items, rule, plan, header, act_root / PARITY, 1
    )
    bs1 = parity_features(act_root / PARITY, chunks, verify=False)
    gids = [it.generation_event_id for it in items]
    main = _main_features(act_root, gids, list(bs1))
    report = {}
    for key, other in bs1.items():
        ref = main[key]
        ok = ~torch.isnan(ref).any(1) & ~torch.isnan(other).any(1)
        report[key] = asdict(feature_parity(ref[ok], other[ok]))
    return {
        "n_turns": n,
        "generation_event_ids": gids,
        "features": report,
        "chunks": chunks,
        "timing": {"n": n, "forward_s": spent},
    }


def parity_features(
    root: Path, chunks: Sequence[Mapping[str, Any]], *, verify: bool
) -> dict[str, torch.Tensor]:
    """Concatenated single-turn parity chunks (rows in chunk order)."""
    parts: dict[str, list[torch.Tensor]] = {}
    for c in chunks:
        _, t = read_chunk(root / c["dir"], None, verify=verify)
        for k, v in t.items():
            parts.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in parts.items()}


def _main_features(
    act_root: Path, gids: Sequence[str], keys: Sequence[str]
) -> dict[str, torch.Tensor]:
    """Features of `gids` from the main (dev/rest) chunks, NaN if absent."""
    pos = {g: i for i, g in enumerate(gids)}
    out: dict[str, torch.Tensor] = {}
    for group in GROUPS:
        for chunk in sorted((act_root / group).glob("c*")):
            if not (chunk / INDEX).is_file():
                continue
            idx = json.loads((chunk / INDEX).read_text())
            want = [
                (pos[r["generation_event_id"]], r["row"])
                for r in idx["rows"]
                if r["generation_event_id"] in pos
            ]
            have = [k for k in keys if k in idx["keys"]]
            if not want or not have:
                continue
            _, t = read_chunk(chunk, have, verify=False)
            for k in have:
                if k not in out:
                    out[k] = torch.full(
                        (len(gids), t[k].shape[1]), float("nan")
                    )
                for i, r in want:
                    out[k][i] = t[k][r].float()
    missing = [k for k in keys if k not in out]
    if missing:
        raise ConfigError(f"parity blocks {missing} not in the main plans")
    return out
