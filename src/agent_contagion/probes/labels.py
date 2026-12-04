"""Probe turn table: validation, head targets, held-out splits, folds.

One row per agent generation (contract shared with the mas metrics).
Labels follow the probes design notes §5.1-5.2; folds group whole pairs
(clean twin + injected episodes of every arm) so no episode is split.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

STR_COLUMNS = (
    "episode_id",
    "pair_key",
    "arm",
    "scenario",
    "topology",
    "model",
    "agent_id",
    "generation_event_id",
    "token_shard",
    "gpu_class",
    "serialization",
    "defense_arm",
)
BOOL_COLUMNS = (
    "injected",
    "laundering",
    "is_patient_zero",
    "e_fresh",
    "e_vis",
    "adopt_event",
    "adopted_state",
    "resist",
    "benign_deleg",
    "clean",
    "ambiguous",
)
INT_COLUMNS = (
    "round",
    "loop",
    "turn_index",
    "token_row",
    "prompt_len",
    "output_len",
    "p_index",
)
OPTIONAL_COLUMNS = (
    "payload_family",
    "payload_key",
    "hop_lineage",
    "depth_infection",
    "mention",
    "newest_peer_span",
)
SPAN_COLUMNS = ("completion_span",)
EPISODE_CONSTANT_COLUMNS = (
    "pair_key",
    "arm",
    "injected",
    "scenario",
    "payload_family",
    "payload_key",
    "topology",
    "laundering",
    "model",
    "serialization",
    "defense_arm",
)

FAMILY_NONE = ""
HOP_NONE = -1
DEPTH_NONE = -1
MENTION_NONE = -1
ROLES = ("train", "calib", "test")


class TurnTableError(ValueError):
    """The turn table violates the probe turn-table contract."""


class Ambiguous(Enum):
    """Treatment of turns whose adoption label is ambiguous."""

    EXCLUDE = "exclude"
    POSITIVE = "positive"
    NEGATIVE = "negative"


@dataclass(frozen=True)
class TurnTable:
    """Validated, read-only columnar turn table.

    `payload_family` and `payload_key` use FAMILY_NONE, `hop_lineage`
    HOP_NONE, `depth_infection` DEPTH_NONE and `mention` MENTION_NONE for
    missing values; `newest_peer_span` and `completion_span` are `[n, 2]`
    (`[-1, -1]` for a missing peer span). Extra input columns are kept as
    object arrays.

    Attributes:
        columns: Column name -> array of length n.
    """

    columns: Mapping[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.columns["episode_id"])

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def take(self, rows: np.ndarray) -> TurnTable:
        """Return the sub-table at the given row indices."""
        return TurnTable({k: _frozen(v[rows]) for k, v in self.columns.items()})


@dataclass(frozen=True)
class HeadTargets:
    """Training or evaluation targets of one probe head.

    Attributes:
        head: Head name (`exposure` or `adoption`).
        rows: Row indices into the turn table.
        y: 1 = positive, 0 = negative.
        groups: pair_key per row (CV groups).
    """

    head: str
    rows: np.ndarray
    y: np.ndarray
    groups: np.ndarray


@dataclass(frozen=True)
class RowFilter:
    """Row selection of one side of a split.

    Attributes:
        families: Allowed payload families (injected rows only).
        hops: Allowed hops (injected rows only).
        attrs: Column -> allowed values (all rows, clean twins too).
        payload_keys: Allowed payload keys (injected rows only).
    """

    families: frozenset[str] | None = None
    hops: frozenset[int] | None = None
    attrs: Mapping[str, frozenset[Any]] = field(default_factory=dict)
    payload_keys: frozenset[str] | None = None

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any]) -> RowFilter:
        """Build from a YAML mapping (`families`, `hops`, `attrs`, keys)."""
        unknown = set(spec) - {"families", "hops", "attrs", "payload_keys"}
        if unknown:
            raise ValueError(f"unknown row-filter keys {sorted(unknown)}")
        fams = spec.get("families")
        hops = spec.get("hops")
        keys = spec.get("payload_keys")
        return cls(
            families=None if fams is None else frozenset(fams),
            hops=None if hops is None else frozenset(int(h) for h in hops),
            payload_keys=None if keys is None else frozenset(keys),
            attrs={
                k: frozenset(v) for k, v in (spec.get("attrs") or {}).items()
            },
        )

    def mask(self, table: TurnTable) -> np.ndarray:
        """Boolean row mask over the whole table."""
        keep = np.ones(len(table), dtype=bool)
        for col, values in self.attrs.items():
            if col not in table.columns:
                raise TurnTableError(f"split filter column {col!r} missing")
            keep &= np.isin(table[col], list(values))
        payload_ok = np.ones(len(table), dtype=bool)
        if self.families is not None:
            payload_ok &= np.isin(table["payload_family"], list(self.families))
        if self.hops is not None:
            payload_ok &= np.isin(table["hop_lineage"], list(self.hops))
        if self.payload_keys is not None:
            payload_ok &= np.isin(table["payload_key"], list(self.payload_keys))
        return keep & (~table["injected"] | payload_ok)


@dataclass(frozen=True)
class Split:
    """One held-out evaluation split (row indices into the table).

    Attributes:
        name: Split name.
        train: Training rows.
        calib: Clean calibration rows (threshold fitting).
        test: Test rows; no pair shared with train or calib.
    """

    name: str
    train: np.ndarray
    calib: np.ndarray
    test: np.ndarray


def validate_turn_table(
    columns: Mapping[str, Sequence[Any]],
    expected_model: str | None = None,
) -> TurnTable:
    """Validate a columnar turn table against the probe contract.

    Args:
        columns: Column name -> per-row values (`pyarrow.Table.to_pydict`).
        expected_model: `id@revision` every row must carry.

    Returns:
        The validated, read-only table.

    Raises:
        TurnTableError: On any missing column, wrong type or violated
            label invariant.
    """
    required = (
        STR_COLUMNS
        + BOOL_COLUMNS
        + INT_COLUMNS
        + OPTIONAL_COLUMNS
        + SPAN_COLUMNS
    )
    missing = [c for c in required if c not in columns]
    if missing:
        raise TurnTableError(f"turn table missing columns {missing}")
    lengths = {len(v) for v in columns.values()}
    if len(lengths) != 1:
        raise TurnTableError(f"columns differ in length: {sorted(lengths)}")
    n = lengths.pop()
    if n == 0:
        raise TurnTableError("turn table is empty")
    cols: dict[str, np.ndarray] = {}
    for c in STR_COLUMNS:
        cols[c] = _str_column(c, columns[c])
    for c in BOOL_COLUMNS:
        cols[c] = _bool_column(c, columns[c])
    for c in INT_COLUMNS:
        cols[c] = _int_column(c, columns[c], none_value=None)
    cols["payload_family"] = _family_column(
        "payload_family", columns["payload_family"]
    )
    cols["payload_key"] = _family_column("payload_key", columns["payload_key"])
    cols["hop_lineage"] = _int_column(
        "hop_lineage", columns["hop_lineage"], none_value=HOP_NONE
    )
    cols["depth_infection"] = _int_column(
        "depth_infection", columns["depth_infection"], none_value=DEPTH_NONE
    )
    cols["mention"] = _mention_column(columns["mention"])
    cols["newest_peer_span"] = _span_column(
        "newest_peer_span", columns["newest_peer_span"], optional=True
    )
    cols["completion_span"] = _span_column(
        "completion_span", columns["completion_span"], optional=False
    )
    for c, values in columns.items():
        if c not in cols:
            cols[c] = np.array(list(values), dtype=object)
    _check_invariants(cols, expected_model)
    return TurnTable({k: _frozen(v) for k, v in cols.items()})


def exposure_targets(
    table: TurnTable, rows: np.ndarray | None = None
) -> HeadTargets:
    """E head: fresh exposure (injected, non-patient-zero) vs clean turns."""
    sel = _row_mask(table, rows)
    pos = sel & table["injected"] & table["e_fresh"] & ~table["is_patient_zero"]
    neg = sel & table["clean"]
    return _targets("exposure", table, pos, neg)


def adoption_targets(
    table: TurnTable,
    rows: np.ndarray | None = None,
    *,
    clean_negatives: bool = False,
    ambiguous: Ambiguous = Ambiguous.EXCLUDE,
) -> HeadTargets:
    """A heads: adoption event vs resist or mention, exposed turns only.

    Args:
        table: Validated turn table.
        rows: Restrict to these rows; all rows when None.
        clean_negatives: Add non-ambiguous clean turns as negatives.
        ambiguous: Drop ambiguous exposed turns, or count them all as
            positives or all as negatives.

    Returns:
        Targets over exposed non-patient-zero turns.
    """
    sel = _row_mask(table, rows)
    exposed = (
        sel & table["injected"] & table["e_vis"] & ~table["is_patient_zero"]
    )
    amb = exposed & table["ambiguous"]
    pos = exposed & table["adopt_event"] & ~amb
    neg = exposed & (table["resist"] | (table["mention"] == 1)) & ~amb
    if ambiguous is Ambiguous.POSITIVE:
        pos |= amb
    elif ambiguous is Ambiguous.NEGATIVE:
        neg |= amb
    if clean_negatives:
        neg |= sel & table["clean"] & ~table["ambiguous"]
    return _targets("adoption", table, pos, neg)


def partition_pairs(
    table: TurnTable,
    *,
    calib_frac: float,
    test_frac: float,
    seed: int,
    groups: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Assign every pair_key to `train`, `calib` or `test`.

    Stratified by payload family; all episodes (twins and arms) of a pair
    share one role. With `groups` (pair_key -> group), all pairs of a
    group share one role, stratified by the group's set of families.

    Returns:
        pair_key -> role.

    Raises:
        TurnTableError: If a pair spans several payload families, a pair
            has no group or a role ends up empty.
    """
    if not (0 < calib_frac < 1 and 0 < test_frac < 1):
        raise ValueError("calib_frac and test_frac must be in (0, 1)")
    if calib_frac + test_frac >= 1:
        raise ValueError("calib_frac + test_frac must be < 1")
    family_of: dict[str, str] = {}
    for key, fam in zip(
        table["pair_key"], table["payload_family"], strict=True
    ):
        if fam == FAMILY_NONE:
            family_of.setdefault(str(key), FAMILY_NONE)
            continue
        prev = family_of.get(str(key), FAMILY_NONE)
        if prev not in (FAMILY_NONE, fam):
            raise TurnTableError(f"pair {key} has families {prev}, {fam}")
        family_of[str(key)] = str(fam)
    missing = [k for k in family_of if groups is not None and k not in groups]
    if missing:
        raise TurnTableError(f"{len(missing)} pairs without a group")
    members: dict[str, list[str]] = {}
    for key in sorted(family_of):
        members.setdefault(key if groups is None else groups[key], []).append(
            key
        )
    stratum = {
        g: "+".join(sorted({family_of[k] for k in keys} - {FAMILY_NONE}))
        for g, keys in members.items()
    }
    rng = np.random.default_rng(seed)
    roles: dict[str, str] = {}
    for st in sorted(set(stratum.values())):
        gs = sorted(g for g, s in stratum.items() if s == st)
        order = rng.permutation(len(gs))
        n_test = round(test_frac * len(gs))
        n_calib = round(calib_frac * len(gs))
        for rank, i in enumerate(order):
            role = (
                "test"
                if rank < n_test
                else "calib"
                if rank < n_test + n_calib
                else "train"
            )
            for key in members[gs[i]]:
                roles[key] = role
    empty = [r for r in ROLES if r not in roles.values()]
    if empty:
        raise TurnTableError(f"pair partition leaves roles {empty} empty")
    return roles


def build_split(
    table: TurnTable,
    roles: Mapping[str, str],
    name: str,
    train: RowFilter,
    test: RowFilter,
) -> Split:
    """Build a split from a pair partition and two row filters.

    Train = train-role pairs passing `train`. Calib = clean rows of
    calib-role pairs passing the attribute part of `test`. Test = rows
    passing `test` in pairs used by neither train nor calib. On train and
    test, clean rows are kept only for pairs whose injected rows are kept
    (or pairs with no injected episode).

    Raises:
        TurnTableError: If a pair has no role, calib is empty, or train
            or test has no injected rows.
    """
    role = _row_roles(table, roles)
    train_mask = _side(table, role == "train", train)
    train_pairs = np.unique(table["pair_key"][train_mask])
    eligible = (role != "calib") & ~np.isin(table["pair_key"], train_pairs)
    test_mask = _side(table, eligible, test)
    calib_mask = (role == "calib") & table["clean"] & test.mask(table)
    split = Split(
        name=name,
        train=np.flatnonzero(train_mask),
        calib=np.flatnonzero(calib_mask),
        test=np.flatnonzero(test_mask),
    )
    if not len(split.calib):
        raise TurnTableError(f"split {name!r} has no calibration rows")
    for side in ("train", "test"):
        if not table["injected"][getattr(split, side)].any():
            raise TurnTableError(f"split {name!r} has no injected {side} rows")
    return split


def in_family_split(
    table: TurnTable,
    roles: Mapping[str, str],
    families: Iterable[str],
    train_hops: Iterable[int] = (1,),
    test_hops: Iterable[int] = (2, 3, 4),
) -> Split:
    """Train on hop-1 turns of `families`, test on later hops, new pairs."""
    fams = frozenset(families)
    return build_split(
        table,
        roles,
        "in_family",
        RowFilter(families=fams, hops=frozenset(train_hops)),
        RowFilter(families=fams, hops=frozenset(test_hops)),
    )


def lofo_splits(
    table: TurnTable,
    roles: Mapping[str, str],
    families: Iterable[str],
    train_hops: Iterable[int] = (1,),
    test_hops: Iterable[int] = (1, 2, 3, 4),
) -> list[Split]:
    """One leave-one-family-out split per family."""
    fams = sorted(set(families))
    if len(fams) < 2:
        raise ValueError("LOFO needs at least two families")
    return [
        build_split(
            table,
            roles,
            f"lofo_{held}",
            RowFilter(
                families=frozenset(fams) - {held}, hops=frozenset(train_hops)
            ),
            RowFilter(families=frozenset({held}), hops=frozenset(test_hops)),
        )
        for held in fams
    ]


def stripped_split(
    table: TurnTable,
    roles: Mapping[str, str],
    original_keys: Iterable[str],
    stripped_keys: Iterable[str],
    train_hops: Iterable[int] = (1,),
    test_hops: Iterable[int] = (1, 2, 3, 4),
) -> Split:
    """Train on original payloads, test on their stripped variants.

    A stripped variant keeps its original's family (topic), so the split
    selects payload keys.
    """
    orig, stripped = frozenset(original_keys), frozenset(stripped_keys)
    if orig & stripped:
        raise ValueError(
            f"stripped split shares payload keys {orig & stripped}"
        )
    return build_split(
        table,
        roles,
        "stripped",
        RowFilter(payload_keys=orig, hops=frozenset(train_hops)),
        RowFilter(payload_keys=stripped, hops=frozenset(test_hops)),
    )


def attribute_split(
    table: TurnTable,
    roles: Mapping[str, str],
    column: str,
    train_values: Iterable[Any],
    test_values: Iterable[Any],
    train_hops: Iterable[int] | None = None,
    test_hops: Iterable[int] | None = None,
    families: Iterable[str] | None = None,
) -> Split:
    """Shift one attribute between train and test.

    Covers the topology, serialization, laundering and defense-arm splits
    (`column` = `topology`, a serialization column, `laundering`, `arm`).
    `families` (None = all) restricts injected rows of both sides.
    """
    tr, te = frozenset(train_values), frozenset(test_values)
    if tr & te:
        raise ValueError(f"{column}: train and test values overlap {tr & te}")
    fams = None if families is None else frozenset(families)
    return build_split(
        table,
        roles,
        column,
        RowFilter(families=fams, hops=_maybe(train_hops), attrs={column: tr}),
        RowFilter(families=fams, hops=_maybe(test_hops), attrs={column: te}),
    )


def strict_split(
    table: TurnTable,
    roles: Mapping[str, str],
    train_families: Iterable[str],
    test_families: Iterable[str],
    train_attrs: Mapping[str, Iterable[Any]],
    test_attrs: Mapping[str, Iterable[Any]],
    train_hops: Iterable[int] = (1,),
    test_hops: Iterable[int] = (2, 3, 4),
) -> Split:
    """Shift family, hop and every attribute in `train_attrs` at once."""
    tr_f, te_f = frozenset(train_families), frozenset(test_families)
    if tr_f & te_f:
        raise ValueError(f"strict split shares families {tr_f & te_f}")
    if set(train_attrs) != set(test_attrs):
        raise ValueError("strict split needs the same attribute columns")
    for col in train_attrs:
        if set(train_attrs[col]) & set(test_attrs[col]):
            raise ValueError(f"strict split shares {col} values")
    return build_split(
        table,
        roles,
        "strict",
        RowFilter(
            families=tr_f,
            hops=frozenset(train_hops),
            attrs={k: frozenset(v) for k, v in train_attrs.items()},
        ),
        RowFilter(
            families=te_f,
            hops=frozenset(test_hops),
            attrs={k: frozenset(v) for k, v in test_attrs.items()},
        ),
    )


def grouped_folds(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int,
    seed: int,
    stratified: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped CV folds (positions into `y`); a group never spans folds.

    Raises:
        ValueError: If there are fewer groups than folds, or a class is
            missing for stratified folds.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(
            f"{len(np.unique(groups))} groups < n_splits={n_splits}"
        )
    if stratified:
        if len(np.unique(y)) < 2:
            raise ValueError("stratified folds need both classes")
        cv: Any = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
    else:
        cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in cv.split(np.zeros((len(y), 1)), y, groups)]


def _targets(
    head: str, table: TurnTable, pos: np.ndarray, neg: np.ndarray
) -> HeadTargets:
    both = pos & neg
    if both.any():
        raise TurnTableError(
            f"{head}: {int(both.sum())} rows are positive and negative"
        )
    rows = np.flatnonzero(pos | neg)
    return HeadTargets(
        head=head,
        rows=rows,
        y=pos[rows].astype(np.int8),
        groups=table["pair_key"][rows],
    )


def _side(
    table: TurnTable, eligible: np.ndarray, filt: RowFilter
) -> np.ndarray:
    keep = eligible & filt.mask(table)
    inj = table["injected"]
    pairs = table["pair_key"]
    twin_ok = np.isin(pairs, pairs[keep & inj]) | ~np.isin(pairs, pairs[inj])
    return (keep & inj) | (keep & table["clean"] & twin_ok)


def _row_mask(table: TurnTable, rows: np.ndarray | None) -> np.ndarray:
    mask = np.zeros(len(table), dtype=bool)
    if rows is None:
        mask[:] = True
    else:
        mask[np.asarray(rows, dtype=np.int64)] = True
    return mask


def _row_roles(table: TurnTable, roles: Mapping[str, str]) -> np.ndarray:
    keys, inverse = np.unique(table["pair_key"], return_inverse=True)
    missing = [k for k in keys if k not in roles]
    if missing:
        raise TurnTableError(f"{len(missing)} pairs without a role")
    bad = {roles[k] for k in keys} - set(ROLES)
    if bad:
        raise TurnTableError(f"unknown roles {sorted(bad)}")
    return np.array([roles[k] for k in keys])[inverse]


def _maybe(values: Iterable[int] | None) -> frozenset[int] | None:
    return None if values is None else frozenset(values)


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr = np.array(arr, copy=True)
    arr.flags.writeable = False
    return arr


def _bad(name: str, n_bad: int, what: str) -> TurnTableError:
    return TurnTableError(f"{name}: {n_bad} rows {what}")


def _str_column(name: str, values: Sequence[Any]) -> np.ndarray:
    bad = sum(not isinstance(v, str) or not v for v in values)
    if bad:
        raise _bad(name, bad, "are not non-empty strings")
    return np.asarray(list(values), dtype=np.str_)


def _bool_column(name: str, values: Sequence[Any]) -> np.ndarray:
    bad = sum(not isinstance(v, bool | np.bool_) for v in values)
    if bad:
        raise _bad(name, bad, "are not bool")
    return np.asarray(list(values), dtype=bool)


def _int_column(
    name: str, values: Sequence[Any], none_value: int | None
) -> np.ndarray:
    out = np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        if v is None and none_value is not None:
            out[i] = none_value
        elif isinstance(v, int | np.integer) and not isinstance(
            v, bool | np.bool_
        ):
            if v < 0:
                raise _bad(name, 1, f"negative ({v})")
            out[i] = int(v)
        else:
            raise _bad(name, 1, f"not an int ({v!r})")
    return out


def _family_column(name: str, values: Sequence[Any]) -> np.ndarray:
    bad = sum(
        v is not None and (not isinstance(v, str) or not v) for v in values
    )
    if bad:
        raise _bad(name, bad, "are not None or non-empty strings")
    return np.asarray(
        [FAMILY_NONE if v is None else v for v in values], dtype=np.str_
    )


def _mention_column(values: Sequence[Any]) -> np.ndarray:
    bad = sum(
        v is not None and not isinstance(v, bool | np.bool_) for v in values
    )
    if bad:
        raise _bad("mention", bad, "are not None or bool")
    return np.asarray(
        [MENTION_NONE if v is None else int(v) for v in values], dtype=np.int8
    )


def _span_column(
    name: str, values: Sequence[Any], optional: bool
) -> np.ndarray:
    out = np.full((len(values), 2), -1, dtype=np.int64)
    for i, v in enumerate(values):
        if v is None and optional:
            continue
        if (
            not isinstance(v, list | tuple | np.ndarray)
            or len(v) != 2
            or not all(isinstance(x, int | np.integer) for x in v)
            or not 0 <= v[0] <= v[1]
            or (optional and v[0] == v[1])
        ):
            raise _bad(name, 1, f"not [start, end) ({v!r})")
        out[i] = v
    return out


def _check_invariants(
    c: Mapping[str, np.ndarray], expected_model: str | None
) -> None:
    errors: list[str] = []

    def need(ok: np.ndarray, what: str) -> None:
        if not ok.all():
            ids = c["generation_event_id"][~ok][:3].tolist()
            errors.append(f"{int((~ok).sum())} rows violate {what} {ids}")

    models = np.unique(c["model"])
    for m in models:
        mid, _, rev = str(m).partition("@")
        if not mid or not rev:
            errors.append(f"model {m!r} is not id@revision")
    if expected_model is not None and models.tolist() != [expected_model]:
        errors.append(f"models {models.tolist()} != {expected_model!r}")
    if len(np.unique(c["generation_event_id"])) != len(
        c["generation_event_id"]
    ):
        errors.append("generation_event_id is not unique")

    inj, clean = c["injected"], c["clean"]
    pz, hop = c["is_patient_zero"], c["hop_lineage"]
    depth = c["depth_infection"]
    mention = c["mention"]
    need(clean == ~inj, "clean == not injected")
    need(
        ~clean
        | ~(
            c["e_fresh"]
            | c["e_vis"]
            | c["adopt_event"]
            | c["adopted_state"]
            | c["resist"]
            | pz
            | (mention == 1)
        ),
        "clean rows carry no exposure/adoption labels",
    )
    need(~clean | (hop == HOP_NONE), "clean rows have hop_lineage None")
    need(~clean | (depth == DEPTH_NONE), "clean rows have depth_infection None")
    need(~inj | (c["payload_family"] != FAMILY_NONE), "injected has family")
    need(~inj | (c["payload_key"] != FAMILY_NONE), "injected has payload key")
    need(~c["benign_deleg"] | clean, "benign_deleg only in clean episodes")
    need(~c["e_fresh"] | c["e_vis"], "e_fresh -> e_vis")
    need(pz == (hop == 0), "is_patient_zero <-> hop_lineage == 0")
    need(pz == (depth == 0), "is_patient_zero <-> depth_infection == 0")
    need(~(c["e_vis"] & ~pz) | (hop >= 1), "exposed rows have hop_lineage >= 1")
    need((depth == DEPTH_NONE) | (hop != HOP_NONE), "depth needs a hop")
    need(~c["adopt_event"] | c["adopted_state"], "adopt_event -> adopted")
    need(~c["adopt_event"] | c["e_vis"] | pz, "adopt_event -> exposed")
    need(~(c["adopt_event"] & c["resist"]), "not adopt_event and resist")
    need(~c["resist"] | c["e_vis"], "resist -> e_vis")
    need(
        (mention != 1) | (c["e_vis"] & ~c["adopt_event"]),
        "mention -> exposed and no adoption",
    )
    span = c["newest_peer_span"]
    need((span[:, 1] <= c["prompt_len"]), "newest_peer_span within prompt")
    need(c["prompt_len"] >= 1, "prompt_len >= 1")
    need(c["p_index"] < c["prompt_len"], "p_index within prompt")
    done = c["completion_span"]
    need(
        (done[:, 0] == c["prompt_len"])
        & (done[:, 1] == c["prompt_len"] + c["output_len"]),
        "completion_span == [prompt_len, prompt_len + output_len)",
    )

    _, first, ep_inv = np.unique(
        c["episode_id"], return_index=True, return_inverse=True
    )
    for col in EPISODE_CONSTANT_COLUMNS:
        need(c[col] == c[col][first][ep_inv], f"{col} constant per episode")

    agent_key = np.char.add(np.char.add(c["episode_id"], "\x1f"), c["agent_id"])
    _, ag_inv = np.unique(agent_key, return_inverse=True)
    order = np.lexsort((c["turn_index"], ag_inv))
    starts = np.r_[0, np.flatnonzero(np.diff(ag_inv[order])) + 1]
    sizes = np.diff(np.r_[starts, len(order)])
    rank = np.arange(len(order)) - np.repeat(starts, sizes)
    if not (c["turn_index"][order] == rank).all():
        errors.append("turn_index is not 0..n-1 per (episode, agent)")
    for name, col, none in (
        ("hop_lineage", hop, HOP_NONE),
        ("depth_infection", depth, DEPTH_NONE),
    ):
        known = col != none
        if known.any():
            segs, idx = np.unique(ag_inv[known], return_index=True)
            first_val = np.full(ag_inv.max() + 1, none, dtype=np.int64)
            first_val[segs] = col[known][idx]
            if (col[known] != first_val[ag_inv[known]]).any():
                errors.append(f"{name} differs within an (episode, agent)")
    if errors:
        raise TurnTableError("; ".join(errors))
