"""Provenance Registry: one SQLite file of agent runs (D1 section 2 and 5).

Four tables: Harness, Session, AgentRun and CodewordChunk. Runs are found by
an unsigned 32-bit hidden run ID. The Registry stores the base codeword
chunks it is handed but never sees a key.
"""

import dataclasses
import enum
import os
import secrets
import sqlite3

import numpy as np

from ppw import prf

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS harness (
    harness_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session (
    session_id TEXT PRIMARY KEY,
    harness_id TEXT NOT NULL REFERENCES harness(harness_id)
);
CREATE TABLE IF NOT EXISTS agent_run (
    hidden_run_id INTEGER PRIMARY KEY
        CHECK (hidden_run_id >= 0 AND hidden_run_id < 4294967296),
    session_id TEXT NOT NULL REFERENCES session(session_id),
    agent_id TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS codeword_chunk (
    hidden_run_id INTEGER NOT NULL REFERENCES agent_run(hidden_run_id),
    chunk_pos INTEGER NOT NULL CHECK (chunk_pos BETWEEN 0 AND 2),
    chunk_value INTEGER NOT NULL CHECK (chunk_value BETWEEN 0 AND 65535),
    PRIMARY KEY (hidden_run_id, chunk_pos)
);
CREATE INDEX IF NOT EXISTS ix_chunk ON codeword_chunk(chunk_pos, chunk_value);
"""


class ErrorCode(enum.Enum):
    """Error codes from D1's API contract."""

    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    NOT_FOUND = "NOT_FOUND"
    REGISTRY_UNAVAILABLE = "REGISTRY_UNAVAILABLE"


class RegistryError(Exception):
    """A failed Registry call.

    Attributes:
        code: Which D1 error this is.
    """

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code


@dataclasses.dataclass(frozen=True)
class RunRecord:
    """What lookup returns for one run (D1 I8)."""

    agent_id: str
    project_id: str
    harness_id: str
    session_id: str
    revoked: bool


def _require_str(**fields: str) -> None:
    for name, value in fields.items():
        if not isinstance(value, str) or not value:
            raise RegistryError(
                ErrorCode.INVALID_ARGUMENT, f"{name} must be a non-empty string"
            )


def _require_run_id(hidden_run_id: int) -> None:
    if (
        not isinstance(hidden_run_id, int)
        or isinstance(hidden_run_id, bool)
        or not 0 <= hidden_run_id < 2**32
    ):
        raise RegistryError(
            ErrorCode.INVALID_ARGUMENT,
            "hidden_run_id must be an unsigned 32-bit integer",
        )


class Registry:
    """The owner's local record of agent runs.

    Args:
        path: SQLite file path, or ":memory:".
    """

    def __init__(self, path: str | os.PathLike[str] = ":memory:") -> None:
        try:
            self._conn = sqlite3.connect(path)
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self._conn.commit()
        except sqlite3.Error as e:
            raise RegistryError(ErrorCode.REGISTRY_UNAVAILABLE, str(e)) from e
        self._cache: tuple[np.ndarray, np.ndarray] | None = None

    def __enter__(self) -> "Registry":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Closes the database."""
        self._conn.close()

    def register_run(
        self,
        agent_id: str,
        project_id: str,
        harness_id: str,
        session_id: str,
        base_chunks: tuple[int, ...] | None = None,
        hidden_run_id: int | None = None,
    ) -> int:
        """Records a new run and returns its hidden run ID (I3).

        Args:
            agent_id: The agent that is running.
            project_id: The project the harness belongs to.
            harness_id: The harness running the agent.
            session_id: The session inside the harness.
            base_chunks: The run's base codeword chunks, from the Key Manager.
                Required unless hidden_run_id is given and chunks are stored
                later by add_chunks.
            hidden_run_id: Use this ID instead of a random one.

        Returns:
            The hidden run ID.

        Raises:
            RegistryError: INVALID_ARGUMENT or REGISTRY_UNAVAILABLE.
        """
        _require_str(
            agent_id=agent_id,
            project_id=project_id,
            harness_id=harness_id,
            session_id=session_id,
        )
        if hidden_run_id is not None:
            _require_run_id(hidden_run_id)
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT OR IGNORE INTO harness VALUES (?, ?)",
                    (harness_id, project_id),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO session VALUES (?, ?)",
                    (session_id, harness_id),
                )
                run_id = hidden_run_id
                while run_id is None:
                    candidate = secrets.randbits(32)
                    exists = self._conn.execute(
                        "SELECT 1 FROM agent_run WHERE hidden_run_id = ?",
                        (candidate,),
                    ).fetchone()
                    if not exists:
                        run_id = candidate
                self._conn.execute(
                    "INSERT INTO agent_run (hidden_run_id, session_id,"
                    " agent_id) VALUES (?, ?, ?)",
                    (run_id, session_id, agent_id),
                )
                if base_chunks is not None:
                    self._insert_chunks(run_id, base_chunks)
        except sqlite3.IntegrityError as e:
            raise RegistryError(ErrorCode.INVALID_ARGUMENT, str(e)) from e
        except sqlite3.Error as e:
            raise RegistryError(ErrorCode.REGISTRY_UNAVAILABLE, str(e)) from e
        self._cache = None
        return run_id

    def add_chunks(self, hidden_run_id: int, base_chunks: tuple[int, ...]) -> None:
        """Stores base chunks for a run registered without them."""
        _require_run_id(hidden_run_id)
        with self._conn:
            self._insert_chunks(hidden_run_id, base_chunks)
        self._cache = None

    def _insert_chunks(self, run_id: int, chunks: tuple[int, ...]) -> None:
        if len(chunks) != prf.NUM_CHUNKS:
            raise RegistryError(
                ErrorCode.INVALID_ARGUMENT,
                f"expected {prf.NUM_CHUNKS} chunks",
            )
        self._conn.executemany(
            "INSERT INTO codeword_chunk VALUES (?, ?, ?)",
            [(run_id, pos, int(v)) for pos, v in enumerate(chunks)],
        )

    def lookup(self, hidden_run_id: int) -> RunRecord:
        """Returns the record for a hidden run ID (I8).

        Raises:
            RegistryError: INVALID_ARGUMENT, NOT_FOUND or REGISTRY_UNAVAILABLE.
        """
        _require_run_id(hidden_run_id)
        try:
            row = self._conn.execute(
                "SELECT r.agent_id, h.project_id, h.harness_id, r.session_id,"
                " r.revoked FROM agent_run r"
                " JOIN session s ON r.session_id = s.session_id"
                " JOIN harness h ON s.harness_id = h.harness_id"
                " WHERE r.hidden_run_id = ?",
                (hidden_run_id,),
            ).fetchone()
        except sqlite3.Error as e:
            raise RegistryError(ErrorCode.REGISTRY_UNAVAILABLE, str(e)) from e
        if row is None:
            raise RegistryError(ErrorCode.NOT_FOUND, str(hidden_run_id))
        return RunRecord(
            agent_id=row[0],
            project_id=row[1],
            harness_id=row[2],
            session_id=row[3],
            revoked=bool(row[4]),
        )

    def revoke(self, hidden_run_id: int) -> bool:
        """Revokes a run (I12). Revoking twice is safe.

        Returns:
            True, the run's revoked flag after the call.

        Raises:
            RegistryError: INVALID_ARGUMENT, NOT_FOUND or REGISTRY_UNAVAILABLE.
        """
        _require_run_id(hidden_run_id)
        try:
            with self._conn:
                cursor = self._conn.execute(
                    "UPDATE agent_run SET revoked = 1 WHERE hidden_run_id = ?",
                    (hidden_run_id,),
                )
        except sqlite3.Error as e:
            raise RegistryError(ErrorCode.REGISTRY_UNAVAILABLE, str(e)) from e
        if cursor.rowcount == 0:
            raise RegistryError(ErrorCode.NOT_FOUND, str(hidden_run_id))
        return True

    def chunk_table(self) -> tuple[np.ndarray, np.ndarray]:
        """All runs with stored chunks, for the Verifier's search.

        Returns:
            (run_ids, chunks): uint32 array of shape (N,) and uint16 array of
            shape (N, NUM_CHUNKS).
        """
        if self._cache is None:
            rows = self._conn.execute(
                "SELECT hidden_run_id, chunk_pos, chunk_value"
                " FROM codeword_chunk ORDER BY hidden_run_id, chunk_pos"
            ).fetchall()
            arr = np.array(rows, dtype=np.int64).reshape(-1, 3)
            complete = arr.shape[0] // prf.NUM_CHUNKS
            arr = arr[: complete * prf.NUM_CHUNKS]
            run_ids = arr[:: prf.NUM_CHUNKS, 0].astype(np.uint32)
            chunks = arr[:, 2].reshape(-1, prf.NUM_CHUNKS).astype(np.uint16)
            self._cache = (run_ids, chunks)
        return self._cache
