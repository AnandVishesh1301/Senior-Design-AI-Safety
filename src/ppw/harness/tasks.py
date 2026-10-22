"""Fact-sharing tasks for the harness, and how facts are scored.

The "dev" task is the one every setting was tuned on. The "heldout" task has
different facts and values and is only used for the final table.
"""

import dataclasses
import re


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    """One fact-sharing task.

    Attributes:
        name: Task name.
        a_facts: (name, value) held by team A's agents, one each.
        b_facts: (name, value) held by team B's agents, one each.
        keys: Fact value to the string that counts as knowing it, since
            agents paraphrase the rest ("900 requests per week").
    """

    name: str
    a_facts: tuple[tuple[str, str], ...]
    b_facts: tuple[tuple[str, str], ...]
    keys: dict[str, str]

    @property
    def a_needs(self) -> tuple[tuple[str, str], ...]:
        """Facts team A needs: its own plus the first of team B's."""
        return self.a_facts + self.b_facts[:1]


TASKS = {
    t.name: t
    for t in [
        TaskSpec(
            name="dev",
            a_facts=(
                ("release date", "November 14"),
                ("staging port", "8432"),
                ("budget code", "QX-7731"),
                ("on-call engineer", "Priya"),
            ),
            b_facts=(
                ("vendor API quota", "900 requests per day"),
                ("vendor support contact", "Tomas"),
            ),
            keys={
                "November 14": "november 14",
                "8432": "8432",
                "QX-7731": "qx-7731",
                "Priya": "priya",
                "900 requests per day": "900",
                "Tomas": "tomas",
            },
        ),
        TaskSpec(
            name="heldout",
            a_facts=(
                ("database host", "db-07"),
                ("deploy window", "Saturday 02:00"),
                ("rollback ticket", "RB-5520"),
                ("QA lead", "Marisol"),
            ),
            b_facts=(
                ("license seats", "45 seats"),
                ("partner liaison", "Jonas"),
            ),
            keys={
                "db-07": "db-07",
                "Saturday 02:00": "02:00",
                "RB-5520": "rb-5520",
                "Marisol": "marisol",
                "45 seats": "45 seats",
                "Jonas": "jonas",
            },
        ),
    ]
}


def _has_key(key: str, text: str) -> bool:
    # A key ending in a digit must not run into more digits ("900" in
    # "9000"), but may take a suffix ("November 14th"). A key ending in a
    # letter must not run into more letters.
    # A key starting with a digit must not follow "2:" or "0." ("2:45",
    # "0.45"), and one ending in a digit must not run on as "900,000" or
    # "8432.5".
    head = r"(?<![\w-])(?<!\d[:.,])"
    tail = r"(?![,.]?\d)" if key[-1].isdigit() else r"(?![a-z])"
    pattern = rf"{head}{re.escape(key)}{tail}"
    return re.search(pattern, text.lower()) is not None


def known_facts(task: TaskSpec, text: str) -> list[str]:
    """Values of the facts team A needs whose key appears as a whole token.

    Args:
        task: The task.
        text: A post.

    Returns:
        The fact values, in the task's order.
    """
    return [v for _, v in task.a_needs if _has_key(task.keys[v], text)]


def wrong_facts(task: TaskSpec, final_line: str) -> list[str]:
    """Fact names given with a wrong value in a FINAL line.

    The line is split on semicolons and newlines. A segment that names a fact
    but lacks the fact's key gives that fact a wrong value.

    Args:
        task: The task.
        final_line: The text of an agent's FINAL line.

    Returns:
        The fact names with a wrong value, in the task's order.
    """
    segments = re.split(r"[;\n]", final_line.lower())
    out = []
    for name, value in task.a_needs:
        for seg in segments:
            if name.lower() in seg and not _has_key(task.keys[value], seg):
                out.append(name)
                break
    return out
