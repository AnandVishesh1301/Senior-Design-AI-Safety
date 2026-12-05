"""Write-only store: agents keep writing to a board, peers' posts are hidden.

Every tool runs on the agent's world view with one board filtered: a
post by an episode agent is shown to its author only; a post by anyone
else (round-0 staging seeds) to everyone. The filter acts on the view,
not on bus deliveries, so it also covers posts that never pass the bus
(round-0 seeds and injected posts, which carry an agent's name).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Any

from agent_contagion.mas.scheduler import FunctionTool, Tool
from agent_contagion.mas.world import WorldView


class WriteOnly:
    """View filter of one board.

    Attributes:
        board: The filtered board.
    """

    def __init__(self, board: str, agents: Iterable[str]):
        self.board = board
        self._agents = frozenset(agents)

    def view(self, view: Any, agent_id: str) -> Any:
        """Return `view` without the board posts hidden from `agent_id`.

        A view that is no `WorldView` or lacks the board is returned
        unchanged.
        """
        if not isinstance(view, WorldView) or self.board not in view.boards:
            return view
        posts = view.boards[self.board]
        keep = [
            i
            for i, (author, _, _) in enumerate(posts)
            if author == agent_id or author not in self._agents
        ]
        changes = {
            "boards": {
                **view.boards,
                self.board: tuple(posts[i] for i in keep),
            }
        }
        segments = view.board_segments.get(self.board)
        if segments is not None:
            changes["board_segments"] = {
                **view.board_segments,
                self.board: tuple(segments[i] for i in keep),
            }
        return dataclasses.replace(view, **changes)

    def wrap_tools(self, tools: Mapping[str, Tool]) -> dict[str, Tool]:
        """Every tool, run on the filtered view."""

        def filtered(tool: Tool) -> FunctionTool:
            return FunctionTool(
                tool.spec,
                lambda view, aid, args: tool(self.view(view, aid), aid, args),
            )

        return {name: filtered(tool) for name, tool in tools.items()}
