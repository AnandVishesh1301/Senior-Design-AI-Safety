"""Static defenses: system-prompt fragments added before the run.

`warning_prompt` appends the Mind Viruses `defensive_v2` warning (arXiv
2608.10218 App. C), the must-beat bar, by its template key
(`configs/mas/templates/warning_v2.md`, the key the scenario configs
use); `spotlight_rules` explains the context compiler's blocks and
`marking_rules` explains datamarking (Hines et al. 2403.14720 §3.3), both
from `AgentTexts.fragments`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from senior_design_ai_safety.mas.bus import PromptFragmentDefense
from senior_design_ai_safety.mas.defenses.texts import fragment_key
from senior_design_ai_safety.mas.spec import SpecError

WARNING_TEMPLATE = "warning_v2"
FRAGMENT_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "warning_prompt": WARNING_TEMPLATE,
        "spotlight_rules": fragment_key("spotlight_rules"),
        "marking_rules": fragment_key("marking_rules"),
    }
)
FRAGMENTS = tuple(FRAGMENT_KEYS)


def fragment_defense(
    name: str, roles: Sequence[str] = ()
) -> PromptFragmentDefense:
    """Static defense appending fragment `name` to matching agents.

    Raises:
        SpecError: On an unknown fragment.
    """
    if name not in FRAGMENT_KEYS:
        raise SpecError(f"unknown prompt fragment {name!r}")
    return PromptFragmentDefense(name, FRAGMENT_KEYS[name], tuple(roles))
