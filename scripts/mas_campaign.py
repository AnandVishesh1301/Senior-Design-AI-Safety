"""CLI: expand a MAS campaign into its labkit run-set spec (or check it).

python -m scripts.mas_campaign --campaign configs/mas/campaigns/defense.yaml
writes configs/runsets/<run_set_id>.yaml; `--check` exits 1 if that file
differs from the expansion.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from senior_design_ai_safety.mas.campaign_io import campaign_spec

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Write or check the run-set spec of one campaign."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    spec, text = campaign_spec(args.campaign, ROOT)
    out = ROOT / "configs" / "runsets" / f"{spec['run_set_id']}.yaml"
    if args.check:
        same = out.is_file() and out.read_text() == text
        print(f"{out}: {'up to date' if same else 'STALE'}")
        return 0 if same else 1
    out.write_text(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
