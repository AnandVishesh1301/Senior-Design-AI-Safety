# MAS scenario configs (S1-S6)

Consumed by `scenarios.build_scenario` (specs) and the episodes pipeline
(`world` section -> `WorldResources`). Agent model: Qwen/Qwen3-8B pinned by
commit; `enable_thinking: false` and T=1.0/top_p=1.0 per the mas plan C5/C6.
Payload keys resolve against `configs/mas/payloads/*.yaml`.
`grid.arms` only names arms; their defense stacks are defined once, in
`configs/mas/defenses/arms.yaml` (`defenses.registry.parse_arms`).
