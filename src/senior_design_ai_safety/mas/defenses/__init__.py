"""MAS sandbox defenses: static prompts, bus middleware, compiler and gate.

Pure domain code. Entry point: `registry.build_defenses(spec, log, deps)`
turns an episode's `MiddlewareSpec`s into static prompt fragments, a bus
`Pipeline` and the optional taint gate. Verdicts, scores, labels and keys
stay in the event log; agents only see the designed treatments.
"""
