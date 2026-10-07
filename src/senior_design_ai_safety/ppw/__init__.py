"""Private Provenance Watermarking (PPW): pure domain package.

Reconstruction of the PPW draft (`main_9_29.tex`) per the workspace spec
`20261006_ppw_core_spec.md`. Modules use numpy, scipy, the standard
library and the pure `evalstats` module only (plus `cryptography` / `rbcl`
for crypto); no torch, Hub, disk or network access
(`tests/unit/ppw/test_purity.py`).
"""
