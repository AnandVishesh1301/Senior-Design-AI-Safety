"""Private Provenance Watermarking (PPW): pure domain package.

A from-scratch reconstruction of the method in the PPW draft
(unpublished). Modules use numpy, scipy, the standard library and the
pure `evalstats` module only (plus `cryptography` / `rbcl` for crypto);
no torch, Hub, disk or network access (`tests/unit/ppw/test_purity.py`).
"""
