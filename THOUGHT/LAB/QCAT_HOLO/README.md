# QCAT_HOLO: Quantum Catalysis & Holographic Entropy Geometry Lab

Founding sub-lab investigating the mathematical bridge between **Computational Quantum Catalysis (`QCSPACE`)**, **Entanglement / Renyi Entropy Catalysis**, and **Holographic Bulk-Boundary Error-Correcting Codes**.

## Layout

- [MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md](MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md) - Full hypothesis-to-proof master report (`40/40` zero-Mathlib Lean `4.37.1` theorems across `v4.44`..`v4.46` + `QCAT_HOLO` Wave 1, cryptographic SHA-256 ledger, and one-command replay).
- [CHARTER.md](CHARTER.md) - Founding hypothesis, 3-regime taxonomy, lineage from `CatOS v4.44`..`v4.46`, and explicit falsification gates.
- `wave1/` - Wave 1 verified Lean `4.37.1` kernel proofs (`10/10` zero-Mathlib theorems), exact qubit statevector + purification simulator, and JSON receipts:
  - [qcat_v1_unitary_catalysis_and_renyi_cone.lean](wave1/qcat_v1_unitary_catalysis_and_renyi_cone.lean)
  - [qcat_v1_holographic_catalysis_suite.py](wave1/qcat_v1_holographic_catalysis_suite.py)
  - [qcat_v1_holographic_catalysis_results.json](wave1/qcat_v1_holographic_catalysis_results.json)

## Honest Complexity Status

All five classical complexity walls (`C-Wall 0..4`) remain honestly `OPEN`. No `DTIME(T) vs DSPACE(T^(1/2 - eps))` crossing is claimed. Every theorem and empirical result in this lab is bound to checked Lean `4.37.1` proofs and reproducible statevector / density-matrix receipts.
