# Shared Zero-Mathlib Lean 4 Primitives (`CAT_CAS/_lib/lean/`, Pass `L1-02`)

Canonical shared templates extracted from the verified `n10`/`n11` baseline suites
(see `control/LEAN_COMMON_AUDIT.json`) so future post-crossing Lean proofs import
a single zero-Mathlib algebra & axiom-audit base instead of copy-pasting boilerplate.

The shared [Lean pin](lean-toolchain) and [FormalGen pin](../../../FORMALGEN/lean-toolchain)
must match. Build both targets here with `lake build CatCasLib LabGate`.
Run `python3 -B audit_generator.py --self-test` to check audit generation.
From the Lab root, `python3 -B _refactor/paired_replay.py --verify-current`
checks the pinned Compass proofs with the active compiler. Frozen evidence
retains the compiler version that produced it.

Reminder (`AGENTS.md` section 0.4, `moonshot_lint.py` M2): new `lean_proofs/`
directories under `active/c_wall_2_multitape/` remain blocked until `BRANCH_STATUS: CROSSED`.
