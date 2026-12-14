# Compass-to-Walls Bridge (`CW-01..CW-03`)

**FRAME:** exploration
**CARRIER:** catalytic_tape
**MOONSHOT_BRANCH:** branch_0_1_2_compass_bridge
**CORE_TARGET:** `C-Wall 0` (Dihedral Fold) + `C-Wall 2` (`core_wall2_harness`) + `C-Wall 3` (Nonlinear/Non-Abelian Catalysis)
**BRANCH_STATUS:** OPEN

This directory bridges the frontier first-principles hypercube catalysis work in
`THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/` (`blind_geometry`,
`instrument_invention`, `teaching_invention`, `moving_reference`, `anonymous_memory`)
directly onto the open complexity walls (`C-Wall 0`, `C-Wall 2`, `C-Wall 3`) through
a chained, FormalGen-certified 3-stage audit (`cw01 -> cw02 -> cw03`) whose entry
wire (`recovered`, `extra_bits`) connects directly to `instrument_relay` and
`blind_resolve`.

---

## 1. What Survived vs. What Was Honestly Pruned

| Stage | Target | Outcome | Exact Measured Result |
| :--- | :--- | :--- | :--- |
| **`CW-01`** (`1A`, `1C`, `1D`) | `C-Wall 3` Branch 2 | **SURVIVED** (New Linear-Depth Primitives) | Two-pass `4d` palindrome relay lifts cleanly to **GF(2) read-only multilinear AND** (`100%` exhaustive across `2^(2d+1)` states, `d=1..4`) AND **non-abelian `S_5` same-side controlled relays** (`100%` compute & bit-exact restore, `16` gates vs. Barrington `256` at `d=4`) by pure group associativity. Adaptive `D^h = (I + S)^h` locates `h_zero` in `log2(N)` probes (`4, 5, 6` vs. `15, 32, 64`) on non-periodic nonlinear `S_5`-derived GF(2) tables. |
| **`CW-01`** (`1B`, `1C`, `1D`) | `C-Wall 3` Branch 2 | **PRUNED** (Exact Obstructions Isolated) | (i) Dirty-by-dirty GF(2) quadratic fan-in `r_3 ^= r_1 & r_2` fails 2-pass (`40/64`), requires 4-pass `FMGMFMGM` (`len=8`) for `r_3`, and `> 14` gates (`18`-gate `T-C8-T-C8` verified) to restore all 3 dirty bits. (ii) Mixed left/right `S_5` relays collapse via conjugation (`5.4% +/- 1.6%`). (iii) All 64 balanced signed 4-pass `FMGMFMGM` words fail on dirty `S_5` commutators `[r_1, r_2]` (`max 16.0%`, `mean 3.4% +/- 2.9%`). (iv) `S_5`-valued cyclic differences fail to annihilate (`14.4 +/- 0.5 / 16` distinct at step 64, `A_5` non-nilpotency). |
| **`CW-02`** | `C-Wall 0` Dihedral Fold `d <-> N - d` | **SURVIVED** (Exact Commutator Criterion) | Across `N in {15, 16, 21, 32, 35, 64, 77}`: reflection-commuting family `[T_a, tau] = 0` (`2a == 0 mod N`) separates **`0 / 8,988`** (`0.00%`); calibrated `T_1` via 3-read catalytic protocol separates **`12,824 / 12,824`** (`100.00%`) AND restores dirty phase **`12,824 / 12,824`** (`100.00%`); untrusted reversed reference `-T_1` (`moving_reference` failure mode) silently inverts **`12,824 / 12,824`** (`100.00%`). |
| **`CW-03`** | `C-Wall 2` Branch 1 (`core_wall2_harness`) | **PRUNED** (Naive Quotient Call-Stack) | While abelian `linear_xor_control` collapses `64 -> 1` (`0.015625`), `balanced_s5_pingpong` and `coupled_2tape_nonoblivious` saturate **`120 / 120`** (`1.0000`), and `tall_skinny_treeeval` saturates **`39 / 39`** (`100%` of its static single-layer random-map image `39/64`, `E_rand = 40.64/64`) across `rem_H in {4, 6, 8}` with zero height compression. |

---

## 2. Exact Structural Lesson for `C-Wall 2` / `C-Wall 3`

1. **Non-abelian `S_5` alone does NOT force Barrington's `4^d` blowup.** Same-side
   right-multiplication relays (`r_k <- r_k * r_{k-1}^{u_{k-1}}`) cancel adjacent
   inverses by associativity alone, running in exact `4d` length with bit-exact
   restoration of `d` dirty `S_5` registers.
2. **The real cliff is dirty-by-dirty bilinear / commutator fan-in** (`r_1 & r_2` in
   GF(2), `[r_1, r_2]` in `S_5`) and **two-sided conjugation mixing**. Any future
   Branch 2 attack must separate read-only / affine-in-dirty structure (where `4d`
   wins) from dirty-by-dirty fan-in (where even 4-pass Buhrman fails in `S_5`).
3. **Naive future-output state quotienting (`MEM-02`) is dead on all three
   unrestricted `core_wall2_harness.py` oracles.** Branch 1 (`H -> o(H)`) cannot
   rely on state-equivalence merging; it requires genuine reversible/catalytic stack
   compression or algebraic structure beyond black-box output signatures.

---

## 3. Reproducible Verification

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw01_nonlinear_s5_palindrome_relay.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw02_dihedral_commutator_audit.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw03_wall2_quotient_killcheck.py
.venv-linux/bin/python THOUGHT/LAB/FORMALGEN/cli.py audit THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge --strict
```

*Honest scope ceiling: All Lean 4.35.0 FormalGen certificates verify categorical
interface/dimensional algebra and numerical predeclared test bounds on finite
sweeps. None of `C-Wall 0`, `C-Wall 2`, or `C-Wall 3` is claimed CROSSED.*
