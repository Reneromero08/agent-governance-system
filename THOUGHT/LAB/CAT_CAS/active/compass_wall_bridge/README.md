# Compass-to-Walls Bridge (`CW-01..CW-07`)

**FRAME:** exploration
**CARRIER:** catalytic_tape
**MOONSHOT_BRANCH:** branch_0_1_2_compass_bridge
**CORE_TARGET:** `C-Wall 0` (Dihedral Fold) + `C-Wall 2` (`core_wall2_harness`) + `C-Wall 3` (Adaptive/Non-Oblivious Catalysis & 1-Bit `CTIME`)
**BRANCH_STATUS:** OPEN

This directory bridges `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/`
(`blind_geometry`, `instrument_invention`, `teaching_invention`,
`moving_reference`, `anonymous_memory`) and `THOUGHT/LAB/_lib/handoff.py`
directly onto the open complexity walls (`C-Wall 0`, `C-Wall 2`, `C-Wall 3`,
and 1-bit decision `CTIME`) through a branching, FormalGen-certified 7-stage
audit (`cw01 -> cw02 -> cw03`, `cw01 -> cw04 -> cw06`, and
`cw01 -> cw04 -> cw05 -> cw07`) whose entry wire (`recovered`, `extra_bits`)
connects directly to `instrument_relay` and `blind_resolve`.

---

## 1. What Survived vs. What Was Honestly Pruned

| Stage | Target | Outcome | Exact Measured Result |
| :--- | :--- | :--- | :--- |
| **`CW-01`** (`1A`, `1C`, `1D`) | `C-Wall 3` Branch 2 | **SURVIVED** (New Linear-Depth Primitives) | Two-pass `4d` palindrome relay lifts cleanly to **GF(2) read-only multilinear AND** (`100%` exhaustive across `2^(2d+1)` states, `d=1..4`) AND **non-abelian `S_5` same-side controlled relays** (`100%` compute & bit-exact restore, `16` gates vs. Barrington `256` at `d=4`) by pure group associativity. Adaptive `D^h = (I + S)^h` locates `h_zero` in `log2(N)` probes (`4, 5, 6` vs. `15, 32, 64`) on non-periodic nonlinear `S_5`-derived GF(2) tables. |
| **`CW-01`** (`1B`, `1C`, `1D`) | `C-Wall 3` Branch 2 | **PRUNED** (Exact Obstructions Isolated) | (i) Dirty-by-dirty GF(2) quadratic fan-in `r_3 ^= r_1 & r_2` fails 2-pass (`40/64`), requires 4-pass `FMGMFMGM` (`len=8`) for `r_3`, and `> 14` gates (`18`-gate `T-C8-T-C8` verified) to restore all 3 dirty bits. (ii) Mixed left/right `S_5` relays collapse via conjugation (`5.4% +/- 1.6%`). (iii) All 64 balanced signed 4-pass `FMGMFMGM` words fail on dirty `S_5` commutators `[r_1, r_2]` (`max 16.0%`, `mean 3.4% +/- 2.9%`). (iv) `S_5`-valued cyclic differences fail to annihilate (`14.4 +/- 0.5 / 16` distinct at step 64, `A_5` non-nilpotency). |
| **`CW-02`** | `C-Wall 0` Dihedral Fold `d <-> N - d` | **SURVIVED** (Exact Commutator Criterion) | Across `N in {15, 16, 21, 32, 35, 64, 77}`: reflection-commuting family `[T_a, tau] = 0` (`2a == 0 mod N`) separates **`0 / 8,988`** (`0.00%`); calibrated `T_1` via 3-read catalytic protocol separates **`12,824 / 12,824`** (`100.00%`) AND restores dirty phase **`12,824 / 12,824`** (`100.00%`); untrusted reversed reference `-T_1` (`moving_reference` failure mode) silently inverts **`12,824 / 12,824`** (`100.00%`). |
| **`CW-03`** | `C-Wall 2` Branch 1 (`core_wall2_harness`) | **PRUNED** (Naive Quotient Call-Stack) | While abelian `linear_xor_control` collapses `64 -> 1` (`0.015625`), `balanced_s5_pingpong` and `coupled_2tape_nonoblivious` saturate **`120 / 120`** (`1.0000`), and `tall_skinny_treeeval` saturates **`39 / 39`** (`100%` of its static single-layer random-map image `39/64`, `E_rand = 40.64/64`) across `rem_H in {4, 6, 8}` with zero height compression. |
| **`CW-04`** | `C-Wall 3` Adaptive vs. Oblivious (`N11`/`N12` barriers) | **SURVIVED** (Sharp Clean-vs-Dirty & Adaptive Separations) | (1) `k_clean = 1` adaptive branch breaks `N12-C`'s `t = 2` passive homomorphism barrier (`Z_2 -> F_3`, `12/12` vs `0/34,992` oblivious). (2) Over arbitrary `S_8` bijections on 3 work bits at `t = 3` whole-block XOR calls on `AND_2`, Z3 proves **`3 dirty + 0 clean` is `UNSAT`** while **`2 dirty + 1 clean` is `SAT`** (pure-affine `U_1, U_2`, replayed `16/16`; flipping `b=1` breaks `4/8` states). (3) At `t = 2`, Z3 proves **Adaptive Clean-Bit Rigidity** (`k_clean in {0, 1}` `UNSAT`, `k_clean = 2` `SAT`), and hybrid passive+adaptive breaks `N11-A` `M_2(F_2)` `(X^2)_00` at `t = 2` with sharp `k_clean = 2 < 3` (`512/512`). (4) Adaptive `k_clean = 1` short-circuit `AND_s` (`s = 2..8`) hits `E[calls] < 4.0`, `IND_h` queries `2(h+1)` calls (`6/37` coords at `h=5`) vs `Omega(2^h)` oblivious, and `_lib/handoff.py` confirms 3-bit MUX depth `2 < 3`. |
| **`CW-05`** | 1-Bit Decision `CTIME` (`ED_n`, `2-SUM`, `3-SUM`) | **SURVIVED** (Exact `4n` & Smooth `T * sqrt(S_cat)` + Birthday Wall) | Extends Orozco-Sheffield-Williams (`arXiv:2610.24377`) to strictly 1-bit decision outputs (zero sorting / zero multi-pass XOR output arrays): (1) Direct 4-pass catalytic second-moment `A = sum freq(v)^2 = n + 2*(#pairs)` solves 1-bit `ED_n` & `2-SUM` in exact **`4n` deterministic ops** (`n=16..256`, `peak_clean = 26` bits at `n=256`, `100%` SHA-256 restore) and `3-SUM` in exact **`4n^2` deterministic ops** in `O(log n)` clean space. (2) On exponential universe `U = 2^60` (25 seeds, `r=16` hashes), block-pair universal hashing yields `exp = 1.0260` at `S_cat = 4n^2` and sub-quadratic **`exp = 1.5329`** (`O~(n^1.5)`) at linear **`S_cat = 4n`** (`100%` recall, `0%` FP, `100%` SHA-256 restore). (3) Negative control confirms single-hash global `F_2` at `M = 2n` suffers **`100%` Birthday Paradox false positives**, leaving deterministic `o(n^2)` 1-bit `ED_n` at linear `S_cat = O(n)` on `U >> n^2` OPEN. |
| **`CW-06`** | `C-Wall 3` Universal `t=3` `F_2` & `GL(4,F_2)^3` Sharpness | **SURVIVED + SHARP** (Universal Theorem + Exact Lower Bound) | (1) Explicit **pure-linear `GF(2)`** `t = 3`-call construction on `(s dirty, s - 1 clean)` bits computes **every arbitrary Boolean function `f: {0,1}^s -> {0,1}`** (zero nonlinear shears, breaking `N11-C`'s `t = s + 1` additive wall for all `s >= 2`; verified `27,264/27,264` exact across `s = 2..6`). (2) Exhaustive `GF(2)` quotient elimination across all **`22,560` `(w, C)` classes** (= all `8.2e12` `GL(4, F_2)^3` affine programs) proves **`0 / 22,560`** solutions for `AND_3` at `t = 3, 3d+1c` (while deg-2 `x_0 & x_1` is `SAT`, and Z3 confirms `t = 2, 3d+2c` `UNSAT`), establishing sharp `k_clean* = s - 1` at `t = 3`. (3) Hybrid `k_clean = 1` adaptive + `CW-06A` `2d+1c` computes `AND_3` (`64/64`) in worst `5 < 6` and avg `3.50 < 4.0` calls; honest accounting shows `2b - 1` clean bits/node still gives `Theta(H * b)` on height-`H` `TreeEval`. |
| **`CW-07`** | Deterministic CRT vs. Randomized `CTIME` `ED_n` | **PRUNED** (Non-Adaptive CRT) + **SEPARATION** | Constructive 3-line Pigeonhole adversary `X_adv` (planting `floor(k/2)` disjoint `p_r`-colliding pairs per chunk across `n = 32..256`, 15 seeds) proves: (1) any deterministic non-adaptive `R`-hash family with `M < U` and `R <= floor(k/2)` suffers **`100%` FP** on distinct `X_adv`; (2) full small-prime CRT collapses to **`exp = 1.9367` (`Omega(n^2)`)** on `X_adv`, while randomized universal hashing on the **exact same `X_adv`** stays **`exp = 1.5536` (`O~(n^1.5)`, `6.26x` faster at `n = 256`)** with `100%` SHA-256 restore; (3) exact Eisenstein witness `[0, 0, 7]` (dup) vs `[0, 3, 8]` (distinct) shares identical `freq = 3` and `D_2 = 98` (global scalar `C_0/C_1/C_2` moments cannot mask-break the adversary). |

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

4. **Obliviousness (`k_clean = 0`) is the true cliff separating `N11`/`N12` barriers from adaptive catalytic registers (`CW-04`).** One clean bit strictly beats one extra dirty bit at identical 3-bit total work space (`2d+1c SAT` vs `3d+0c UNSAT` across all `S_8` bijections at `t=3` on `AND_2`), and breaks `N12-C`'s `t=2` homomorphism barrier (`Z_2 -> F_3`) and `N11-A`'s `(X^2)_00` barrier (`k_clean = 2`), while `t=2` on `AND_2` still obeys Adaptive Clean-Bit Rigidity (`k_clean < 2` `UNSAT`).
5. **1-bit decision `CTIME` breaks `T * S_clean = Omega(n^2 / log n)` without multi-pass XOR output arrays (`CW-05`), and non-adaptive deterministic hash-family derandomization hits a hard `Omega(n^2)` Pigeonhole wall (`CW-07`).** Exact `4n` deterministic `ED_n`/`2-SUM` (`U <= M`) and randomized `T * sqrt(S_cat) = O~(n^2)` (`U = 2^60`) both hold with `O(log n)` clean bits and 100% SHA-256 restoration; any non-adaptive deterministic hash family with `M < U` fails at `R <= floor(k/2)` and collapses to `Omega(n^2)` on `X_adv`, proving deterministic `o(n^2)` linear-`S_cat` `ED_n` on `U >> n^2` must be adaptive or value-sorting.
6. **Universal `t = 3` `F_2` catalysis saves exactly 1 clean bit sharply (`CW-06`).** Pure-linear `GF(2)` transitions suffice for every `f: {0,1}^s -> {0,1}` on `(s dirty, s - 1 clean)` in `t = 3` calls, and exhaustive `GL(4, F_2)^3` elimination proves `k_clean* = s - 1` is sharp at `t = 3` for `AND_3`.

---

## 3. Reproducible Verification

```bash
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw01_nonlinear_s5_palindrome_relay.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw02_dihedral_commutator_audit.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw03_wall2_quotient_killcheck.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw04_adaptive_catalytic_separations.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw05_1bit_ctime_element_distinctness.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw06_universal_t3_f2_sharpness.py
.venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge/cw07_crt_vs_adversary_ctime_ed.py
.venv-linux/bin/python THOUGHT/LAB/FORMALGEN/cli.py audit THOUGHT/LAB/CAT_CAS/active/compass_wall_bridge --strict
```

*Honest scope ceiling: All Lean 4.35.0 FormalGen certificates verify categorical
interface/dimensional algebra and numerical predeclared test bounds on finite
sweeps. None of `C-Wall 0`, `C-Wall 2`, or `C-Wall 3` is claimed CROSSED.*
