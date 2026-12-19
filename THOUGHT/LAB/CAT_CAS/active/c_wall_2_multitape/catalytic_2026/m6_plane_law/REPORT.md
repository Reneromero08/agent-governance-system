# General-m Chunk-Pencil Rank-Saturation Proof, m=5 (z>=2) & m=6 (s=34) Exact Census, and Unrestricted Boolean Lift

FRAME: theorem_and_exact_verification
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: general-m chunk-pencil rank-saturation proof, m=5 z>=2 and m=6 full-system (s=34) verification, and unrestricted Boolean dual-certificate lift
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite single-shot linear-shift model (t = m + 1); C-Wall 3 remains OPEN
Date: 2026-12-16

## 1. Exact replay

From the repository root:

```sh
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m6_plane_law/m5_z2_census_probe.py
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m6_plane_law/general_m_rank_saturation_verify.py
# Full m=6 s=34 exact census (~5 min, 2 workers):
python3 -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m6_plane_law/m6_strike_probe.py
```

`m6_d6_solver.c` compiles cleanly with `gcc -std=c99 -O3 -Wall -Wextra -Werror`. All artifacts are 7-bit ASCII, pure stdlib, with zero sibling-module imports.

## 2. Main theorems and verified results

1. **Unconditional General-m Proof (all m >= 2, all z >= 0):**
   - *Theorem 1 (Exterior-Algebra Duality):* `D_m(K)` is UNSAT iff there exists `alpha in cap_{i=0}^m (K_i ^ Lambda^{m-1}(U))` with `Lambda^m(pi)(alpha) != 0`, where `U = W oplus V ~= V^{m+1}/K`.
   - *Theorem 2 (Complete Rank-Saturation Law):* For every locally admissible 2D plane `K = span(u, v) subset E` and every `m >= 2`:
     `D_m(K) UNSAT <=> normal_rank_{F_2(s,t)}(sU + tV) = m - z <=> L_a(s,t)` has no left minimal indices (`eta = ()`).
   - *Sufficiency:* Constructed explicitly via `beta(s,t) = wedge_{i in I\{i_0}} (s*iota_i(u_i) + t*iota_i(v_i)) = sum_a s^a t^{r-a} beta_a` wedged with `z` complementary basis vectors on `Z`.
   - *Necessity:* Slot-compression decomposition `U = H_bar oplus oplus_i C_i` plus `S_{d_2 - 1}`-invariance proves `cap_{i in I} (H_i ^ Lambda^{r-1}(H_bar)) = span(beta_0, ..., beta_r)` (verified across all 38 canonical `d_2 >= 1` slot-type signatures for `r = 2..5`). Local admissibility is strictly required for the converse.

2. **Exact m=5 z>=2 and All-Branch Census (`m5_z2_census_probe.py`, `12.16s`):**
   - `z >= m - 2` is provably empty (0 admissible words in 1,023 3-slot words at m=5) and `(z = m - 3, nr = 3)` is provably empty.
   - Exhaustive `m=5, z=2` enumeration yields exactly 7 `GL(5,2) x S6` orbits (1 `nr=1`, 6 `nr=2`, 0 `nr=3`), all 7 exact-SAT.
   - Across 46 fresh orbits spanning all 10 admissible branches (`z=0, 1, 2`, including 12 fresh `z1_nr4` UNSAT): `TP=14, FN=0, FP=0, TN=32` (0 errors). All 14 dual proofs and 32 SAT witnesses independently verified; 5/5 mutated proofs and 4/4 mutated witnesses rejected.

3. **Exact m=6 Full-System (`s = 34`) Homogeneous-D6 Census (`m6_d6_solver.c`, `m6_strike_probe.py`, `305.18s`):**
   - Full unreduced `s = 34` linear system (`nvars = 8,069,424`, `rows = 2,493,476`).
   - Confirmed 7 distinct GF(256) evaluation points are required at `m = 6` (6-point check fails on companion pencil of `t^6 + t^5 + t^4 + t^3 + 1`).
   - All 16 admissible `(z, normal_rank)` branches tested across 25 distinct `GL(6,2) x S7` orbits: `z0_nr6` (3/3 UNSAT), `z1_nr5` (3/3 UNSAT), `z2_nr4` (2/2 UNSAT), and all 13 unsaturated branches (17/17 SAT) -> `TP=8, FN=0, FP=0, TN=17` (0 errors, 0 counterexamples). Every UNSAT proof (356..4,276 eqs) and 2,493,476-eq SAT witness independently verified; 5/5 mutated proofs and 3/3 mutated witnesses rejected.

4. **Wall-3 Upgrade -- Inhomogeneous Degree <= m and Unrestricted Boolean Lift (`general_m_rank_saturation_verify.py`, `1.45s`):**
   - By exact degree filtration over `F_2[r, x]/(r_b^2 - r_b, x_c^2 - x_c)`, `D_m(K)` UNSAT implies full inhomogeneous degree `<= m` gluing is UNSAT (verified on 84/84 `m=4` UNSAT reps; 363/363 `m=4` SAT reps lift to inhomogeneous degree `<= 4` SAT).
   - Exact even-fiber point-set dual certificates `T subset H_ext` prove **unconditional unrestricted Boolean impossibility** (arbitrary readout functions `f_0, ..., f_m : F_2^s -> F_2` of any degree `<= s`) on **55/55** verified `m=5` & `m=6` UNSAT planes (30 held-out + 3 validation + 14 fresh `m=5` census + 8 exact `m=6` UNSAT across `z=0,1,2`), with 55/55 closed-form exterior certificates verified and 55/55 mutated-point negative controls rejected (plus 84/84 verified at `m=4`).

## 3. Limits

C-Wall 3 remains `OPEN`. Turning this into an `s = omega(m)` lower bound for single-shot linear-shift circuits still requires (a) an all-`m` symbolic proof of the group-algebra lift `Lambda^m -> F_2[H_ext]` and (b) a subspace-extremal theorem on locally admissible subspaces `K subset E` avoiding rank-saturated 2D planes.
