# C-Wall 3 Zero-Mathlib Lean 4.35.0 Machine Proofs

MOONSHOT_BRANCH: branch_2_wall3_symmetric_telescoping
CORE_TARGET: C-Wall_3_lean4_35_kernel_and_leanchecker_proofs
BRANCH_STATUS: OPEN
LEAN_OVERRIDE: user_requested

## Modules (Zero Mathlib, Zero `sorry`, Zero `native_decide`, Pure Lean 4.35.0 `Init`)

1. `Theorem1_AffineLowerBound.lean`
   - `Wall3.Theorem1.theorem1_affine_lower_bound`: Universal proof for ALL `s, k, L : Nat` with `L < s` and `L + k <= s` (`t = L + 1 <= s` and `t <= (s - k) + 1`) that NO affine `AGL(s + k, F_2)` whole-block XOR catalytic program can compute `AND_s(x)` in `t = L + 1` calls (equivalently `t >= (s - k) + 2 = m + 2`).
   - `Wall3.Theorem1.theorem1_corollary_6_3_t4`: Specialization at `(s = 6, k = 3, t = 4)`.
   - `Wall3.Theorem1.theorem1_corollary_infinite_family`: Specialization across the entire Theorem 5 infinite family `m >= 3` (`s = m*(m-1), k = m*(m-2), t = m + 1`).

2. `Theorem2_5_NonlinearSeparations.lean`
   - `Wall3.NonlinearSeparations.Thm2B.theorem2B_gates_bijective`, `theorem2B_piecewise_affine`, `theorem2B_restores_and_delta_basis`, `theorem2B_universal`: Kernel-verified `16/16` per-gate bijectivity, coset-affine degree-2 structure, `64/64` exact restoration + `AND_3`, and full `256/256` universality of the `S_16` `t = 4` `(3d + 1c + 1o)` witness.
   - `Wall3.NonlinearSeparations.Thm5_M3.theorem5_m3_all_gates_bijective`, `theorem5_m3_restores_and_computes`, `theorem5_formal_separation_6_3_t4`: Parametric proof over ALL 256 predicates `g_hi: F_2^3 -> F_2` at `m = 3` (`6d + 3c + 1o, t = 4`), directly combined with `theorem1_corollary_6_3_t4` into a single formal separation theorem (`S_512` `t = 4` witness exists AND no `AGL(9, F_2)` `t = 4` program exists).
   - `Wall3.NonlinearSeparations.Thm5_AllM.block_shift_step`, `theorem5_all_m_gates_bijective`, `theorem5_all_m_merge_restores`: Parametric proof for EVERY integer `m >= 3` to infinity that all gates `U_0..U_{m+1}` are globally bijective with closed-form inverses and the `t = m + 1` merge restores `(r, 0)` bit-exact.

3. `Theorem3_AllM_Telescoping.lean`
   - `Wall3.Theorem3.theorem3_all_m_telescoping`: Universal proof for EVERY integer `m >= 3` (odd and even `m` to infinity) that `mon (targetMon (m - 1))` lies in the GF(2) span of the `(m + 1)` shift operators `{s_0, ..., s_{m-2}, s_zero, s_all}` under the exact Kummer/Lucas pairwise-disjoint bitmask rule (shattering `2^m + 1` down to `t = m + 2`).
   - `Wall3.Theorem3.M2_GL6.m2_gl6_gates_bijective`, `m2_gl6_gates_linear`, `m2_gl6_exhaustive_256`: Concrete `m = 2` `GL(6, F_2)` `t = 4` (`g_r = 0`) linear bijectivity + `256/256` exhaustive bit-exact restoration and `AND_4` proof.

4. `Theorem6_7_Universality_And_T3_LowerBound.lean`
   - `Wall3.Theorem6_7.Thm6_M3.theorem6_m3_full_universality`: Full arbitrary `2^{64}` Boolean universality at `m = 3` (`6d + 3c + 1o, t = 4 < 5`), machine-verifying Neon's Wave 10 Theorem 6 (`NEON-20261214084512`) over ALL `f : BitVec 3 -> BitVec 3 -> Bool` with globally bijective gates `U_0..U_4`, bit-exact restoration, and exact output `xor o_init (f x0 x1)`.
   - `Wall3.Theorem6_7.Thm6_AllM.p0StepMask_nonzero`, `p0ShiftMask_final_eq_last`, `theorem6_all_m_zero_gr_deg_m_minus_1`: Uniform `p = 0` single-block walk (no odd/even split) + zero-`g(r)` degree-`(m - 1)` spanning proof for EVERY `m >= 4` to infinity by lifting `Theorem3.theorem3_all_m_telescoping (m - 1)` into `B = m - 1` blocks.
   - `Wall3.Theorem6_7.Thm7_T3_LowerBound`: Unconditional ALL-`S_{2^{s+k}}` `t = 3` nonlinear catalytic lower bound for EVERY `s >= 3` to infinity (ZERO linearity or peeling assumptions):
     - `t3_no_parallel_edges` + `t3_four_cycle_valid4` (exact 4-cycle rigidity `Valid4`),
     - `valid4_k23_classify` + `valid4_k33_plane_lock` (exact 2-dim plane lock of every `K_{3,3}`),
     - `t3_no_k35` + `theorem7_t3_k35_lower_bound`: Kovari-Sos-Turan triple double-counting proves `2^m (2^m - 1)(2^m - 2) <= 4 (2^k - 1)(2^k - 2)` (`m = s - k`, i.e., `k >= (3/5) s - 2/5`, strictly beating `k >= s/2` for all `s >= 6`),
     - `bitvec2_k44_no_solution` + `t3_no_k44` + `theorem7_s_eq_2k_impossible`: Exact `K_{4,4}` impossibility unconditionally kills EVERY `s = 2k` (`k >= 2`),
     - Explicit closed corollaries: `theorem7_4d2c_t3_impossible` (all `64!` in `S_64`), `theorem7_6d3c_t3_impossible` (all `512!` in `S_512`, closing Neon's Wave 10 open `t = m = 3` barrier), `theorem7_8d4c_t3_impossible`, and `theorem7_11d6c_t3_impossible`.

5. `AxiomAudit.lean`
   - Imports all four modules and runs `#print axioms` on all 36 main theorems.

## Reproducible Verification Commands (builds `.olean` strictly in gitignored `_tmp`)

```bash
mkdir -p LAW/CONTRACTS/_runs/_tmp/lean_wall3
export PATH="/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/bin:$PATH"
export LEAN_PATH="LAW/CONTRACTS/_runs/_tmp/lean_wall3:/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/lib/lean"
DIR="THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/lean_proofs"

lean -o LAW/CONTRACTS/_runs/_tmp/lean_wall3/Theorem1_AffineLowerBound.olean "$DIR/Theorem1_AffineLowerBound.lean"
lean -o LAW/CONTRACTS/_runs/_tmp/lean_wall3/Theorem2_5_NonlinearSeparations.olean "$DIR/Theorem2_5_NonlinearSeparations.lean"
lean -o LAW/CONTRACTS/_runs/_tmp/lean_wall3/Theorem3_AllM_Telescoping.olean "$DIR/Theorem3_AllM_Telescoping.lean"
lean -o LAW/CONTRACTS/_runs/_tmp/lean_wall3/Theorem6_7_Universality_And_T3_LowerBound.olean "$DIR/Theorem6_7_Universality_And_T3_LowerBound.lean"
lean -o LAW/CONTRACTS/_runs/_tmp/lean_wall3/AxiomAudit.olean "$DIR/AxiomAudit.lean"

leanchecker Theorem1_AffineLowerBound
leanchecker Theorem2_5_NonlinearSeparations
leanchecker Theorem3_AllM_Telescoping
leanchecker Theorem6_7_Universality_And_T3_LowerBound
leanchecker AxiomAudit
leanchecker-paranoid AxiomAudit
```

## Honest Scope Limit

These Lean 4.35.0 proofs machine-verify Theorems 1, 2B, 3, 5, 6, and 7 for C-Wall 3 whole-block XOR catalytic circuits. They do NOT claim a C-Wall 2 (`S_cat * S_clean = T`, `o(H)`) crossing on `core_wall2_harness.py`.
