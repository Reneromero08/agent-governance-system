-- SPDX-License-Identifier: Apache-2.0
import CatalyticPower

/-!
# Formal Axiom Audit (`AxiomAudit.lean`)

Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem
in `CatalyticPower`. Every audited theorem MUST depend ONLY on subsets of
`{propext, Classical.choice, Quot.sound}` (ZERO `sorryAx`, ZERO `Lean.ofReduceBool`,
ZERO custom axioms).

100% pure 7-bit ASCII. ZERO Mathlib.
-/

-- Foundation non-commutativity witness
#print axioms CatalyticPower.Mat.elemUnit_anticomm_nonzero

-- Theorem 1: Non-commutative r-ary FiniteDiff identity & 1-level catalytic machine
#print axioms CatalyticPower.FiniteDiff.fwdDiff_pow_le
#print axioms CatalyticPower.FiniteDiff.nc_binomial_expand
#print axioms CatalyticPower.FiniteDiff.nc_finitediff_identity
#print axioms CatalyticPower.FiniteDiff.fd1_unnormalized_correct
#print axioms CatalyticPower.FiniteDiff.fd1_catalytic_correct

-- Theorem 2: Multi-level recursive catalytic matrix powering A^{r^h} + concrete M_2/M_3 instances
#print axioms CatalyticPower.RecursivePower.recPower_correct
#print axioms CatalyticPower.RecursivePower.recPower_mat2_mod7_r2_h2
#print axioms CatalyticPower.RecursivePower.recPower_mat2_mod7_r3_h2
#print axioms CatalyticPower.RecursivePower.recPower_mat3_mod7_r2_h2
#print axioms CatalyticPower.RecursivePower.recPower_mat3_mod11_r4_h2

-- Theorem 3: Multiplicative-depth-0 linear sweeps (IMM, A^k, Mahajan-Vinay DET/charpoly)
#print axioms CatalyticPower.DepthZeroSweep.depth0_linear_sweep_correct
#print axioms CatalyticPower.DepthZeroSweep.depth0_imm_sweep_correct
#print axioms CatalyticPower.DepthZeroSweep.depth0_pow_sweep_correct
#print axioms CatalyticPower.DepthZeroSweep.phiMV_add
#print axioms CatalyticPower.DepthZeroSweep.depth0_mahajan_vinay_sweep_correct

-- Theorems 4 & 5: Unconditional 1-call additivity law, pebbling bound, and sharp 2-call NC barrier
#print axioms CatalyticPower.Barriers.one_call_additivity_law
#print axioms CatalyticPower.Barriers.one_call_squaring_impossible
#print axioms CatalyticPower.Barriers.one_call_squaring_impossible_mod7
#print axioms CatalyticPower.Barriers.one_call_squaring_impossible_mat2_mod2
#print axioms CatalyticPower.Barriers.one_call_squaring_impossible_matn
#print axioms CatalyticPower.Barriers.pebbling_chain_call_lower_bound
#print axioms CatalyticPower.Barriers.two_call_clean_nc_squaring_impossible
#print axioms CatalyticPower.Barriers.three_call_sym_squaring_identity
