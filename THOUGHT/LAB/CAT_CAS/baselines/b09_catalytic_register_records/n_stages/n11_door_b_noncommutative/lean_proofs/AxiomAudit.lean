-- SPDX-License-Identifier: Apache-2.0
import CatalyticNC

/-!
# Formal Axiom Audit (`AxiomAudit.lean`)

Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem in `CatalyticNC`.
Every theorem MUST depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}`
(ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms).
-/

#print axioms CatalyticNC.Barrier.passive_nc_barrier
#print axioms CatalyticNC.Barrier.passive_nc_barrier_universal
#print axioms CatalyticNC.Barrier.nonpassive_nc_pure_power_barrier
#print axioms CatalyticNC.Barrier.nonpassive_nc_pure_power_barrier_universal
#print axioms CatalyticNC.Barrier.general_nc_unclean_barrier
#print axioms CatalyticNC.FiniteDiff.fdProg_accessCount
#print axioms CatalyticNC.FiniteDiff.fdProg_correct
#print axioms CatalyticNC.NonVacuity.mat2_noncommutative
#print axioms CatalyticNC.NonVacuity.nonvac_fd_t4_mat2
#print axioms CatalyticNC.NonVacuity.nonvac_passive_t4_no_x4
#print axioms CatalyticNC.NonVacuity.nonvac_nonpassive_t4_no_x4
