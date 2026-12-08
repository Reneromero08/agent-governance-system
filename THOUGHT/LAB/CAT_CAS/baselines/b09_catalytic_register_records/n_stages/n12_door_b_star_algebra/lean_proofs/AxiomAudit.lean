-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12

/-!
# Formal Axiom Audit (`AxiomAudit.lean`)

Prints the exact Lean 4.35.0 kernel axiom dependencies of EVERY main theorem in `CatalyticN12`.
Every theorem MUST depend ONLY on subsets of `{propext, Classical.choice, Quot.sound}`
(ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO custom axioms).
-/

-- Base N11-A barriers
#print axioms CatalyticN12.Barrier.passive_nc_barrier_universal
#print axioms CatalyticN12.Barrier.nonpassive_nc_pure_power_barrier_universal

-- Theorem A: Multiplicative / Controlled Access & Multiplicative Output Barrier
#print axioms CatalyticN12.MulBarrier.mulAccess_passive_barrier_universal
#print axioms CatalyticN12.MulBarrier.mulAccess_passive_barrier_2t
#print axioms CatalyticN12.MulBarrier.mulAccess_passive_regMulOutput_barrier
#print axioms CatalyticN12.MulBarrier.mulAccess_nonpassive_pure_power_barrier_universal
#print axioms CatalyticN12.MulBarrier.mulAccess_nonpassive_pure_power_barrier_2t
#print axioms CatalyticN12.MulBarrier.mulAccess_t1_achieves_x1
#print axioms CatalyticN12.MulBarrier.mulAccess_t1_cannot_reach_x2
#print axioms CatalyticN12.MulBarrier.mulAccess_t2_cannot_reach_x4

-- Theorem B: Cyclic-Cut Trace & Multi-Trace Barrier
#print axioms CatalyticN12.TraceBarrier.trace_passive_barrier
#print axioms CatalyticN12.TraceBarrier.trace_passive_barrier_universal
#print axioms CatalyticN12.TraceBarrier.nonvac_circShift_trace_nonzero
#print axioms CatalyticN12.TraceBarrier.traceFdProg_accessCount
#print axioms CatalyticN12.TraceBarrier.traceFdProg_correct_mat
#print axioms CatalyticN12.TraceBarrier.nonvac_trace_t4_no_trX4

-- Theorem C: *-Algebra (R^T) + diag(R) + Hadamard (A o B) Barrier
#print axioms CatalyticN12.StarBarrier.star_passive_barrier
#print axioms CatalyticN12.StarBarrier.star_passive_barrier_universal
#print axioms CatalyticN12.StarBarrier.star_nonpassive_pure_power_barrier
#print axioms CatalyticN12.StarBarrier.star_nonpassive_pure_power_barrier_universal
#print axioms CatalyticN12.StarBarrier.nonvac_star_ops_nontrivial
#print axioms CatalyticN12.StarBarrier.nonvac_star_passive_t4_no_x4
#print axioms CatalyticN12.StarBarrier.nonvac_star_nonpassive_t4_no_x4
