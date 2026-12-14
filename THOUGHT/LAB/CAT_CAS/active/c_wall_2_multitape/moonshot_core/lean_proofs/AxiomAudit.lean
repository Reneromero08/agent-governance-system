/-
  AxiomAudit.lean
  Imports all four C-Wall 3 proof modules and prints the exact kernel axioms
  of every main theorem (must contain ONLY standard Lean axioms: propext,
  Classical.choice, Quot.sound -- ZERO sorryAx, ZERO custom axioms, ZERO native_decide).
-/
import Theorem1_AffineLowerBound
import Theorem2_5_NonlinearSeparations
import Theorem3_AllM_Telescoping
import Theorem6_7_Universality_And_T3_LowerBound

#print axioms Wall3.Theorem1.theorem1_affine_lower_bound
#print axioms Wall3.Theorem1.theorem1_corollary_6_3_t4
#print axioms Wall3.Theorem1.theorem1_corollary_infinite_family

#print axioms Wall3.NonlinearSeparations.Thm2B.theorem2B_gates_bijective
#print axioms Wall3.NonlinearSeparations.Thm2B.theorem2B_piecewise_affine
#print axioms Wall3.NonlinearSeparations.Thm2B.theorem2B_restores_and_delta_basis
#print axioms Wall3.NonlinearSeparations.Thm2B.theorem2B_computes_and3
#print axioms Wall3.NonlinearSeparations.Thm2B.theorem2B_universal

#print axioms Wall3.NonlinearSeparations.Thm5_M3.p3_telescoping_identity
#print axioms Wall3.NonlinearSeparations.Thm5_M3.theorem5_m3_all_gates_bijective
#print axioms Wall3.NonlinearSeparations.Thm5_M3.theorem5_m3_restores_and_computes
#print axioms Wall3.NonlinearSeparations.Thm5_M3.theorem5_formal_separation_6_3_t4

#print axioms Wall3.NonlinearSeparations.Thm5_AllM.block_shift_step
#print axioms Wall3.NonlinearSeparations.Thm5_AllM.theorem5_all_m_gates_bijective
#print axioms Wall3.NonlinearSeparations.Thm5_AllM.theorem5_all_m_merge_restores

#print axioms Wall3.Theorem3.theorem3_all_m_telescoping
#print axioms Wall3.Theorem3.M2_GL6.m2_gl6_gates_bijective
#print axioms Wall3.Theorem3.M2_GL6.m2_gl6_gates_linear
#print axioms Wall3.Theorem3.M2_GL6.m2_gl6_exhaustive_256

#print axioms Wall3.Theorem6_7.Thm6_M3.theorem6_m3_full_universality
#print axioms Wall3.Theorem6_7.Thm6_AllM.p0StepMask_nonzero
#print axioms Wall3.Theorem6_7.Thm6_AllM.p0ShiftMask_final_eq_last
#print axioms Wall3.Theorem6_7.Thm6_AllM.theorem6_all_m_zero_gr_deg_m_minus_1
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.t3_no_parallel_edges
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.t3_four_cycle_valid4
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.valid4_k23_classify
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.valid4_k33_plane_lock
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.t3_no_k35
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.bitvec2_k44_no_solution
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.t3_no_k44
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.theorem7_s_eq_2k_impossible
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.theorem7_t3_k35_lower_bound
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.theorem7_4d2c_t3_impossible
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.theorem7_6d3c_t3_impossible
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.theorem7_8d4c_t3_impossible
#print axioms Wall3.Theorem6_7.Thm7_T3_LowerBound.theorem7_11d6c_t3_impossible
