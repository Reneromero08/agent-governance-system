import Wall2N21

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N21 Wall2N21 zero-Mathlib Lean 4.35.0
  formalization (69 public theorems across 2 modules).
  Every public theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

-- Module 1: Wall2N21.HyperbolaObstructions (35 public theorems)
#print axioms Wall2N21.finSum_const
#print axioms Wall2N21.finSum_le_finSum
#print axioms Wall2N21.finSum_add
#print axioms Wall2N21.finSum_mul_left
#print axioms Wall2N21.finSum_mul_right
#print axioms Wall2N21.finSum_swap
#print axioms Wall2N21.finSum_single_le
#print axioms Wall2N21.finSum_eq_single
#print axioms Wall2N21.finSum_indicator_le
#print axioms Wall2N21.countBool_all_true
#print axioms Wall2N21.nodup_fin_list_length_le
#print axioms Wall2N21.countBool_injective_on_subset_le
#print axioms Wall2N21.pack2_injective
#print axioms Wall2N21.classical_parking_recovered_count_le
#print axioms Wall2N21.classical_parking_exact_wall
#print axioms Wall2N21.classical_parking_exact_global_inj_wall
#print axioms Wall2N21.classical_parking_lossy_wall
#print axioms Wall2N21.gMul_conj_self_re
#print axioms Wall2N21.vecNormSq_basisVec
#print axioms Wall2N21.povm_full_implies_diag
#print axioms Wall2N21.povm_trace_sum_eq
#print axioms Wall2N21.quantum_unital_povm_parking_trace_bound
#print axioms Wall2N21.quantum_unital_povm_parking_wall
#print axioms Wall2N21.quantum_unital_povm_parking_lossy_wall
#print axioms Wall2N21.quantum_unital_povm_parking_exact_wall
#print axioms Wall2N21.williams_parking_failure_concrete_witness
#print axioms Wall2N21.williams_parking_asymptotic_witness
#print axioms Wall2N21.supernode_hyperbola_invariance
#print axioms Wall2N21.supernode_exponent_invariance
#print axioms Wall2N21.micro_node_pebble_cancellation
#print axioms Wall2N21.micro_node_exponent_cancellation
#print axioms Wall2N21.bounded_depth_mirage_identity
#print axioms Wall2N21.hyperbola_exact_half
#print axioms Wall2N21.sub_sqrt_iff_below_hyperbola
#print axioms Wall2N21.self_contained_vs_oracle_calling_witness

-- Module 2: Wall2N21.UnitalThermalDQC (34 public theorems)
#print axioms Wall2N21.finSumInt_sub
#print axioms Wall2N21.natAbs_add_le
#print axioms Wall2N21.natAbs_finSumInt_le
#print axioms Wall2N21.bistochastic_preserves_uniform
#print axioms Wall2N21.bistochastic_linf_conserved
#print axioms Wall2N21.bistochastic_l1_contraction
#print axioms Wall2N21.mixed_perm_is_bistochastic
#print axioms Wall2N21.mixed_perm_l1_contraction
#print axioms Wall2N21.mixed_unitary_unital
#print axioms Wall2N21.mixed_unitary_opnorm_conserved
#print axioms Wall2N21.mixed_unitary_trajectory_opnorm_conserved
#print axioms Wall2N21.mixed_unitary_trace_dist_contraction
#print axioms Wall2N21.unital_thermal_telescoping_step
#print axioms Wall2N21.unital_thermal_telescoping_induction
#print axioms Wall2N21.unital_thermal_dqc_sub_sqrt_preserved
#print axioms Wall2N21.projective_postselection_opnorm_bound
#print axioms Wall2N21.conditioned_postselection_opnorm_bound
#print axioms Wall2N21.reset_channel_opnorm_bound
#print axioms Wall2N21.iterated_reset_opnorm_blowup
#print axioms Wall2N21.global_reset_budget_ceiling
#print axioms Wall2N21.one_bit_per_call_violates_budget
#print axioms Wall2N21.one_bit_per_call_concrete_witness
#print axioms Wall2N21.xorFinPow2_involutive
#print axioms Wall2N21.stinespringPerm_involutive
#print axioms Wall2N21.deferred_measurement_space_accounting
#print axioms Wall2N21.superposed_query_decoherence_zero_offdiag
#print axioms Wall2N21.identical_unitary_preserves_coherence
#print axioms Wall2N21.reset_blowup_witness_q1_c3
#print axioms Wall2N21.holographic_tfd_purifying_accounting
#print axioms Wall2N21.programmable_conjugation_norm_preserving
#print axioms Wall2N21.programmable_conjugation_opnorm_conserved
#print axioms Wall2N21.programmable_conjugation_non_identity
#print axioms Wall2N21.programmable_conjugation_preserves_distinct
#print axioms Wall2N21.programmable_conjugation_concrete_witness
