import EthCrossover

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N14-B EthCrossover formalization.
  Every theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

#print axioms EthCrossover.int_binomial_expansion
#print axioms EthCrossover.newton_fI_interpolates_alt
#print axioms EthCrossover.newton_fI_full_window
#print axioms EthCrossover.pi1_involutive
#print axioms EthCrossover.pi2_involutive
#print axioms EthCrossover.pi1_pi2_commute
#print axioms EthCrossover.remark44_at_zero
#print axioms EthCrossover.remark44_at_one
#print axioms EthCrossover.remark44_at_two
#print axioms EthCrossover.remark44_kernel_fixed
#print axioms EthCrossover.remark44_direct_spectral_projection
#print axioms EthCrossover.remark44_dropped_measurement_fails
#print axioms EthCrossover.hQuad_even
#print axioms EthCrossover.global_V_truncation_mod_pow2
#print axioms EthCrossover.beigelTaruiP2_mod4
#print axioms EthCrossover.beigelTaruiP3_mod8
#print axioms EthCrossover.disjoint_sparsify_partition
#print axioms EthCrossover.boolean_mobius_deg2_pointwise
#print axioms EthCrossover.catalytic_paths_pairwise_disjoint
#print axioms EthCrossover.catalytic_total_time_le_config_space
#print axioms EthCrossover.catalytic_exists_fast_tape
#print axioms EthCrossover.catalytic_markov_half_fast_tapes
#print axioms EthCrossover.odd_prime_2adic_unit_obstruction
#print axioms EthCrossover.prime_support_engine1_invertible
#print axioms EthCrossover.dft_orthogonality_mod_p
#print axioms EthCrossover.direct_measurement_factorization
#print axioms EthCrossover.prime_17
#print axioms EthCrossover.nonvacuous_indSet4_count_eq_7
#print axioms EthCrossover.nonvacuous_prime17_engine1_valid
