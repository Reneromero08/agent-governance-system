import Wall2N33

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N33
  (59 public theorems in `Wall2N33.BPSpaceRSSketch`,
   61 public theorems in `Wall2N33.OddPrimeAndCRTLemma5`, and
   43 public theorems in `Wall2N33.UnifiedN33FrontierAndBounds`,
   163 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N33.BPSpaceRSSketch (59 public theorems)
#print axioms Wall2N33.finSum_zero
#print axioms Wall2N33.finSum_add
#print axioms Wall2N33.finSum_const
#print axioms Wall2N33.finSum_le_finSum
#print axioms Wall2N33.finSum_le_mul_of_le
#print axioms Wall2N33.finSum_swap
#print axioms Wall2N33.finSum_eq_single
#print axioms Wall2N33.xorSum_false
#print axioms Wall2N33.xorSum_xor
#print axioms Wall2N33.xorSum_and_left
#print axioms Wall2N33.xorSum_and_right
#print axioms Wall2N33.xorSum_swap
#print axioms Wall2N33.xorSum_eq_single
#print axioms Wall2N33.carry_iff_gt_compl
#print axioms Wall2N33.carryPred_eq_gtPred_bitNot
#print axioms Wall2N33.carry_eq_gt_base_cases_b0_b1
#print axioms Wall2N33.bitNot_eq_xor_mask
#print axioms Wall2N33.carryPred_eq_gtPred_xor_mask
#print axioms Wall2N33.carryPred_eq_gtPred_xor_b4_exhaustive
#print axioms Wall2N33.rectPart_length
#print axioms Wall2N33.rectPart_length_lt_pow
#print axioms Wall2N33.rectPart_eq_count
#print axioms Wall2N33.rectPart_neq_count
#print axioms Wall2N33.rectPart_sound
#print axioms Wall2N33.rectPart_hitCount
#print axioms Wall2N33.rectPart_total_coverage
#print axioms Wall2N33.rectPart_pairwise_disjoint
#print axioms Wall2N33.rectPart_eq_xorSum
#print axioms Wall2N33.rectPart_neq_xorSum
#print axioms Wall2N33.rectPart_zstar_conservation
#print axioms Wall2N33.sketch_partition_unique_witness_any_seed
#print axioms Wall2N33.bsearch_path_unique_witness_count
#print axioms Wall2N33.rectPart_concrete_cardinalities
#print axioms Wall2N33.nc2_naive_idx_prefix_double_witness_cancels
#print axioms Wall2N33.nc2_concrete_b4_colliding_witness_cancels
#print axioms Wall2N33.shadow_machine_deterministic
#print axioms Wall2N33.shadow_first_divergence_implies_true_query_collision
#print axioms Wall2N33.shadow_matches_true_of_no_true_query_collision
#print axioms Wall2N33.bad_seeds_le_sum_step_collisions
#print axioms Wall2N33.bad_seeds_union_bound
#print axioms Wall2N33.uniform_seed_third_error
#print axioms Wall2N33.uniform_seed_one_over_T_error
#print axioms Wall2N33.uniform_seed_3logT_sufficient
#print axioms Wall2N33.bsearch_prefix_degree_geometric_sum
#print axioms Wall2N33.explicit_seed_evades_n24_qi_wall
#print axioms Wall2N33.nc1_undersized_seed_field_breaks_union_bound
#print axioms Wall2N33.bpspace_rho_exponent_balance
#print axioms Wall2N33.bpspace_sub_sqrt_iff
#print axioms Wall2N33.bpspace_two_fifths_upper_fifth_power
#print axioms Wall2N33.bpspace_two_fifths_lower_fifth_power
#print axioms Wall2N33.bpspace_eq_b_two_fifths
#print axioms Wall2N33.bpspace_gt_b_two_fifths
#print axioms Wall2N33.bpspace_carry_b_two_fifths
#print axioms Wall2N33.bpspace_hamming_d_two_fifths
#print axioms Wall2N33.bpspace_witness_1_4_four_ninths
#print axioms Wall2N33.bpspace_barrier_1_2_hits_sqrt
#print axioms Wall2N33.saks_zhou_three_halves_misses_sqrt
#print axioms Wall2N33.saks_zhou_general_rho_always_misses_sqrt
#print axioms Wall2N33.bpspace_disj_b_survives_wall

-- Wall2N33.OddPrimeAndCRTLemma5 (61 public theorems)
#print axioms Wall2N33.charPField_zero_add
#print axioms Wall2N33.charPField_add_neg_cancel
#print axioms Wall2N33.charPField_neg_add_cancel
#print axioms Wall2N33.charPField_right_distrib
#print axioms Wall2N33.charPField_mul_zero
#print axioms Wall2N33.charPField_mul_neg
#print axioms Wall2N33.charPField_two_mul_ne_zero
#print axioms Wall2N33.charPField_neg_ne_self
#print axioms Wall2N33.gf27_encode_decode
#print axioms Wall2N33.gf27_add_axioms
#print axioms Wall2N33.gf27_mul_axioms
#print axioms Wall2N33.gf27_inv_mul
#print axioms Wall2N33.gf27_mul_ne_zero
#print axioms Wall2N33.gf27_two_ne_zero_and_neg_ne_self
#print axioms Wall2N33.signed_poolAdd_cancel
#print axioms Wall2N33.signed_lemma5_exact_deposit_and_restoration
#print axioms Wall2N33.signed_lemma5_additive_sum_exact
#print axioms Wall2N33.nc1_char2_plus_uncompute_corrupts_odd_char
#print axioms Wall2N33.nc1_gf27_concrete_corruption
#print axioms Wall2N33.gf3Sum_zero
#print axioms Wall2N33.gf3Sum_add
#print axioms Wall2N33.gf3Sum_mul_left
#print axioms Wall2N33.gf3Sum_mul_right
#print axioms Wall2N33.gf3Sum_swap
#print axioms Wall2N33.fermat_eq_indicator_mod3
#print axioms Wall2N33.fermat_eq_indicator_general
#print axioms Wall2N33.mod3_gf3_exact_factorization
#print axioms Wall2N33.mod3_gf3_rank_formula_concrete
#print axioms Wall2N33.modp_degree_d_rank_upper_bound
#print axioms Wall2N33.mod5_deg4_ub_concrete_b4_to_b8
#print axioms Wall2N33.gf2_invertible_rank_ge_n
#print axioms Wall2N33.zeta_self_inverse
#print axioms Wall2N33.mobiusCoeff_period3_and_char
#print axioms Wall2N33.mod3_zeta_diagonalization
#print axioms Wall2N33.ip_zeta_diagonalization
#print axioms Wall2N33.fmix_zeta_diagonalization
#print axioms Wall2N33.zeta_diag_rank_exact
#print axioms Wall2N33.mod3_gf2_rank_eq_N1_exact
#print axioms Wall2N33.fmix_gf2_rank_eq_N1_sub_b_exact
#print axioms Wall2N33.pascal_mod6_six_cycle_invariant
#print axioms Wall2N33.N1_exact_tight_lower_bound
#print axioms Wall2N33.mod3_and_fmix_gf2_rank_concrete_b4_to_b8
#print axioms Wall2N33.gf3_invertible_rank_ge_n
#print axioms Wall2N33.hadamard_gf3_square_eq_two_pow_id
#print axioms Wall2N33.ip_gf3_rank_ge_two_pow_sub_one
#print axioms Wall2N33.char3_ip_from_fmix_identity
#print axioms Wall2N33.fmix_gf3_hadamard_rank_lower_bound
#print axioms Wall2N33.crt_tandem_two_pool_exact_restoration
#print axioms Wall2N33.unique_crt_match
#print axioms Wall2N33.crt_product_indicator_exact
#print axioms Wall2N33.dspace_odd_prime_exponent_balance
#print axioms Wall2N33.dspace_sub_sqrt_iff
#print axioms Wall2N33.dspace_crt_two_fifths_upper_fifth_power
#print axioms Wall2N33.dspace_mod3_and_mod5_two_fifths
#print axioms Wall2N33.double_sided_separation_fmix
#print axioms Wall2N33.choose_absorption
#print axioms Wall2N33.div_pow_le_choose
#print axioms Wall2N33.bbr_binomial_pow2_lower_bound
#print axioms Wall2N33.bbr_log2_monomials_ge_half_sqrt_log
#print axioms Wall2N33.bbr_z6_disj_hits_williams_wall
#print axioms Wall2N33.bbr_monomials_concrete_table

-- Wall2N33.UnifiedN33FrontierAndBounds (43 public theorems)
#print axioms Wall2N33.unified_rho_exponent_balance
#print axioms Wall2N33.unified_rho_sub_sqrt_iff
#print axioms Wall2N33.unified_rho_anchor_points
#print axioms Wall2N33.unified_rho_strictly_monotone
#print axioms Wall2N33.unified_rho_witness_ladder
#print axioms Wall2N33.bpspace_vs_dspace_strict_separation
#print axioms Wall2N33.bpspace_vs_dspace_exponent_inversion_table
#print axioms Wall2N33.unified_five_halves_beats_williams_two
#print axioms Wall2N33.unified_multi_prime_crt_beats_single_prime_wall
#print axioms Wall2N33.lt_of_pow_lt_pow
#print axioms Wall2N33.le_log2_of_two_pow_le
#print axioms Wall2N33.two_pow_ge_succ
#print axioms Wall2N33.polylog_absorbed_by_two_pow
#print axioms Wall2N33.polylog_absorbed_by_power
#print axioms Wall2N33.strict_rational_power_little_o
#print axioms Wall2N33.oddPow2Pair_left_inv
#print axioms Wall2N33.oddPow2Pair_ge_snd
#print axioms Wall2N33.cantor_diagonal_concrete
#print axioms Wall2N33.simulation_fits_strictly_inside_space
#print axioms Wall2N33.dspace_not_subset_time_class
#print axioms Wall2N33.dspace_two_fifths_time_lower_bound_transfer
#print axioms Wall2N33.bpspace_two_fifths_time_lower_bound_transfer
#print axioms Wall2N33.taxonomy_nine_predicates_complete
#print axioms Wall2N33.taxonomy_dspace_breach_count_eq_4
#print axioms Wall2N33.taxonomy_bpspace_only_breach_count_eq_4
#print axioms Wall2N33.taxonomy_total_breached_count_eq_8
#print axioms Wall2N33.taxonomy_single_prime_vs_crt_extension
#print axioms Wall2N33.taxonomy_n31_to_n33_strict_expansion
#print axioms Wall2N33.taxonomy_every_breach_beats_williams_and_disj_survives
#print axioms Wall2N33.taxonomy_dspace_and_bpspace_disjoint_cover_of_breaches
#print axioms Wall2N33.t40_williams_sqrt_exact_bracket
#print axioms Wall2N33.t40_bpspace_eq_b_certificates
#print axioms Wall2N33.t40_bpspace_gt_and_carry_certificates
#print axioms Wall2N33.t40_bpspace_hamming1_certificates
#print axioms Wall2N33.t40_bpspace_hamming2_certificates
#print axioms Wall2N33.t40_dspace_ip_mod3_mod5_certificates
#print axioms Wall2N33.t40_dspace_crt_fmix_vs_single_prime_collapses
#print axioms Wall2N33.t40_z6_bbr_disj_wall_certificate
#print axioms Wall2N33.t40_master_comparison_summary
#print axioms Wall2N33.shrunk_wall2_fortress_theorem
#print axioms Wall2N33.wall2_fortress_strict_monotone_shrinkage
#print axioms Wall2N33.disj_b_canonical_fortress_survivor
#print axioms Wall2N33.stage_n33_master_frontier_certificate
