import Wall2N37

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N37
  (65 public theorems in `Wall2N37.AGHPExactDisjAndDerandomization`,
   61 public theorems in `Wall2N37.AC0pCircuitsAndSmolenskyWall`, and
   41 public theorems in `Wall2N37.UnifiedElevenAxisFortressAndBounds`,
   167 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N37.AGHPExactDisjAndDerandomization (65 public theorems)
#print axioms Wall2N37.finSum_const
#print axioms Wall2N37.finSum_add
#print axioms Wall2N37.finSum_le_finSum
#print axioms Wall2N37.finSum_congr
#print axioms Wall2N37.finSum_le_mul_of_le
#print axioms Wall2N37.finSum_swap
#print axioms Wall2N37.finSum_ge_one_of_witness
#print axioms Wall2N37.finSum_bij
#print axioms Wall2N37.finCount_involution_flip_exact
#print axioms Wall2N37.finCount_add_not
#print axioms Wall2N37.finCount_congr
#print axioms Wall2N37.xorSum_zero
#print axioms Wall2N37.xorSum_flip_one
#print axioms Wall2N37.fieldCore_mul_zero
#print axioms Wall2N37.fieldCore_sub_eq_zero_iff
#print axioms Wall2N37.fieldCore_mul_ne_zero
#print axioms Wall2N37.polyEval_eq_linear_mul_add_rem
#print axioms Wall2N37.polyDivLinear_rem_eq_eval
#print axioms Wall2N37.polyDivLinear_len_and_lead
#print axioms Wall2N37.poly_root_implies_quotient_root
#print axioms Wall2N37.poly_root_count_le_deg
#print axioms Wall2N37.poly_any_nonzero_root_count_le_deg
#print axioms Wall2N37.fin_nonzero_has_set_bit
#print axioms Wall2N37.flipBit_involution
#print axioms Wall2N37.gf2Dot_flipBit_negates
#print axioms Wall2N37.beta_dot_balance_exact
#print axioms Wall2N37.beta_dot_zero_all_zero
#print axioms Wall2N37.overlapPoly_eval_zero_of_disjoint
#print axioms Wall2N37.overlapPoly_has_nonzero_of_witness
#print axioms Wall2N37.aghp_disj_zero_false_positives
#print axioms Wall2N37.aghp_single_trial_hit_lb_exact
#print axioms Wall2N37.aghp_single_trial_miss_ub_exact
#print axioms Wall2N37.aghp_r_trial_amplification_bound
#print axioms Wall2N37.aghp_r_threshold_logT_sufficient
#print axioms Wall2N37.shadow_first_divergence_implies_true_query_collision
#print axioms Wall2N37.aghp_adaptive_union_bound
#print axioms Wall2N37.aghp_adaptive_zero_fp
#print axioms Wall2N37.aghp_adaptive_third_error
#print axioms Wall2N37.aghp_exact_term_counts
#print axioms Wall2N37.aghp_exact_term_counts_b6_r2
#print axioms Wall2N37.aghp_witness_bits_cover_terms
#print axioms Wall2N37.aghp_rho_zero_beats_williams_two_fifths
#print axioms Wall2N37.coherentStackRec_closed_form
#print axioms Wall2N37.aghp_single_field_coherent_axis10_immune
#print axioms Wall2N37.nc1_undersized_r_breaks_one_third
#print axioms Wall2N37.nc2_undersized_field_vanishing_poly_all_roots
#print axioms Wall2N37.nc3_all_none_omission_flips_mod2
#print axioms Wall2N37.majority_vote_exact_of_lt_half_bad
#print axioms Wall2N37.majority_vote_exact_of_third_error
#print axioms Wall2N37.onesided_and_exact_of_lt_all_bad
#print axioms Wall2N37.derand_catalytic_loop_invariant
#print axioms Wall2N37.derand_catalytic_loop_restores_pool_and_exact
#print axioms Wall2N37.derand_bad_pool_corruption_cascades
#print axioms Wall2N37.single_field_lemma5_restores_all_seeds
#print axioms Wall2N37.pool_restored_all_seeds
#print axioms Wall2N37.derand_tier1_counter_bits_exact
#print axioms Wall2N37.derand_tier2_noncatalytic_dspace_linear_absorption
#print axioms Wall2N37.derand_tier2_time_product_law
#print axioms Wall2N37.whitebox_derand_beats_blackbox_saks_zhou
#print axioms Wall2N37.retroactive_dspace_upgrade_probe16
#print axioms Wall2N37.retroactive_dspace_upgrade_probe19_gapdisj
#print axioms Wall2N37.retroactive_dspace_upgrade_probe19_gapmaj_ghd
#print axioms Wall2N37.retroactive_dspace_upgrade_probe20_exact_disj
#print axioms Wall2N37.concrete_majority_derand_eq4_and_disj4_bounds
#print axioms Wall2N37.probe20_and_whitebox_derand_master_summary

-- Wall2N37.AC0pCircuitsAndSmolenskyWall (61 public theorems)
#print axioms Wall2N37.fin_inj_le
#print axioms Wall2N37.fin_prod_inj_le
#print axioms Wall2N37.le_of_pow_le_pow_base
#print axioms Wall2N37.decodeVecQ_encodeVecQ
#print axioms Wall2N37.encodeVecQ_decodeVecQ
#print axioms Wall2N37.allFin_eq_true_iff
#print axioms Wall2N37.tribe_clause_factorizes
#print axioms Wall2N37.tribes_eq_not_disj
#print axioms Wall2N37.tribes_rpspace_zero_error_on_zero_outputs
#print axioms Wall2N37.tribes_aghp_rank_tighter_than_disj
#print axioms Wall2N37.tribes_adaptive_third_error
#print axioms Wall2N37.tribes_dspace_two_fifths_upgrade
#print axioms Wall2N37.xor_and_bilinear_distributive_identity
#print axioms Wall2N37.mixed_xor_and_clause_bilinear_rank4
#print axioms Wall2N37.mixed_xor_and_4x4_invertible_full_gf2_rank
#print axioms Wall2N37.mixed_xor_and_or_zero_error_on_zero
#print axioms Wall2N37.mixed_degree_D_bilinear_witness_bound
#print axioms Wall2N37.mixed_ac0_dspace_two_fifths_upgrade
#print axioms Wall2N37.gf3_field_axioms
#print axioms Wall2N37.gf3_fermat_square_indicator
#print axioms Wall2N37.gf3_mod3_clause_indicator_exact
#print axioms Wall2N37.gf3_mod3_k3_bilinear_expansion
#print axioms Wall2N37.gf3Sum_zero
#print axioms Wall2N37.gf3Sum_congr
#print axioms Wall2N37.gf3Prod_all_one
#print axioms Wall2N37.gf3Prod_zero_or_one
#print axioms Wall2N37.char3_or_mod3_fermat_isolation_zero_error
#print axioms Wall2N37.char3_or_mod3_always_boolean
#print axioms Wall2N37.char3_c_balance_exact
#print axioms Wall2N37.char3_r_trial_amplification_third_error
#print axioms Wall2N37.char3_or_mod3_adaptive_third_error
#print axioms Wall2N37.gf27_signed_lemma5_uncomputation_exact
#print axioms Wall2N37.gf27_add_comm_and_neg
#print axioms Wall2N37.gf27_pool_restored_all_seeds
#print axioms Wall2N37.ac03_single_field_coherent_axis10_immune
#print axioms Wall2N37.ac03_dspace_two_fifths_upgrade
#print axioms Wall2N37.nc3_char3_fermat_truncation_corrupts_both_modes
#print axioms Wall2N37.smolensky_subspace_codimension_lb
#print axioms Wall2N37.smolensky_poly_approx_codimension_cor
#print axioms Wall2N37.zmodSub_cancel
#print axioms Wall2N37.fin_exists_le_avg
#print axioms Wall2N37.smolensky_probabilistic_to_deterministic_averaging
#print axioms Wall2N37.smolensky_error_exceeds_third_of_codim
#print axioms Wall2N37.dupPair_hammingWeight_eq_two_mul
#print axioms Wall2N37.mod6_dupPair_eq_mod3
#print axioms Wall2N37.tripTriple_hammingWeight_eq_three_mul
#print axioms Wall2N37.mod6_tripTriple_eq_mod2
#print axioms Wall2N37.mod6_hits_smolensky_wall_both_gf2_and_gf3
#print axioms Wall2N37.choose_absorption
#print axioms Wall2N37.div_pow_le_choose
#print axioms Wall2N37.choose_le_pow
#print axioms Wall2N37.constant_deg_monomial_upper_bound
#print axioms Wall2N37.choose_le_monomialCount
#print axioms Wall2N37.sqrt_binomial_pow_lb
#print axioms Wall2N37.sqrt_degree_forces_rho_poly_ge_half
#print axioms Wall2N37.rho_poly_ge_half_hits_williams_wall
#print axioms Wall2N37.maj_b_smolensky_wall_every_prime
#print axioms Wall2N37.smolensky_concrete_b4_b6_b8_binomial_codims
#print axioms Wall2N37.nc1_gf2_low_degree_fails_mod3_and_maj
#print axioms Wall2N37.nc2_gf3_low_degree_fails_mod2_mod6_and_maj
#print axioms Wall2N37.probe21_master_ac0p_smolensky_summary

-- Wall2N37.UnifiedElevenAxisFortressAndBounds (41 public theorems)
#print axioms Wall2N37.lt_of_pow_lt_pow
#print axioms Wall2N37.le_log2_of_two_pow_le
#print axioms Wall2N37.two_pow_ge_succ
#print axioms Wall2N37.polylog_absorbed_by_two_pow
#print axioms Wall2N37.polylog_absorbed_by_power
#print axioms Wall2N37.strict_rational_power_little_o
#print axioms Wall2N37.oddPow2Pair_left_inv
#print axioms Wall2N37.oddPow2Pair_ge_snd
#print axioms Wall2N37.cantor_diagonal_concrete
#print axioms Wall2N37.simulation_fits_strictly_inside_space
#print axioms Wall2N37.dspace_not_subset_time_class
#print axioms Wall2N37.dspace_whitebox_five_halves_transfer
#print axioms Wall2N37.dspace_whitebox_intermediate_dadapt_transfer
#print axioms Wall2N37.exact_disj_g1_strictly_subsumes_gapdisj_all_gamma
#print axioms Wall2N37.single_seed_vs_whitebox_dspace_vs_saks_zhou_trichotomy
#print axioms Wall2N37.taxonomy16_complete
#print axioms Wall2N37.taxonomy16_direct_dspace_count_eq_5
#print axioms Wall2N37.taxonomy16_whitebox_dspace_upgraded_count_eq_9
#print axioms Wall2N37.taxonomy16_total_dspace_breached_eq_14_and_survivors_eq_2
#print axioms Wall2N37.taxonomy16_full_dadapt_breach_count_eq_12
#print axioms Wall2N37.taxonomy16_single_seed_class_breakdown
#print axioms Wall2N37.taxonomy16_classes_disjoint_cover
#print axioms Wall2N37.master_deterministic_dspace_consolidation_14_families
#print axioms Wall2N37.t40_to_t64_williams_exact_brackets
#print axioms Wall2N37.t40_probe20_exact_disj_g1_single_and_det_certificates
#print axioms Wall2N37.t40_probe20_raw_wv_and_pad4_variants
#print axioms Wall2N37.t40_vs_t64_general_dnf_honest_crossover
#print axioms Wall2N37.t40_probe21_ac0_and_ac03_single_and_det_certificates
#print axioms Wall2N37.t40_probe21_fortress_survivors_maj_and_mod6
#print axioms Wall2N37.t40_retroactive_dspace_probe16_and_probe19_det_certificates
#print axioms Wall2N37.t48_to_t64_probe20_disj_g1_scaling_certificates
#print axioms Wall2N37.t64_probe21_ac0p_vs_maj_mod6_separation_certificate
#print axioms Wall2N37.t40_master_n37_deterministic_ordering_certificate
#print axioms Wall2N37.dadapt_piecewise_sub_sqrt_iff
#print axioms Wall2N37.eleven_axis_wall2_fortress_theorem
#print axioms Wall2N37.fortress_n37_subset_n35
#print axioms Wall2N37.fortress_strict_shrinkage_n35_to_n37
#print axioms Wall2N37.maj_and_mod6_canonical_11axis_survivors
#print axioms Wall2N37.fortress_survivors_require_both_axis10_and_axis11
#print axioms Wall2N37.wall2_axis_monotone_escalation_n18_to_n37
#print axioms Wall2N37.stage_n37_master_frontier_certificate
