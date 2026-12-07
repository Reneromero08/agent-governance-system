import Wall2N35

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N35
  (59 public theorems in `Wall2N35.DAdaptAndCrossPrimeBarrier`,
   63 public theorems in `Wall2N35.AdaptiveGapSubsampling`, and
   41 public theorems in `Wall2N35.UnifiedAxis10FortressAndBounds`,
   163 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N35.DAdaptAndCrossPrimeBarrier (59 public theorems)
#print axioms Wall2N35.addPool_add_zero
#print axioms Wall2N35.addPool_add_right_cancel
#print axioms Wall2N35.addPool_add_ne_self_of_ne_zero
#print axioms Wall2N35.readCleanBit_decodes_exact
#print axioms Wall2N35.readCleanBit_restores_pool_exact
#print axioms Wall2N35.readCleanBit_preserves_other_registers
#print axioms Wall2N35.readCleanBit_streaming_exact_and_restores
#print axioms Wall2N35.readCleanBit_stream_disj_exact
#print axioms Wall2N35.readCleanBit_stream_threshold_exact
#print axioms Wall2N35.readCleanBit_stream_maj_exact
#print axioms Wall2N35.readCleanBit_disj_maj_scratch_log_b
#print axioms Wall2N35.readCleanBit_concrete_b6_disj_maj_witness
#print axioms Wall2N35.nc1_uncomputed_rcb_scratch_corrupts_pool
#print axioms Wall2N35.nc1_concrete_char2_uncomputed_rcb_flips_output
#print axioms Wall2N35.nat_le_of_pow_le_pow
#print axioms Wall2N35.dadapt_triple_product_identity
#print axioms Wall2N35.dadapt_cube_space_lower_bound
#print axioms Wall2N35.dadapt_regime1_two_fifths_dominates
#print axioms Wall2N35.dadapt_regime2_cube_root_dominates
#print axioms Wall2N35.dadapt_sub_sqrt_iff_dadapt_sq_lt_T
#print axioms Wall2N35.nc2_dadapt_ge_sqrt_forces_williams_wall
#print axioms Wall2N35.dadapt_rational_sub_sqrt_iff
#print axioms Wall2N35.dadapt_piecewise_exponent_balance
#print axioms Wall2N35.dadapt_rational_strictly_monotone
#print axioms Wall2N35.dadapt_achievability_regime1_two_fifths
#print axioms Wall2N35.dadapt_achievability_regime2_cube_root
#print axioms Wall2N35.dadapt_phase_transition_witness_ladder
#print axioms Wall2N35.dadapt_time_lb_reciprocal_inversion
#print axioms Wall2N35.nat_gcd_bezout
#print axioms Wall2N35.nat_coprime_bezout
#print axioms Wall2N35.ringCore_add_zero
#print axioms Wall2N35.ringCore_nsmul_add
#print axioms Wall2N35.ringCore_nsmul_mul
#print axioms Wall2N35.ringCore_nsmul_zero
#print axioms Wall2N35.addHom_map_zero
#print axioms Wall2N35.addHom_map_nsmul
#print axioms Wall2N35.coprime_char_addHom_eq_zero
#print axioms Wall2N35.no_unital_ringHom_coprime_char
#print axioms Wall2N35.zmodRingCore_hasChar
#print axioms Wall2N35.no_unital_ringHom_zmod2_zmod3
#print axioms Wall2N35.no_unital_ringHom_gf2m_gf3m
#print axioms Wall2N35.prodRing_orthogonal_idempotents
#print axioms Wall2N35.zmod6_concrete_orthogonal_idempotents
#print axioms Wall2N35.prodRing_poly_splits
#print axioms Wall2N35.prodRing_no_poly_computes_cross_indicator
#print axioms Wall2N35.stackCohRec_non_switching
#print axioms Wall2N35.stackCohRec_closed_form
#print axioms Wall2N35.stackCoh_delta_r_delta_q_eq_zero
#print axioms Wall2N35.stackFbRec_closed_form
#print axioms Wall2N35.stackFbRec_ge_bilinear
#print axioms Wall2N35.stackFb_general_step_lower_bound
#print axioms Wall2N35.stackFb_delta_r_delta_q_exact
#print axioms Wall2N35.stackFb_delta_r_delta_q_pos
#print axioms Wall2N35.delta_r_delta_q_four_engine_concrete
#print axioms Wall2N35.feedback_bilinear_forces_williams_wall
#print axioms Wall2N35.crt_fmix_bounded_dadapt_iff
#print axioms Wall2N35.crt_fmix_full_adaptivity_collapses
#print axioms Wall2N35.single_prime_vs_crt_dichotomy
#print axioms Wall2N35.probe18_master_dadapt_crossprime_summary

-- Wall2N35.AdaptiveGapSubsampling (63 public theorems)
#print axioms Wall2N35.finSum_zero
#print axioms Wall2N35.finSum_add
#print axioms Wall2N35.finSum_const
#print axioms Wall2N35.finSum_mul_right
#print axioms Wall2N35.finSum_le_finSum
#print axioms Wall2N35.finSum_congr
#print axioms Wall2N35.finSum_le_mul_of_le
#print axioms Wall2N35.finSum_swap
#print axioms Wall2N35.finSum_eq_single
#print axioms Wall2N35.xorSum_eq_single
#print axioms Wall2N35.decodeBits_encodeBits
#print axioms Wall2N35.encodeBits_decodeBits
#print axioms Wall2N35.restrictS_unique_witness_count
#print axioms Wall2N35.restrictS_zstar_conservation
#print axioms Wall2N35.restrictS_unique_witness_eval
#print axioms Wall2N35.restrictS_s0_clean_base_case
#print axioms Wall2N35.restrictS_axis10_immune_coherent_stack
#print axioms Wall2N35.witnessSubDisj_eq_subDisj
#print axioms Wall2N35.nc3_raw_mod2_overlap2_cancels
#print axioms Wall2N35.nc3_concrete_b12_s3_overlap2_cancels
#print axioms Wall2N35.nat_bernoulli_lower
#print axioms Wall2N35.nat_bernoulli_doubling
#print axioms Wall2N35.nat_bernoulli_amplification
#print axioms Wall2N35.tupleSum_const_one
#print axioms Wall2N35.tupleSum_congr
#print axioms Wall2N35.tupleSum_le_tupleSum
#print axioms Wall2N35.tupleSum_swap_fin
#print axioms Wall2N35.gapdisj_zero_false_positives
#print axioms Wall2N35.gapdisj_miss_count_exact
#print axioms Wall2N35.gapdisj_false_negative_count_le
#print axioms Wall2N35.gapdisj_bernoulli_step_decay
#print axioms Wall2N35.shadow_first_divergence_implies_true_query_collision
#print axioms Wall2N35.tuple_adaptive_union_bound
#print axioms Wall2N35.gapdisj_adaptive_corpspace_one_sided_soundness
#print axioms Wall2N35.gapdisj_adaptive_corpspace_third_error
#print axioms Wall2N35.corpspace_gapdisj_sub_sqrt_iff
#print axioms Wall2N35.corpspace_gapdisj_witness_ladder
#print axioms Wall2N35.nc1_gapdisj_gamma_le_half_hits_wall
#print axioms Wall2N35.choose_eq_zero_of_lt
#print axioms Wall2N35.choose_self
#print axioms Wall2N35.choose_symm
#print axioms Wall2N35.sum_choose_eq_pow_two
#print axioms Wall2N35.sum_choose_even_le_pow_four
#print axioms Wall2N35.sum_choose_odd_half_eq_pow_four
#print axioms Wall2N35.tupleWeightCount_exact
#print axioms Wall2N35.gapmaj_four_b1_b0_eq
#print axioms Wall2N35.gapmaj_monomial_le_balanced_even
#print axioms Wall2N35.gapmaj_monomial_le_balanced_odd
#print axioms Wall2N35.gapmaj_chernoff_even
#print axioms Wall2N35.gapmaj_chernoff_odd_yes
#print axioms Wall2N35.gapmaj_chernoff_odd_no
#print axioms Wall2N35.ghd_two_sided_chernoff_odd
#print axioms Wall2N35.gapmaj_bernoulli_logT_amplification_even
#print axioms Wall2N35.gapmaj_bernoulli_logT_amplification_odd
#print axioms Wall2N35.gapmaj_ghd_adaptive_bpspace_third_error
#print axioms Wall2N35.bpspace_gapmaj_sub_sqrt_iff
#print axioms Wall2N35.bpspace_gapmaj_witness_ladder
#print axioms Wall2N35.nc2_gapmaj_delta_le_quarter_hits_wall
#print axioms Wall2N35.corpspace_vs_bpspace_gap_exponent_comparison
#print axioms Wall2N35.kwise_poly_seed_budget_bound
#print axioms Wall2N35.saks_zhou_three_halves_misses_sqrt
#print axioms Wall2N35.saks_zhou_general_ge_two_fifths_misses_sqrt
#print axioms Wall2N35.probe19_master_adaptive_subsampling_summary

-- Wall2N35.UnifiedAxis10FortressAndBounds (41 public theorems)
#print axioms Wall2N35.lt_of_pow_lt_pow
#print axioms Wall2N35.le_log2_of_two_pow_le
#print axioms Wall2N35.two_pow_ge_succ
#print axioms Wall2N35.polylog_absorbed_by_two_pow
#print axioms Wall2N35.polylog_absorbed_by_power
#print axioms Wall2N35.strict_rational_power_little_o
#print axioms Wall2N35.oddPow2Pair_left_inv
#print axioms Wall2N35.oddPow2Pair_ge_snd
#print axioms Wall2N35.cantor_diagonal_concrete
#print axioms Wall2N35.simulation_fits_strictly_inside_space
#print axioms Wall2N35.dspace_not_subset_time_class
#print axioms Wall2N35.dspace_dadapt_five_halves_transfer
#print axioms Wall2N35.dspace_dadapt_intermediate_transfer
#print axioms Wall2N35.corpspace_gapdisj_five_halves_transfer
#print axioms Wall2N35.corpspace_gapdisj_gamma_transfer
#print axioms Wall2N35.bpspace_gapmaj_five_halves_transfer
#print axioms Wall2N35.bpspace_gapmaj_delta_transfer
#print axioms Wall2N35.three_class_dspace_corpspace_bpspace_separation
#print axioms Wall2N35.unified_dadapt_and_gap_reciprocal_lb_table
#print axioms Wall2N35.taxonomy12_complete
#print axioms Wall2N35.taxonomy12_dspace_count_eq_5
#print axioms Wall2N35.taxonomy12_corpspace_count_eq_1
#print axioms Wall2N35.taxonomy12_bpspace_count_eq_5
#print axioms Wall2N35.taxonomy12_full_dadapt_breach_count_eq_9
#print axioms Wall2N35.taxonomy12_total_breached_eq_11_and_survivor_eq_1
#print axioms Wall2N35.taxonomy12_classes_disjoint_cover
#print axioms Wall2N35.taxonomy12_every_breach_beats_williams_and_survivor_wall
#print axioms Wall2N35.t40_williams_sqrt_exact_bracket
#print axioms Wall2N35.t40_probe18_rcb_disj_maj_certificates
#print axioms Wall2N35.t40_probe18_crt_fmix_and_single_field_invariants
#print axioms Wall2N35.t40_probe19_gapdisj_certificates
#print axioms Wall2N35.t40_probe19_gapmaj_ghd_certificates
#print axioms Wall2N35.t40_probe19_rvis_and_kwise_tighter_certificates
#print axioms Wall2N35.t40_saks_zhou_scale_above_williams
#print axioms Wall2N35.t40_master_n35_ordering_certificate
#print axioms Wall2N35.ten_axis_wall2_fortress_theorem
#print axioms Wall2N35.fortress_n35_subset_n33
#print axioms Wall2N35.fortress_strict_shrinkage_n33_to_n35
#print axioms Wall2N35.exact_disj_full_adapt_canonical_survivor
#print axioms Wall2N35.wall2_axis_monotone_escalation_n18_to_n35
#print axioms Wall2N35.stage_n35_master_frontier_certificate
