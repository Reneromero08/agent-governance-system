import Wall2N29

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N29
  (42 public theorems in `Wall2N29.RoleSwitchAndMultiCursor`,
   43 public theorems in `Wall2N29.AdaptiveQuasinormAndCausalDepth`, and
   40 public theorems in `Wall2N29.UnifiedLowerBoundsAndBarriers`,
   125 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N29.RoleSwitchAndMultiCursor (42 public theorems)
#print axioms Wall2N29.finSum_zero
#print axioms Wall2N29.finSum_add
#print axioms Wall2N29.finSum_const
#print axioms Wall2N29.finSum_mul_left
#print axioms Wall2N29.finSum_le_finSum
#print axioms Wall2N29.finSum_swap
#print axioms Wall2N29.finSum_eq_single
#print axioms Wall2N29.argminFin_le_avg
#print axioms Wall2N29.exists_fin_le_avg
#print axioms Wall2N29.finSum_stepCrosses_succ_le_one
#print axioms Wall2N29.finSum_stepCrosses_pred_le_one
#print axioms Wall2N29.finSum_stepCrosses_zero
#print axioms Wall2N29.finSum_trajCrossings_le_moves
#print axioms Wall2N29.finSum_div_le_div_finSum
#print axioms Wall2N29.single_shared_global_offset_k_tapes
#print axioms Wall2N29.bottom_up_budget_sum_bound_s
#print axioms Wall2N29.concrete_shared_global_offset_3tape_witness
#print axioms Wall2N29.validSingleWildPhase_refl
#print axioms Wall2N29.validSingleWildPhase_single_step
#print axioms Wall2N29.validSingleWildPhase_hereditary
#print axioms Wall2N29.simultaneous_two_tape_reversal_forces_cut
#print axioms Wall2N29.allFin_eq_true_iff
#print axioms Wall2N29.onlineRoleLock_valid_and_maximal
#print axioms Wall2N29.greedy_first_reversal_role_lock_optimal
#print axioms Wall2N29.cross_role_base_assembly_preserves_depth
#print axioms Wall2N29.refTape_eq_init_of_unwritten
#print axioms Wall2N29.readonly_reversals_zero_hazards
#print axioms Wall2N29.concrete_readonly_full_amplitude_reversals_witness
#print axioms Wall2N29.lastTrueFin_some_spec
#print axioms Wall2N29.cursorIvtPred_monotone_after_lock
#print axioms Wall2N29.multicursor_disjoint_footprint_evalCell_exact
#print axioms Wall2N29.multicursor_space_exponent_balance
#print axioms Wall2N29.multicursor_open_triangle_sub_sqrt_iff
#print axioms Wall2N29.multicursor_q_feasibility
#print axioms Wall2N29.multicursor_witness_0_0_two_fifths
#print axioms Wall2N29.multicursor_witness_1_5_0_twelve_twentyfifths
#print axioms Wall2N29.multicursor_witness_1_10_1_12_fortynine_hundredths
#print axioms Wall2N29.multicursor_barrier_1_4_0_hits_sqrt
#print axioms Wall2N29.multicursor_barrier_0_1_6_hits_sqrt
#print axioms Wall2N29.dropping_cursor_disjointness_corrupts_evalCell
#print axioms Wall2N29.dropping_growth_guard_corrupts_ivt
#print axioms Wall2N29.freezing_primary_role_corrupts_switch

-- Wall2N29.AdaptiveQuasinormAndCausalDepth (43 public theorems)
#print axioms Wall2N29.lt_of_pow_lt_pow
#print axioms Wall2N29.le_of_pow_le_pow
#print axioms Wall2N29.bottom_up_M_doubling_within_2x
#print axioms Wall2N29.doubling_total_sum_within_2x
#print axioms Wall2N29.per_epoch_adaptive_offset_existence
#print axioms Wall2N29.cross_width_base_assembly_exact
#print axioms Wall2N29.concrete_cross_width_straddle_witness
#print axioms Wall2N29.single_epoch_adaptive_space_bound
#print axioms Wall2N29.adaptive_quasinorm_space_bound
#print axioms Wall2N29.bimodal_burst_sub_sqrt_iff
#print axioms Wall2N29.geometric_splits_constant_factor_two_fifths
#print axioms Wall2N29.zipf_p2_sub_sqrt_to_half
#print axioms Wall2N29.zipf_p32_sub_sqrt_to_quarter
#print axioms Wall2N29.zipf_p65_sub_sqrt_to_five_twenty_sixths
#print axioms Wall2N29.adaptive_ell_two_fifths_beats_n26_at_sixth
#print axioms Wall2N29.interval_disjoint_skips_epoch
#print axioms Wall2N29.fresh_epoch_zero_t2_recursion_is_fresh_guard
#print axioms Wall2N29.four_mul_le_sq_add
#print axioms Wall2N29.cauchy_schwarz_finSum_sq
#print axioms Wall2N29.per_epoch_qe_cauchy_schwarz_stack_bound
#print axioms Wall2N29.regime11a_exponent_balance_caseB
#print axioms Wall2N29.regime11a_sub_sqrt_iff
#print axioms Wall2N29.regime11a_witness_1_5_0_two_fifths
#print axioms Wall2N29.regime11a_witness_1_4_0_five_twelfths
#print axioms Wall2N29.regime11a_witness_1_3_0_four_ninths
#print axioms Wall2N29.regime11a_witness_9_20_0_twentynine_sixtieths
#print axioms Wall2N29.regime11a_witness_1_3_1_12_seventeen_thirtysixths
#print axioms Wall2N29.regime11a_barrier_1_2_0_hits_sqrt
#print axioms Wall2N29.regime11a_barrier_0_1_6_hits_sqrt
#print axioms Wall2N29.regime11a_beats_n26_from_sixth_to_half
#print axioms Wall2N29.boundState_decouples_entry_state
#print axioms Wall2N29.cell_level_swept1_eliminates_block_straddle
#print axioms Wall2N29.depth_rem_guard_prunes_off_trace_recursion
#print axioms Wall2N29.regime11c_boundstate_swept1_swept2_depth_bound
#print axioms Wall2N29.regime11c_exponent_balance
#print axioms Wall2N29.regime11c_sub_sqrt_iff
#print axioms Wall2N29.regime11c_two_sevenths_witness
#print axioms Wall2N29.regime11c_witness_1_12_2_7
#print axioms Wall2N29.regime11c_witness_0_1_6
#print axioms Wall2N29.regime11c_witness_0_9_20
#print axioms Wall2N29.regime11c_1d_disjoint_zones_feasible
#print axioms Wall2N29.regime11c_nonuniform_bound_sub_sqrt_iff
#print axioms Wall2N29.regime11c_beats_williams_and_cubic_record

-- Wall2N29.UnifiedLowerBoundsAndBarriers (40 public theorems)
#print axioms Wall2N29.le_log2_of_two_pow_le
#print axioms Wall2N29.two_pow_ge_succ
#print axioms Wall2N29.polylog_absorbed_by_two_pow
#print axioms Wall2N29.polylog_absorbed_by_power
#print axioms Wall2N29.strict_power_little_o
#print axioms Wall2N29.strict_rational_power_little_o
#print axioms Wall2N29.diagonal_language_separates_enumeration
#print axioms Wall2N29.oddPow2Pair_left_inv
#print axioms Wall2N29.oddPow2Pair_ge_snd
#print axioms Wall2N29.cantor_diagonal_concrete
#print axioms Wall2N29.doubling_cap_eff_exponent_lt_one
#print axioms Wall2N29.simulation_fits_strictly_inside_dspace
#print axioms Wall2N29.dspace_not_subset_time_class
#print axioms Wall2N29.dspace_complete_halting_lower_bound
#print axioms Wall2N29.role_switch_dspace_time_lower_bound
#print axioms Wall2N29.role_switch_dspace_five_halves_sep
#print axioms Wall2N29.role_switch_halting_five_halves_sep
#print axioms Wall2N29.multicursor_dspace_time_lower_bound
#print axioms Wall2N29.multicursor_dspace_five_halves_sep
#print axioms Wall2N29.multicursor_dspace_twentyfive_twelfths_sep
#print axioms Wall2N29.adaptive_bimodal_dspace_twenty_ninths_sep
#print axioms Wall2N29.regime11a_dspace_time_lower_bound
#print axioms Wall2N29.regime11a_dspace_five_halves_sep
#print axioms Wall2N29.regime11a_dspace_twelve_fifths_sep
#print axioms Wall2N29.regime11a_dspace_nine_fourths_sep
#print axioms Wall2N29.regime11a_dspace_sixty_twentyninths_sep
#print axioms Wall2N29.regime11c_dspace_time_lower_bound
#print axioms Wall2N29.regime11c_dspace_seven_halves_sep
#print axioms Wall2N29.regime11c_halting_seven_halves_sep
#print axioms Wall2N29.binary_tree_evalcell_active_leaves_ge_r_plus_1
#print axioms Wall2N29.binary_tree_total_nodes_r_log_r
#print axioms Wall2N29.coarse_superepoch_inner_nesting_cancels
#print axioms Wall2N29.coarse_superepoch_psec_two_thirds_barrier
#print axioms Wall2N29.coarse_superepoch_joint_cc_sqrt_barrier
#print axioms Wall2N29.balanced_eviction_fifth_power_barrier
#print axioms Wall2N29.mixed_t1_t2_coupling_exceeds_t2_depth
#print axioms Wall2N29.mixed_t1_t2_coupling_scales_to_r_reuse_plus_1
#print axioms Wall2N29.swept1_without_boundstate_leaks_H0
#print axioms Wall2N29.n29_unifies_n18_thm3_and_n26
#print axioms Wall2N29.n29_master_frontier_hierarchy_chain
