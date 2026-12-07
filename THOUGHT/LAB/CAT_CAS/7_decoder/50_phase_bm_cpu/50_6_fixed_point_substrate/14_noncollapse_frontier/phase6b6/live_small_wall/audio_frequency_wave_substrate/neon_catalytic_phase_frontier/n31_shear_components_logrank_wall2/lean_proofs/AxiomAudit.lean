import Wall2N31

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N31
  (48 public theorems in `Wall2N31.CoordinateShearStraddle`,
   57 public theorems in `Wall2N31.BipartiteComponentsAndLogRank`, and
   43 public theorems in `Wall2N31.UnifiedFrontierAndLowerBounds`,
   148 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N31.CoordinateShearStraddle (48 public theorems)
#print axioms Wall2N31.finSum_zero
#print axioms Wall2N31.finSum_add
#print axioms Wall2N31.finSum_const
#print axioms Wall2N31.finSum_mul_left
#print axioms Wall2N31.finSum_le_finSum
#print axioms Wall2N31.finSum_swap
#print axioms Wall2N31.finSum_eq_single
#print axioms Wall2N31.argminFin_le_avg
#print axioms Wall2N31.exists_fin_le_avg
#print axioms Wall2N31.finSum_stepCrosses_succ_le_one
#print axioms Wall2N31.finSum_stepCrosses_pred_le_one
#print axioms Wall2N31.finSum_stepCrosses_zero
#print axioms Wall2N31.finSum_trajCrossings_le_moves
#print axioms Wall2N31.finSum_two_tape_crossings_le_two_T
#print axioms Wall2N31.pairCell_left_inv
#print axioms Wall2N31.pairCell_right_inv
#print axioms Wall2N31.pairCell_injective_of_sq_one
#print axioms Wall2N31.pairCell_bijective_of_sq_one
#print axioms Wall2N31.pairCell_lockstep_and_antilockstep_sq_one
#print axioms Wall2N31.pairCell_unit_step_preserved
#print axioms Wall2N31.non_disjoint_multi_offset_aliases_tape2
#print axioms Wall2N31.straddleInd_symm
#print axioms Wall2N31.finSum_straddleInd_eq_min
#print axioms Wall2N31.finSum_straddle_eq_sum_min
#print axioms Wall2N31.finSum_straddle_le_W_mul_T
#print axioms Wall2N31.straddleCount_zero_of_W_zero
#print axioms Wall2N31.exists_offset_joint_crossings_and_straddles
#print axioms Wall2N31.exists_offset_joint_shear_trajectory
#print axioms Wall2N31.concrete_joint_shear_offset_witness
#print axioms Wall2N31.straddle_cut_decouples_blocks_V_eq_1
#print axioms Wall2N31.shear_straddle_replay_iff_true_trace
#print axioms Wall2N31.shear_straddle_char2_sum_unique_witness
#print axioms Wall2N31.cross_phase_tape2_overlap_le_two
#print axioms Wall2N31.dropping_straddle_cuts_chains_blocks_or_corrupts
#print axioms Wall2N31.dropping_cross_phase_realignment_corrupts
#print axioms Wall2N31.shear_space_exponent_balance
#print axioms Wall2N31.shear_open_triangle_sub_sqrt_iff
#print axioms Wall2N31.shear_q_feasibility
#print axioms Wall2N31.shear_witness_0_0_two_fifths
#print axioms Wall2N31.shear_witness_1_12_0_thirteen_thirtieths
#print axioms Wall2N31.shear_witness_1_5_0_twelve_twentyfifths
#print axioms Wall2N31.shear_witness_1_10_1_12_fortynine_hundredths
#print axioms Wall2N31.shear_barrier_1_4_0_hits_sqrt
#print axioms Wall2N31.shear_barrier_0_1_6_hits_sqrt
#print axioms Wall2N31.shear_depth_rem_guard_prunes_off_trace
#print axioms Wall2N31.shear_causal_decomp_space_bound
#print axioms Wall2N31.shear_causal_decomp_sub_sqrt_iff
#print axioms Wall2N31.shear_causal_decomp_two_sevenths_witness

-- Wall2N31.BipartiteComponentsAndLogRank (57 public theorems)
#print axioms Wall2N31.lt_of_pow_lt_pow
#print axioms Wall2N31.le_of_pow_le_pow
#print axioms Wall2N31.four_mul_le_sq_add
#print axioms Wall2N31.finSum_le_mul_of_le
#print axioms Wall2N31.vchild_diagonal_top_degree_separation
#print axioms Wall2N31.polyMul_vanishes_above
#print axioms Wall2N31.polyMul_top_coeff
#print axioms Wall2N31.polyProd_diagonal_top_coeff_exact
#print axioms Wall2N31.vchild_diagonal_degree_and_regs
#print axioms Wall2N31.bipartite_component_exponent_balance
#print axioms Wall2N31.bipartite_component_sub_sqrt_iff
#print axioms Wall2N31.bipartite_witness_0_two_fifths
#print axioms Wall2N31.bipartite_witness_1_8_eight_nineteenths
#print axioms Wall2N31.bipartite_witness_1_4_four_ninths
#print axioms Wall2N31.bipartite_witness_1_3_six_thirteenths
#print axioms Wall2N31.bipartite_witness_2_5_ten_twentyfirsts
#print axioms Wall2N31.bipartite_barrier_1_2_hits_sqrt
#print axioms Wall2N31.truncating_k22_component_corrupts
#print axioms Wall2N31.field_order_le_vchild_degree_aliases
#print axioms Wall2N31.k_sqrtL_asymmetric_amgm_regime1
#print axioms Wall2N31.k_sqrtL_asymmetric_amgm_regime2
#print axioms Wall2N31.k_sqrtL_asymmetric_amgm_wall
#print axioms Wall2N31.k_mm_konig_min_vertex_cut_eq_m
#print axioms Wall2N31.cell_hilbert_traps_b_sq_steps
#print axioms Wall2N31.xorSum_false
#print axioms Wall2N31.xorSum_xor
#print axioms Wall2N31.xorSum_and_left
#print axioms Wall2N31.xorSum_and_right
#print axioms Wall2N31.xorSum_swap
#print axioms Wall2N31.xorSum_eq_single
#print axioms Wall2N31.boolProd_eq_true_iff
#print axioms Wall2N31.countTuples_eq_pow
#print axioms Wall2N31.char2_eq_indicator_product_exact
#print axioms Wall2N31.char2_indicator_augmented_sum_eq_one
#print axioms Wall2N31.char2_indicator_extracts_payload
#print axioms Wall2N31.ip_b_gf2_rank_le_b
#print axioms Wall2N31.ip4_max_mono1_rect_area_le_8
#print axioms Wall2N31.ip_4_combinatorial_width3_fails_while_rank4_exact
#print axioms Wall2N31.truncating_rank_loop_corrupts_ip4
#print axioms Wall2N31.oneway_k2_rank_le_b_sq_plus_b
#print axioms Wall2N31.char2_twoway_branch_identity
#print axioms Wall2N31.twoway_k2_rank_le_two_b_sq_plus_b
#print axioms Wall2N31.k2_feedback_sharp_bounds_b8
#print axioms Wall2N31.gf2_logrank_exponent_balance
#print axioms Wall2N31.gf2_logrank_sub_sqrt_iff
#print axioms Wall2N31.gf2_logrank_witness_0_two_fifths
#print axioms Wall2N31.gf2_logrank_witness_1_8_eight_nineteenths
#print axioms Wall2N31.gf2_logrank_witness_1_4_four_ninths
#print axioms Wall2N31.gf2_logrank_witness_1_3_six_thirteenths
#print axioms Wall2N31.gf2_logrank_witness_2_5_ten_twentyfirsts
#print axioms Wall2N31.gf2_logrank_barrier_1_2_hits_sqrt
#print axioms Wall2N31.gf2_invertible_rank_ge_n
#print axioms Wall2N31.disj4_full_gf2_rank_16
#print axioms Wall2N31.disj4_rank_ge_16
#print axioms Wall2N31.ripple_carry_submatrix_invertible
#print axioms Wall2N31.ripple_carry_rank_2_pow_tau_minus_1
#print axioms Wall2N31.gf2_rank_incomparable_to_rand_cc

-- Wall2N31.UnifiedFrontierAndLowerBounds (43 public theorems)
#print axioms Wall2N31.le_log2_of_two_pow_le
#print axioms Wall2N31.two_pow_ge_succ
#print axioms Wall2N31.polylog_absorbed_by_two_pow
#print axioms Wall2N31.polylog_absorbed_by_power
#print axioms Wall2N31.strict_power_little_o
#print axioms Wall2N31.strict_rational_power_little_o
#print axioms Wall2N31.diagonal_language_separates_enumeration
#print axioms Wall2N31.oddPow2Pair_left_inv
#print axioms Wall2N31.oddPow2Pair_ge_snd
#print axioms Wall2N31.cantor_diagonal_concrete
#print axioms Wall2N31.doubling_cap_eff_exponent_lt_one
#print axioms Wall2N31.simulation_fits_strictly_inside_dspace
#print axioms Wall2N31.dspace_not_subset_time_class
#print axioms Wall2N31.dspace_complete_halting_lower_bound
#print axioms Wall2N31.shear_dspace_time_lower_bound
#print axioms Wall2N31.shear_dspace_five_halves_sep
#print axioms Wall2N31.shear_halting_five_halves_sep
#print axioms Wall2N31.shear_dspace_thirty_thirteenths_sep
#print axioms Wall2N31.shear_dspace_twentyfive_twelfths_sep
#print axioms Wall2N31.shear_dspace_hundred_fortyninths_sep
#print axioms Wall2N31.shear_causal_decomp_dspace_time_lower_bound
#print axioms Wall2N31.shear_causal_decomp_dspace_seven_halves_sep
#print axioms Wall2N31.shear_causal_decomp_halting_seven_halves_sep
#print axioms Wall2N31.bipartite_dspace_time_lower_bound
#print axioms Wall2N31.bipartite_dspace_five_halves_sep
#print axioms Wall2N31.bipartite_dspace_nineteen_eighths_sep
#print axioms Wall2N31.bipartite_dspace_nine_fourths_sep
#print axioms Wall2N31.bipartite_dspace_thirteen_sixths_sep
#print axioms Wall2N31.bipartite_dspace_twentyone_tenths_sep
#print axioms Wall2N31.bipartite_halting_five_halves_sep
#print axioms Wall2N31.gf2_logrank_dspace_time_lower_bound
#print axioms Wall2N31.gf2_logrank_dspace_five_halves_sep
#print axioms Wall2N31.gf2_logrank_halting_five_halves_sep
#print axioms Wall2N31.gf2_logrank_dspace_nineteen_eighths_sep
#print axioms Wall2N31.gf2_logrank_dspace_nine_fourths_sep
#print axioms Wall2N31.gf2_logrank_dspace_thirteen_sixths_sep
#print axioms Wall2N31.gf2_logrank_dspace_twentyone_tenths_sep
#print axioms Wall2N31.n31_gf2_logrank_breaks_n18_gamma1_barrier
#print axioms Wall2N31.n31_shear_breaks_all_five_n29_axes
#print axioms Wall2N31.n31_bipartite_breaks_comoving_barrier
#print axioms Wall2N31.n31_remaining_wall2_fortress_characterization
#print axioms Wall2N31.n31_master_eight_family_hierarchy_chain
#print axioms Wall2N31.n31_master_space_exponent_chain
