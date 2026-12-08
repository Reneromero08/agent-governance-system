import Wall2N26

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N26
  (43 public theorems in `Wall2N26.ReversalCutReplay` and 43 public theorems
   in `Wall2N26.AsymmetricReversalBounds`, 86 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N26.ReversalCutReplay (43 public theorems)
#print axioms Wall2N26.finSum_zero
#print axioms Wall2N26.finSum_add
#print axioms Wall2N26.finSum_const
#print axioms Wall2N26.finSum_mul_left
#print axioms Wall2N26.finSum_le_finSum
#print axioms Wall2N26.finSum_swap
#print axioms Wall2N26.finSum_eq_single
#print axioms Wall2N26.argminFin_le_avg
#print axioms Wall2N26.exists_fin_le_avg
#print axioms Wall2N26.finSum_stepCrosses_succ_le_one
#print axioms Wall2N26.finSum_stepCrosses_pred_le_one
#print axioms Wall2N26.finSum_stepCrosses_zero
#print axioms Wall2N26.finSum_trajCrossings_le_moves
#print axioms Wall2N26.finSum_div_le_div_finSum
#print axioms Wall2N26.global_offset_averaging_with_r_cuts
#print axioms Wall2N26.bottom_up_budget_sum_bound
#print axioms Wall2N26.concrete_global_offset_r_cuts_witness
#print axioms Wall2N26.allFin_eq_true_iff
#print axioms Wall2N26.allFin_true
#print axioms Wall2N26.anyFin_eq_true_iff
#print axioms Wall2N26.dir_reset_epoch_count_le_r_plus_1
#print axioms Wall2N26.mono_trace_dirLe_of_le
#print axioms Wall2N26.monotonic_written_cells_no_revisit
#print axioms Wall2N26.monotonic_step_fresh_cell
#print axioms Wall2N26.evalCell_closed_interval_exact
#print axioms Wall2N26.pos_end_outside_written_interval_when_fresh_step
#print axioms Wall2N26.evalCell_last_visit_discrete_ivt
#print axioms Wall2N26.stationary_span_cur_sym_exact
#print axioms Wall2N26.concrete_cross_tape_boundary_pos_last_witness
#print axioms Wall2N26.concrete_stationary_and_1step_epoch_witness
#print axioms Wall2N26.updateFin_same
#print axioms Wall2N26.updateFin_other
#print axioms Wall2N26.asymInRangeCtrl_sel1
#print axioms Wall2N26.asymRefRun_length
#print axioms Wall2N26.asymLastCtrl_append_singleton
#print axioms Wall2N26.asymGuardValidY_append_singleton
#print axioms Wall2N26.asym_rev_replay_iff_true_trace
#print axioms Wall2N26.asym_rev_replay_buffers_exact
#print axioms Wall2N26.char2_sum_unique_witness
#print axioms Wall2N26.asym_rev_char2_sum_unique_witness
#print axioms Wall2N26.epoch_stack_strictly_decreasing_e
#print axioms Wall2N26.nested_epoch_stack_depth_le_r_plus_1
#print axioms Wall2N26.nonmonotonic_t2_stale_read_corrupts

-- Wall2N26.AsymmetricReversalBounds (43 public theorems)
#print axioms Wall2N26.uniform_b_nonuniform_Te_space_bound
#print axioms Wall2N26.uniform_b_nonuniform_Te_from_trajectories
#print axioms Wall2N26.asym_rev_exponent_balance
#print axioms Wall2N26.chen_yap_all_tapes_rev_space_bound
#print axioms Wall2N26.chen_yap_vs_asym_rev_honest_comparison
#print axioms Wall2N26.asym_rev_sub_sqrt_iff
#print axioms Wall2N26.asym_rev_beats_williams_of_eta_lt_sixth
#print axioms Wall2N26.eta_0_two_fifths
#print axioms Wall2N26.eta_1_20_fortythree_hundredths
#print axioms Wall2N26.eta_1_12_nine_twentieths
#print axioms Wall2N26.eta_1_10_twentythree_fiftieths
#print axioms Wall2N26.eta_1_8_nineteen_fortieths
#print axioms Wall2N26.eta_1_6_hits_williams_barrier
#print axioms Wall2N26.n26_strictly_separates_from_n18_at_full_speed
#print axioms Wall2N26.n26_lower_bound_hierarchy_chain
#print axioms Wall2N26.lt_of_pow_lt_pow
#print axioms Wall2N26.le_of_pow_le_pow
#print axioms Wall2N26.single_epoch_cube_lower_bound
#print axioms Wall2N26.single_epoch_fifth_power_lower_bound
#print axioms Wall2N26.balanced_nested_lemma3_fifth_power_wall
#print axioms Wall2N26.nested_lemma3_eta_sixth_barrier
#print axioms Wall2N26.unbalanced_split_beats_balanced_lower_bound
#print axioms Wall2N26.le_log2_of_two_pow_le
#print axioms Wall2N26.two_pow_ge_succ
#print axioms Wall2N26.polylog_absorbed_by_two_pow
#print axioms Wall2N26.polylog_absorbed_by_power
#print axioms Wall2N26.strict_power_little_o
#print axioms Wall2N26.strict_rational_power_little_o
#print axioms Wall2N26.diagonal_language_separates_enumeration
#print axioms Wall2N26.oddPow2Pair_left_inv
#print axioms Wall2N26.oddPow2Pair_ge_snd
#print axioms Wall2N26.cantor_diagonal_concrete
#print axioms Wall2N26.doubling_cap_eff_exponent_lt_one
#print axioms Wall2N26.simulation_fits_strictly_inside_dspace
#print axioms Wall2N26.dspace_not_subset_time_class
#print axioms Wall2N26.dspace_complete_halting_lower_bound
#print axioms Wall2N26.asym_rev_dspace_time_lower_bound
#print axioms Wall2N26.asym_rev_halting_lower_bound
#print axioms Wall2N26.asym_rev_eta0_dspace_five_halves_sep
#print axioms Wall2N26.asym_rev_eta112_dspace_twenty_ninths_sep
#print axioms Wall2N26.asym_rev_eta110_dspace_fifty_twentythirds_sep
#print axioms Wall2N26.asym_rev_eta18_dspace_forty_nineteenths_sep
#print axioms Wall2N26.asym_rev_super_inverse_fails_sublinear
