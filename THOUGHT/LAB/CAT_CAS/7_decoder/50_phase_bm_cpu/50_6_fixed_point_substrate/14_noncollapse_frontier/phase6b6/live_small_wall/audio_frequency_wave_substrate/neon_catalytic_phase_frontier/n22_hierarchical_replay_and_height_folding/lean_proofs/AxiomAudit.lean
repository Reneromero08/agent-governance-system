import Wall2N22

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N22
  (`Wall2N22.HierarchicalReplay` and `Wall2N22.HeightFoldingAndReset`).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N22.HierarchicalReplay (46 public theorems)
#print axioms Wall2N22.finSum_add
#print axioms Wall2N22.finSum_le_finSum
#print axioms Wall2N22.finSum_const
#print axioms Wall2N22.finSum_mul_left
#print axioms Wall2N22.finSum_mul_right
#print axioms Wall2N22.finSum_swap
#print axioms Wall2N22.finSum_eq_zero_iff
#print axioms Wall2N22.finXor_all_false
#print axioms Wall2N22.finXor_eq_single
#print axioms Wall2N22.multilevel_factored_replay_cubic_wall
#print axioms Wall2N22.multilevel_depth_D_invariance
#print axioms Wall2N22.multilevel_cubic_wall_tight_witness
#print axioms Wall2N22.multilevel_cubic_wall_beta_three_quarters
#print axioms Wall2N22.heavy_light_theta2_cubic_wall
#print axioms Wall2N22.heavy_light_theta_ge3_leaves_revisits
#print axioms Wall2N22.drev_phase_equals_n19_rescaled
#print axioms Wall2N22.bvXor_comm
#print axioms Wall2N22.bvXor_assoc
#print axioms Wall2N22.bvXor_self
#print axioms Wall2N22.bvXor_zero_left
#print axioms Wall2N22.bvXor_zero_right
#print axioms Wall2N22.bvXor_cancel_left
#print axioms Wall2N22.bvXor_eq_zero_iff
#print axioms Wall2N22.hammingWeight_zero
#print axioms Wall2N22.hammingWeight_eq_zero_iff
#print axioms Wall2N22.hammingWeight_bvXor_comm
#print axioms Wall2N22.hammingWeight_bvXor_le
#print axioms Wall2N22.GF2LinearCode.encode_zero
#print axioms Wall2N22.GF2LinearCode.codeword_dist_ge
#print axioms Wall2N22.GF2LinearCode.encode_injective
#print axioms Wall2N22.linear_code_unique_decoding_radius
#print axioms Wall2N22.linear_code_replay_iff_true_trace
#print axioms Wall2N22.char2_linear_code_sum_unique_witness
#print axioms Wall2N22.hamming74_linear
#print axioms Wall2N22.hamming74_min_dist
#print axioms Wall2N22.hamming74_unique_decoding_u1
#print axioms Wall2N22.hamming74_fin16_min_dist
#print axioms Wall2N22.hamming74_fin16_linear
#print axioms Wall2N22.hamming74_perfect_covering_128
#print axioms Wall2N22.parity42_linear
#print axioms Wall2N22.parity42_min_dist
#print axioms Wall2N22.linear_code_dmin2_collision_cancels
#print axioms Wall2N22.linear_code_replay_sub_sqrt_iff
#print axioms Wall2N22.linear_code_exponent_rho_zero
#print axioms Wall2N22.linear_code_exponent_rho_one_third
#print axioms Wall2N22.linear_code_exponent_rho_one_half

-- Wall2N22.HeightFoldingAndReset (30 public theorems)
#print axioms Wall2N22.gAdd_zero_left
#print axioms Wall2N22.gAdd_zero_right
#print axioms Wall2N22.finSumG_zero
#print axioms Wall2N22.finSumG_all_zero
#print axioms Wall2N22.finSumG_eq_single
#print axioms Wall2N22.finSumG_const_one
#print axioms Wall2N22.finSumInt_sub
#print axioms Wall2N22.natAbs_finSumInt_le
#print axioms Wall2N22.swapped_dscr_preserves_opnorm_bound
#print axioms Wall2N22.entangled_dscr_swap_reset_blowup
#print axioms Wall2N22.active_reset_trap_dscr2_c3_witness
#print axioms Wall2N22.unentangled_mixed_dscr_reset_blowup
#print axioms Wall2N22.active_dscr_reset_noop_on_ideal
#print axioms Wall2N22.active_dscr_reset_preserves_ideal_opnorm
#print axioms Wall2N22.active_dscr_reset_erases_bad_dscr_leakage
#print axioms Wall2N22.active_dscr_reset_idempotent
#print axioms Wall2N22.active_dscr_reset_diag_l1_contraction
#print axioms Wall2N22.active_dscr_reset_stabilizes_telescoping
#print axioms Wall2N22.iterDeg_eq_pow
#print axioms Wall2N22.pow_mono_base
#print axioms Wall2N22.iter_degree_ge_pow2
#print axioms Wall2N22.barrington_depth_blowup
#print axioms Wall2N22.savitch_cutwidth_obstruction
#print axioms Wall2N22.dag_eval_balance_identity
#print axioms Wall2N22.dag_eval_master_sub_sqrt_iff
#print axioms Wall2N22.dag_eval_dual_sub_sqrt_iff
#print axioms Wall2N22.cook_mertz_on_hyperbola
#print axioms Wall2N22.savitch_on_hyperbola
#print axioms Wall2N22.sublinear_height_breaks_wall2
#print axioms Wall2N22.hybrid_height_width_breaks_wall2
