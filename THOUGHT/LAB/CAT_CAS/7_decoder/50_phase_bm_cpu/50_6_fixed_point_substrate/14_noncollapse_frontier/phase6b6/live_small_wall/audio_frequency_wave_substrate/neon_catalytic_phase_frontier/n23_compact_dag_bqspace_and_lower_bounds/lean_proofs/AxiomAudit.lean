import Wall2N23

/-!
  AxiomAudit.lean

  Prints the exact kernel axiom dependencies of EVERY public theorem in Stage N23
  (60 public theorems in `Wall2N23.CompactDagAndBQSpace` and 40 public theorems
   in `Wall2N23.MultitapeTimeLowerBounds`, 100 public theorems total).
  Only standard Lean kernel axioms (`propext`, `Quot.sound`, `Classical.choice`)
  or zero axioms are permitted; zero `sorryAx`, zero `Lean.ofReduceBool`, zero
  custom axioms.
-/

-- Wall2N23.CompactDagAndBQSpace (60 public theorems)
#print axioms Wall2N23.two_pow_lt_two_pow
#print axioms Wall2N23.le_of_two_pow_le
#print axioms Wall2N23.le_log2_of_two_pow_le
#print axioms Wall2N23.log2_two_pow
#print axioms Wall2N23.log2_lt_self
#print axioms Wall2N23.fin_inj_card_le
#print axioms Wall2N23.fin_surj_card_le
#print axioms Wall2N23.xorTree_zeroInput
#print axioms Wall2N23.xorTree_flipAt
#print axioms Wall2N23.treeeval_xor_flip_sensitive
#print axioms Wall2N23.treeeval_xor_flip_sensitive_bool
#print axioms Wall2N23.bp_run_invariant_of_unaddressed
#print axioms Wall2N23.treeeval_bp_addr_surjective
#print axioms Wall2N23.treeeval_bp_space_ge_h
#print axioms Wall2N23.compact_dag_address_separation
#print axioms Wall2N23.diagonal_collapse_degree_pow
#print axioms Wall2N23.diagonal_collapse_field_bits_ge_mk
#print axioms Wall2N23.four_mul_le_add_sq
#print axioms Wall2N23.hpr_williams_free_space_ge_2sqrt
#print axioms Wall2N23.gkr_layer_collapse_space_invariance
#print axioms Wall2N23.finSumInt_zero
#print axioms Wall2N23.finSumInt_add
#print axioms Wall2N23.finSumInt_sub
#print axioms Wall2N23.finSumInt_mul_left
#print axioms Wall2N23.finSumInt_mul_right
#print axioms Wall2N23.finSumInt_const
#print axioms Wall2N23.finSumInt_nonneg
#print axioms Wall2N23.finSumInt_le_finSumInt
#print axioms Wall2N23.finSumInt_swap
#print axioms Wall2N23.matMul_matId_left
#print axioms Wall2N23.matMul_matId_right
#print axioms Wall2N23.matMul_assoc
#print axioms Wall2N23.matMul_add_left
#print axioms Wall2N23.matMul_add_right
#print axioms Wall2N23.matMul_sub_left
#print axioms Wall2N23.matMul_sub_right
#print axioms Wall2N23.matPow_comm_mul
#print axioms Wall2N23.matMul_zero_right
#print axioms Wall2N23.matMul_zero_left
#print axioms Wall2N23.matMul_sub_id_neumann_right
#print axioms Wall2N23.matMul_sub_id_neumann_left
#print axioms Wall2N23.nilpotent_neumann_inverse
#print axioms Wall2N23.matVec_matId
#print axioms Wall2N23.matVec_matMul
#print axioms Wall2N23.matVec_matSub
#print axioms Wall2N23.matVec_matAdd
#print axioms Wall2N23.matVec_sumPowers
#print axioms Wall2N23.vecNormSq_nonneg
#print axioms Wall2N23.finSumInt_cauchy_schwarz
#print axioms Wall2N23.finSum_cauchy_schwarz_vec
#print axioms Wall2N23.matPow_contractive
#print axioms Wall2N23.nilpotent_inverse_l2_norm_le_m
#print axioms Wall2N23.nilpotent_I_minus_M_l2_le_2
#print axioms Wall2N23.nilpotent_kappa_l2_le_2m
#print axioms Wall2N23.radixDecomp_injective
#print axioms Wall2N23.nonlinear_cutwidth_injective_dim_ge
#print axioms Wall2N23.span_program_depth_unrolling_wall
#print axioms Wall2N23.grover_qae_zero_space_reduction
#print axioms Wall2N23.shift_chain_4_nilpotent
#print axioms Wall2N23.nonlinear_cut_w2_b2_dim_16

-- Wall2N23.MultitapeTimeLowerBounds (40 public theorems)
#print axioms Wall2N23.two_pow_ge_succ
#print axioms Wall2N23.polylog_absorbed_by_two_pow
#print axioms Wall2N23.polylog_absorbed_by_power
#print axioms Wall2N23.strict_power_little_o
#print axioms Wall2N23.strict_rational_power_little_o
#print axioms Wall2N23.diagonal_language_separates_enumeration
#print axioms Wall2N23.oddPow2Pair_left_inv
#print axioms Wall2N23.oddPow2Pair_ge_snd
#print axioms Wall2N23.cantor_diagonal_concrete
#print axioms Wall2N23.doubling_cap_eff_exponent_lt_one
#print axioms Wall2N23.lt_of_pow_lt_pow
#print axioms Wall2N23.simulation_fits_strictly_inside_dspace
#print axioms Wall2N23.dspace_not_subset_time_class
#print axioms Wall2N23.dspace_complete_halting_lower_bound
#print axioms Wall2N23.sub_sqrt_sim_yields_superquadratic_lb
#print axioms Wall2N23.midpoint_superquadratic_exponent_exists
#print axioms Wall2N23.n18_thm1_low_beta_regime
#print axioms Wall2N23.n18_beta35_five_halves
#print axioms Wall2N23.n18_thm1_mid_beta_regime
#print axioms Wall2N23.n18_beta23_nine_quarters
#print axioms Wall2N23.n18_beta710_fifteen_sevenths
#print axioms Wall2N23.n18_thm2_comm_regime
#print axioms Wall2N23.n18_gammac13_thirteen_sixths
#print axioms Wall2N23.n18_thm3_write_sparse_regime
#print axioms Wall2N23.n18_alpha15_twentyfive_twelfths
#print axioms Wall2N23.n19_chunk_rf_regime
#print axioms Wall2N23.n19_beta23_eta0_cubic_lower_bound
#print axioms Wall2N23.n19_beta12_eta110_thirty_elevenths
#print axioms Wall2N23.n19_beta45_eta110_twenty_ninths
#print axioms Wall2N23.n20_n22_residual_regime
#print axioms Wall2N23.n20_n22_rho0_five_halves
#print axioms Wall2N23.n20_n22_rho13_thirteen_sixths
#print axioms Wall2N23.n23_lower_bound_hierarchy_chain
#print axioms Wall2N23.barrier_boundary_equals_two
#print axioms Wall2N23.exponent_ge_inv_gamma_fails_sublinear
#print axioms Wall2N23.n18_beta34_hits_barrier
#print axioms Wall2N23.n18_alpha14_hits_barrier
#print axioms Wall2N23.n20_n22_rho12_hits_barrier
#print axioms Wall2N23.n19_boundary_hits_barrier
#print axioms Wall2N23.n19_cubic_regime_dspace_separation
