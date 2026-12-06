import Wall2N20

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N20 Wall2N20 zero-Mathlib Lean 4.35.0
  formalization (87 public theorems across 2 modules).
  Every public theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

-- Module 1: Wall2N20.WormholeReplay (57 public theorems)
#print axioms Wall2N20.allFin_eq_true_iff
#print axioms Wall2N20.finSum_const
#print axioms Wall2N20.finSum_le_finSum
#print axioms Wall2N20.finSum_mul_left
#print axioms Wall2N20.exists_min_fin
#print axioms Wall2N20.exists_le_avg_fin
#print axioms Wall2N20.wxor_assoc
#print axioms Wall2N20.wxor_comm
#print axioms Wall2N20.wxor_self
#print axioms Wall2N20.wxor_zero_left
#print axioms Wall2N20.wxor_zero_right
#print axioms Wall2N20.wxor_cancel_left
#print axioms Wall2N20.hammingWt_zero
#print axioms Wall2N20.hammingWt_le_len
#print axioms Wall2N20.xorSum_all_false
#print axioms Wall2N20.char2_sum_unique_witness
#print axioms Wall2N20.xorSum_two_equal_cancels
#print axioms Wall2N20.exists_good_offset_single_tape
#print axioms Wall2N20.exists_good_offset_k_tapes
#print axioms Wall2N20.time_cap_visit_count_bound
#print axioms Wall2N20.splitTimeCap_all_le_b
#print axioms Wall2N20.splitTimeCap_sum
#print axioms Wall2N20.splitTimeCap_cuts_bound
#print axioms Wall2N20.strictlySortedFrom_mem_bounds
#print axioms Wall2N20.strictlySortedFrom_nodup_pos
#print axioms Wall2N20.strictlySortedFrom_eq_of_mem_iff
#print axioms Wall2N20.lookupSparse_some_of_mem
#print axioms Wall2N20.mem_of_lookupSparse_some
#print axioms Wall2N20.sparseMatchesBlock_iff
#print axioms Wall2N20.extractSparseAux_sorted
#print axioms Wall2N20.extractSparseAux_mem_iff
#print axioms Wall2N20.extractTrueSparse_canon
#print axioms Wall2N20.extractTrueSparse_mem_iff
#print axioms Wall2N20.checkAllListedTouchedAndFinal_iff
#print axioms Wall2N20.sparse_visit_iff_true_trace
#print axioms Wall2N20.char2_sparse_sum_unique_witness
#print axioms Wall2N20.sparse_dummy_entry_causes_mod2_cancellation
#print axioms Wall2N20.lexLt_iff
#print axioms Wall2N20.wormhole_canon_encode_unique
#print axioms Wall2N20.wormhole_canon_encode_exists
#print axioms Wall2N20.WormholeVisitCand.ext
#print axioms Wall2N20.wordEq_eq_true_iff
#print axioms Wall2N20.wormhole_replay_iff_true_trace
#print axioms Wall2N20.char2_wormhole_sum_unique_witness
#print axioms Wall2N20.wormhole_collision_of_close_transports
#print axioms Wall2N20.wormhole_noncanonical_collision_cancels
#print axioms Wall2N20.fin_not_surjective_of_lt
#print axioms Wall2N20.codec_missing_blocks
#print axioms Wall2N20.multiblock_incompressibility
#print axioms Wall2N20.multiblock_decoder_not_surjective
#print axioms Wall2N20.incompressibility_residual_lower_bound
#print axioms Wall2N20.wormhole_balance_identity
#print axioms Wall2N20.wormhole_sub_sqrt_iff
#print axioms Wall2N20.wormhole_witness_rho_0
#print axioms Wall2N20.wormhole_witness_rho_1_3
#print axioms Wall2N20.wormhole_boundary_rho_1_2
#print axioms Wall2N20.wormhole_incompressible_rho_1

-- Module 2: Wall2N20.PhasedEntropicDQC (30 public theorems)
#print axioms Wall2N20.finSum_add
#print axioms Wall2N20.finSum_single_le
#print axioms Wall2N20.finSum_indicator_le
#print axioms Wall2N20.finSum_eq_single
#print axioms Wall2N20.nodup_fin_list_length_le
#print axioms Wall2N20.stepN_some_of_le
#print axioms Wall2N20.entry_only_trajectories_disjoint_and_acyclic
#print axioms Wall2N20.entry_only_trajectory_acyclic
#print axioms Wall2N20.entry_only_trajectories_vertex_disjoint
#print axioms Wall2N20.restoration_free_halting_sum_le
#print axioms Wall2N20.restoration_free_halting_sum_pow2
#print axioms Wall2N20.restoration_free_halting_avg_bound
#print axioms Wall2N20.reentry_breaks_disjointness_counterexample
#print axioms Wall2N20.vecNormSq_basisVec
#print axioms Wall2N20.unitary_rayleigh_bound_preserved
#print axioms Wall2N20.unitary_trajectory_opnorm_conserved
#print axioms Wall2N20.entropic_initial_state_opnorm_bound
#print axioms Wall2N20.projector_trace_le_rank
#print axioms Wall2N20.entropy_creation_ceiling_scaled
#print axioms Wall2N20.entropy_creation_exponential_decay
#print axioms Wall2N20.phased_dqc_bad_weight_independent_of_dscr
#print axioms Wall2N20.phased_dqc_bad_weight_pow2
#print axioms Wall2N20.nonreset_dscr_pays_2_pow_dscr_witness
#print axioms Wall2N20.phased_ideal_telescoping_step
#print axioms Wall2N20.phased_ideal_telescoping_induction
#print axioms Wall2N20.phased_dqc_error_budget_vanishes
#print axioms Wall2N20.phased_space_envelope
#print axioms Wall2N20.phased_dqc_balance_identity
#print axioms Wall2N20.phased_dqc_sub_sqrt_iff
#print axioms Wall2N20.phased_dqc_witness_a_1_5_c_3_5
