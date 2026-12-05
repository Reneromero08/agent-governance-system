import Wall2Part2

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N16 Wall2Part2 zero-Mathlib Lean 4.35.0 formalization.
  Every public theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

-- Module 1: Wall2Part2.CatalyticAmplification
#print axioms Wall2Part2.runProg_congr
#print axioms Wall2Part2.evalDAG_sound_and_restore
#print axioms Wall2Part2.evalDAG_exact_output
#print axioms Wall2Part2.evalDAG_restore_exact
#print axioms Wall2Part2.catBinGate_pre_mutates
#print axioms Wall2Part2.catBinGate_sound
#print axioms Wall2Part2.witnessDAG_root_exact
#print axioms Wall2Part2.catalytic_product_amplification_law
#print axioms Wall2Part2.catalytic_amplification_iff
#print axioms Wall2Part2.direct_regime_beats_half
#print axioms Wall2Part2.legal_block_cannot_beat_half_when_a_ge_half
#print axioms Wall2Part2.witness_a6_c2_blocked
#print axioms Wall2Part2.williams_hyperbola_invariance
#print axioms Wall2Part2.witness_quarter_five_eighths
#print axioms Wall2Part2.witness_zero_nine_tenths
#print axioms Wall2Part2.tensorProd_add_right
#print axioms Wall2Part2.pure_state_catalysis_constant_output
#print axioms Wall2Part2.isIntLinear_map_zero
#print axioms Wall2Part2.isIntLinear_finSum
#print axioms Wall2Part2.finSum_mat_eval
#print axioms Wall2Part2.finSum_basis_coord
#print axioms Wall2Part2.tensorProd_decomp
#print axioms Wall2Part2.pure_state_catalysis_factors
#print axioms Wall2Part2.phaseKickbackMap_linear
#print axioms Wall2Part2.phaseKickbackMap_basis_catalysis

-- Module 2: Wall2Part2.Part1CollapseAndA5Sponge
#print axioms Wall2Part2.pass1Seq_eq_mod_sum
#print axioms Wall2Part2.pass1SeqTrace_eq_parallel
#print axioms Wall2Part2.prefixSumsAux_length
#print axioms Wall2Part2.pass1SeqTrace_length
#print axioms Wall2Part2.pass1SeqTrace_getElem_eq
#print axioms Wall2Part2.Perm5.mul_apply
#print axioms Wall2Part2.Perm5.mul_assoc
#print axioms Wall2Part2.g0_isA5_and_order_5
#print axioms Wall2Part2.g1_isA5_and_order_3
#print axioms Wall2Part2.tauA5_isA5_and_order_2
#print axioms Wall2Part2.listMemBool_iff_mem
#print axioms Wall2Part2.listNodupBool_implies_nodup
#print axioms Wall2Part2.a5List_length
#print axioms Wall2Part2.a5List_nodup
#print axioms Wall2Part2.a5List_all_isA5
#print axioms Wall2Part2.mem_allFin5
#print axioms Wall2Part2.isBijection_mem_allS5
#print axioms Wall2Part2.every_A5_in_a5List
#print axioms Wall2Part2.a5_generated_by_g0_g1
#print axioms Wall2Part2.invTau_involutive
#print axioms Wall2Part2.invTau_fixed_point_free
#print axioms Wall2Part2.pi_invTau
#print axioms Wall2Part2.invTau_mem_a5List
#print axioms Wall2Part2.involution_exact_balance
#print axioms Wall2Part2.pi_balanced_30_30_via_involution
#print axioms Wall2Part2.spongePass1InvAux_spongePass1Aux
#print axioms Wall2Part2.spongePass1Aux_spongePass1InvAux
#print axioms Wall2Part2.spongePass1Aux_length
#print axioms Wall2Part2.spongePass1InvAux_length
#print axioms Wall2Part2.spongePass2InvFwdAux_spongePass2FwdAux
#print axioms Wall2Part2.spongePass2FwdAux_spongePass2InvFwdAux
#print axioms Wall2Part2.spongePass2FwdAux_length
#print axioms Wall2Part2.spongePass2InvFwdAux_length
#print axioms Wall2Part2.phiS5Inv_phiS5
#print axioms Wall2Part2.phiS5_phiS5Inv
#print axioms Wall2Part2.phiS5_length
#print axioms Wall2Part2.phiS5Inv_length
#print axioms Wall2Part2.phiS5_bijective
#print axioms Wall2Part2.rotl_length
#print axioms Wall2Part2.rotr_length
#print axioms Wall2Part2.rotr_rotl
#print axioms Wall2Part2.rotl_rotr
#print axioms Wall2Part2.rotl_bijective
#print axioms Wall2Part2.xorList_length
#print axioms Wall2Part2.xorList_self_right
#print axioms Wall2Part2.xorList_comm
#print axioms Wall2Part2.coupledStep_preserves_length
#print axioms Wall2Part2.coupledStepInv_preserves_length
#print axioms Wall2Part2.coupledStepInv_coupledStep
#print axioms Wall2Part2.coupledStep_coupledStepInv
#print axioms Wall2Part2.latin_square_row_bijective
#print axioms Wall2Part2.cube_balance_three_way
#print axioms Wall2Part2.line139_primary_collapse
#print axioms Wall2Part2.line139_balanced_fallback_collapse
#print axioms Wall2Part2.cube_balance_sharpness
#print axioms Wall2Part2.cube_balance_unique_optimum
