import Wall2N17

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N17 Wall2N17 zero-Mathlib Lean 4.35.0 formalization.
  Every public theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

-- Module 1: Wall2N17.QuantumCatalyticAmplification
#print axioms Wall2N17.isRLinear_map_zero
#print axioms Wall2N17.isRLinear_finSum
#print axioms Wall2N17.finSum_state_eval
#print axioms Wall2N17.finSum_basis_entry
#print axioms Wall2N17.prodState_decomp
#print axioms Wall2N17.applyCNOT_linear
#print axioms Wall2N17.applyCNOT_involutive
#print axioms Wall2N17.applyCNOT_basis
#print axioms Wall2N17.smulState_smul
#print axioms Wall2N17.smulState_one
#print axioms Wall2N17.bennett_phase_cancellation_general
#print axioms Wall2N17.phaseCatalyticU_linear
#print axioms Wall2N17.phaseCatalyticUDag_linear
#print axioms Wall2N17.bennettWrap_linear
#print axioms Wall2N17.phaseCatalyticUDag_comp_U
#print axioms Wall2N17.phaseCatalyticU_comp_UDag
#print axioms Wall2N17.phaseCatalyticU_on_basis
#print axioms Wall2N17.phaseCatalyticUDag_on_basis
#print axioms Wall2N17.bennettWrap_exact
#print axioms Wall2N17.bennettWrap_zero
#print axioms Wall2N17.raw_U_decoheres_superposition
#print axioms Wall2N17.bennett_reconciles_with_n16_factorization
#print axioms Wall2N17.embedW_zero
#print axioms Wall2N17.embedW_prod
#print axioms Wall2N17.liftPhaseCat_prod
#print axioms Wall2N17.liftOnW1_prod
#print axioms Wall2N17.liftOnW2_prod
#print axioms Wall2N17.liftOnOut_bennett_prod
#print axioms Wall2N17.evalQNodeFull_zero
#print axioms Wall2N17.evalQDAG_exact_and_phase_free
#print axioms Wall2N17.evalQDAG_garbage_zero
#print axioms Wall2N17.witnessQDAG_depth3_exact
#print axioms Wall2N17.bqcspace_call_bound_exponent
#print axioms Wall2N17.bqcspace_error_budget_sufficient
#print axioms Wall2N17.bqcspace_amplification_budget_invariance
#print axioms Wall2N17.qcspace_amplification_iff
#print axioms Wall2N17.qcspace_williams_hyperbola_locked
#print axioms Wall2N17.qcspace_witness_quarter_five_eighths
#print axioms Wall2N17.qcspace_witness_zero_nine_tenths

-- Module 2: Wall2N17.ClassicalAndQuantumObstructions
#print axioms Wall2N17.finSumNat_zero
#print axioms Wall2N17.finSumNat_add
#print axioms Wall2N17.finSumNat_indicator_aux
#print axioms Wall2N17.finSumNat_indicator
#print axioms Wall2N17.sum_fiberCount_eq
#print axioms Wall2N17.finSumNat_lt_of_all_lt
#print axioms Wall2N17.exists_fin_ge_avg
#print axioms Wall2N17.syndrome_pigeonhole_lower_bound
#print axioms Wall2N17.countPred_mod8_mul
#print axioms Wall2N17.syndrome_pigeonhole_witness_8_3
#print axioms Wall2N17.beaver_layer1_int
#print axioms Wall2N17.beaver_layer2_int
#print axioms Wall2N17.beaver_layer2_cross_term_witness_int
#print axioms Wall2N17.beaver_layer1_f2
#print axioms Wall2N17.beaver_layer2_f2
#print axioms Wall2N17.beaver_layer2_cross_term_witness_f2
#print axioms Wall2N17.mat2Mul_assoc
#print axioms Wall2N17.mat2Mul_id_left
#print axioms Wall2N17.mat2Mul_id_right
#print axioms Wall2N17.mat2Mul_add_left
#print axioms Wall2N17.mat2Mul_add_right
#print axioms Wall2N17.mat2Add_assoc
#print axioms Wall2N17.ut2_mul_inv
#print axioms Wall2N17.ut2Inv_mul
#print axioms Wall2N17.affine_conjugate_eq_additive
#print axioms Wall2N17.affine_conjugate_mul_cross_terms
#print axioms Wall2N17.ut2_conjugate_eq_additive
#print axioms Wall2N17.ut2_conjugate_mul_cross_terms
#print axioms Wall2N17.ut2_cross_term_nonvanishing_witness
#print axioms Wall2N17.cube_balance_config_width_power_law
#print axioms Wall2N17.cube_balance_config_width_exceeds_sqrt
#print axioms Wall2N17.nat_log2_two_pow
#print axioms Wall2N17.qsvt_fk_hilbert_dim_and_config_wall
#print axioms Wall2N17.qsvt_fk_witness_r2395
