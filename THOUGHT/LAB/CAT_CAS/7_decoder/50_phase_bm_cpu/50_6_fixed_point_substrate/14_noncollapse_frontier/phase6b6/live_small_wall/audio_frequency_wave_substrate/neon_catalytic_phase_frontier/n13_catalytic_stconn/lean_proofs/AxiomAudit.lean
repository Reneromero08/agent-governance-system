import CatalyticSTCONN

/-!
  Axiom audit for Stage N13-B CatalyticSTCONN formalization.
  Every core theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no custom axioms).
-/

#print axioms CatalyticSTCONN.scalar_finite_diff_identity
#print axioms CatalyticSTCONN.gadget_8step_exact
#print axioms CatalyticSTCONN.gadget_5step_fwd_exact
#print axioms CatalyticSTCONN.gadget_5step_roundtrip
#print axioms CatalyticSTCONN.telescopeLoop_invariant
#print axioms CatalyticSTCONN.telescope_full_restoration
#print axioms CatalyticSTCONN.telescope_calls_eq
#print axioms CatalyticSTCONN.telescope_calls_half_standalone
#print axioms CatalyticSTCONN.crtPopCount_zero_iff
#print axioms CatalyticSTCONN.matPowNat_bool_le
#print axioms CatalyticSTCONN.zero_cancellation_soundness
#print axioms CatalyticSTCONN.scaled_zero_cancellation_soundness
#print axioms CatalyticSTCONN.recursiveBoolPow_exact
#print axioms CatalyticSTCONN.matrix_finite_diff_int
#print axioms CatalyticSTCONN.matrix_finite_diff_zm
#print axioms CatalyticSTCONN.runAddPowA0_exact
#print axioms CatalyticSTCONN.runAddPowA1_exact
#print axioms CatalyticSTCONN.runTopLevelReachA1_exact
#print axioms CatalyticSTCONN.strided_shift_unique_bad
#print axioms CatalyticSTCONN.diamond3_raw_mod3_false_negative
#print axioms CatalyticSTCONN.diamond5_raw_mod5_false_negative
#print axioms CatalyticSTCONN.diamond3_len8_raw_mod3_false_negative
#print axioms CatalyticSTCONN.diamond3_catalytic_A1_prime7_succeeds
#print axioms CatalyticSTCONN.diamond3_catalytic_A1_pow2_16_succeeds
