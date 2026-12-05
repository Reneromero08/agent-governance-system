import NestedFM

/-! Axiom audit for Stage N12-C NestedFM formalization.
    Every core theorem must depend ONLY on standard Lean axioms (no sorryAx, no Lean.ofReduceBool). -/

#print axioms NestedFM.char_orthogonality
#print axioms NestedFM.fm1_exact_clean
#print axioms NestedFM.fm1_passive_clean
#print axioms NestedFM.fm1_vec_binary_exact
#print axioms NestedFM.t1_clean_impossible
#print axioms NestedFM.t2_passive_homomorphism_barrier
#print axioms NestedFM.fm2_exact_clean
#print axioms NestedFM.fm2_passive_clean
#print axioms NestedFM.fm2_tc0_core_exact
#print axioms NestedFM.fm2_tc0_exact_indicator
#print axioms NestedFM.fm2_and_bb_collapse
#print axioms NestedFM.fm2_tc0_subset_collapse
#print axioms NestedFM.concrete_fm2_Z6_F7_F29
#print axioms NestedFM.concrete_and11_Z2_F3_F7
#print axioms NestedFM.concrete_and22_Z2_F5_F11
#print axioms NestedFM.concrete_and33_Z2_F7_F29
#print axioms NestedFM.concrete_and44_Z2_F11_F23
