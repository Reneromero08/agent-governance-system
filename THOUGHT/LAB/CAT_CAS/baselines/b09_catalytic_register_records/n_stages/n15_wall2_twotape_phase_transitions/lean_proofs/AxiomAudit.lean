import Wall2Phase

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N15 Wall2Phase zero-Mathlib Lean 4.35.0 formalization.
  Every theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

-- Module 1: PurePFTreewidth
#print axioms Wall2Phase.upper_tail_unique_earlier_neighbor
#print axioms Wall2Phase.upper_tail_has_earlier_neighbor
#print axioms Wall2Phase.lower_upper_half_two_earlier_neighbors
#print axioms Wall2Phase.lower_upper_half_both_neighbors_exist
#print axioms Wall2Phase.zero_fill_edges_clique
#print axioms Wall2Phase.purePF_induced_reduction
#print axioms Wall2Phase.purePF_contains_triangle
#print axioms Wall2Phase.purePF_edge_count_exact
#print axioms Wall2Phase.purePF_strict_partial_2tree

-- Module 2: LinearPFSeparator
#print axioms Wall2Phase.shift_gt_k_never_crosses
#print axioms Wall2Phase.crossing_shift_hits_interval
#print axioms Wall2Phase.linear_edge_crossing_char
#print axioms Wall2Phase.every_crossing_edge_hits_sepDoc
#print axioms Wall2Phase.every_crossing_edge_hits_sepPureB
#print axioms Wall2Phase.sepPureB_subset_B
#print axioms Wall2Phase.sepDoc_even_m_in_A
#print axioms Wall2Phase.sepDocList_length
#print axioms Wall2Phase.sepPureBList_length
#print axioms Wall2Phase.sepDocList_nodup
#print axioms Wall2Phase.sepPureBList_nodup
#print axioms Wall2Phase.mem_sepDocList_iff
#print axioms Wall2Phase.mem_sepPureBList_iff

-- Module 3: FeistelSponge
#print axioms Wall2Phase.revBits_lt
#print axioms Wall2Phase.revBits_involutive
#print axioms Wall2Phase.feistelInv_feistelF
#print axioms Wall2Phase.feistelF_feistelInv
#print axioms Wall2Phase.feistelF_bijective
#print axioms Wall2Phase.subWindowInv_subWindowAdd
#print axioms Wall2Phase.subWindowAdd_subWindowInv
#print axioms Wall2Phase.subWindowAdd_bijective

-- Module 4: CatalyticPhaseBounds
#print axioms Wall2Phase.eq_bool_iff_exists_witness
#print axioms Wall2Phase.eq_bool_xor_decomp
#print axioms Wall2Phase.not_rank1_00_11
#print axioms Wall2Phase.Char2Ring.seqLoad_value
#print axioms Wall2Phase.Char2Ring.seqRestore_seqLoad_exact
#print axioms Wall2Phase.Char2Ring.lemma4_top_coeff_extraction
#print axioms Wall2Phase.Char2Ring.mechanism_a1_catalytic_exact
#print axioms Wall2Phase.gf4_deg2_rule_valid
#print axioms Wall2Phase.phase_transition_a1_a2
#print axioms Wall2Phase.phase_transition_a3_asym
#print axioms Wall2Phase.am_gm_nat
#print axioms Wall2Phase.regime2_uniform_collapse
#print axioms Wall2Phase.regime2_heterogeneous_collapse
#print axioms Wall2Phase.am_gm_3_nat
#print axioms Wall2Phase.regime1_small_L_collapse
#print axioms Wall2Phase.benes_separator_pigeonhole
