import SublinearSTCONN.ModArith
import SublinearSTCONN.SublinearRecurrence
import SublinearSTCONN.DotProductExpander
import SublinearSTCONN.BarriersAndControls

/-!
  AxiomAudit: prints exact axioms for every core Stage N14-A theorem.
  Must contain ONLY standard Lean core axioms (propext, Quot.sound, Classical.choice)
  and ZERO sorryAx / native_decide / Lean.ofReduceBool / custom axioms.
-/

-- ModArith: Cauchy-Schwarz + Strided-Shift Validation
#print axioms SublinearSTCONN.nat_cauchy_schwarz
#print axioms SublinearSTCONN.strided_shift_unique_bad
#print axioms SublinearSTCONN.exists_valid_strided_shift

-- SublinearRecurrence: Attack 1a (3-Block 4-Call), Attack 1b (Asymmetric 3-Call), CRT
#print axioms SublinearSTCONN.walkCount_add
#print axioms SublinearSTCONN.natSum_partition_mod_k
#print axioms SublinearSTCONN.blockPush_compose_sum
#print axioms SublinearSTCONN.prog4Call_exact
#print axioms SublinearSTCONN.calls4Call_eq_pow
#print axioms SublinearSTCONN.three_block_sublinear_lt_n
#print axioms SublinearSTCONN.runSublinear4CallQuery_exact
#print axioms SublinearSTCONN.prog3Call_diff_exact
#print axioms SublinearSTCONN.asym_beats_edenhofer_L8_k2
#print axioms SublinearSTCONN.peelTree_len
#print axioms SublinearSTCONN.peelTree_calls_k1
#print axioms SublinearSTCONN.crt_nonzero_iff_exists_mod_nonzero

-- DotProductExpander: Attack 2 (G_dot(q, d) + Parity-LONG)
#print axioms SublinearSTCONN.count_hyperplane_eq
#print axioms SublinearSTCONN.count_two_hyperplanes_le
#print axioms SublinearSTCONN.dotprod_cauchy_schwarz_hitting_bound
#print axioms SublinearSTCONN.parityLong_restores
#print axioms SublinearSTCONN.parityZeta_ge_walkCount
#print axioms SublinearSTCONN.parityZeta_sound_zero
#print axioms SublinearSTCONN.parityLong_diff_eq_zetaFwd
#print axioms SublinearSTCONN.parityZetaFwd_eq_parityZetaPair

-- BarriersAndControls: Attack 3B (3L+1 DAG Barrier), Sublinear Diamond Control, Attack 3A Local Revert
#print axioms SublinearSTCONN.binDag_walkCount_closed
#print axioms SublinearSTCONN.binDag_exact_walk_count
#print axioms SublinearSTCONN.crt_modulus_lcm_lower_bound
#print axioms SublinearSTCONN.diamond3k2_negative_control_mod2_mod3
#print axioms SublinearSTCONN.diamond3k2_sublinear_6regs_lt_8_succeeds
#print axioms SublinearSTCONN.local_revert_exact_recovery
