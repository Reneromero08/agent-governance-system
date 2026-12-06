import MultitapeReplay

/-!
  AxiomAudit.lean

  Complete axiom audit for Stage N18 MultitapeReplay zero-Mathlib Lean 4.35.0
  formalization (54 public theorems across 3 modules).
  Every public theorem MUST depend ONLY on standard Lean axioms
  (no sorryAx, no Lean.ofReduceBool, no Lean.trustCompiler, no custom axioms).
-/

-- Module 1: MultitapeReplay.OffsetAveraging (15 theorems)
#print axioms MultitapeReplay.finSum_zero
#print axioms MultitapeReplay.finSum_add
#print axioms MultitapeReplay.finSum_mul_left
#print axioms MultitapeReplay.finSum_le_finSum
#print axioms MultitapeReplay.finSum_eq_single
#print axioms MultitapeReplay.argminFin_le_avg
#print axioms MultitapeReplay.exists_fin_le_avg
#print axioms MultitapeReplay.finSum_stepCrosses_succ_le_one
#print axioms MultitapeReplay.finSum_stepCrosses_pred_le_one
#print axioms MultitapeReplay.finSum_stepCrosses_zero
#print axioms MultitapeReplay.finSum_trajCrossings_le_moves
#print axioms MultitapeReplay.two_tape_offset_averaging
#print axioms MultitapeReplay.k_tape_offset_averaging
#print axioms MultitapeReplay.k_tape_trajectory_offset_averaging
#print axioms MultitapeReplay.concrete_2tape_offset_witness

-- Module 2: MultitapeReplay.FactoredReplayUniqueness (18 theorems)
#print axioms MultitapeReplay.allFin_eq_true_iff
#print axioms MultitapeReplay.allFin_true
#print axioms MultitapeReplay.updateFin_same
#print axioms MultitapeReplay.updateFin_other
#print axioms MultitapeReplay.inRangeCtrl_sel1
#print axioms MultitapeReplay.inRangeCtrl_selSec
#print axioms MultitapeReplay.VisitEntry.ext
#print axioms MultitapeReplay.refRun_length
#print axioms MultitapeReplay.lastCtrl_append_singleton
#print axioms MultitapeReplay.guardValidY_append_singleton
#print axioms MultitapeReplay.factored_replay_iff_true_trace
#print axioms MultitapeReplay.factored_replay_buffers_exact
#print axioms MultitapeReplay.char2_sum_unique_witness
#print axioms MultitapeReplay.trueTranscript_length
#print axioms MultitapeReplay.k_party_transcript_unique
#print axioms MultitapeReplay.dropping_Psec_allows_forged_transcript
#print axioms MultitapeReplay.epoch_dag_path_weight_le
#print axioms MultitapeReplay.epoch_dag_weighted_path_bound

-- Module 3: MultitapeReplay.AsymmetricExponents (21 theorems)
#print axioms MultitapeReplay.thm1_regime_low_balance
#print axioms MultitapeReplay.thm1_regime_mid_balance
#print axioms MultitapeReplay.thm1_sub_sqrt_iff
#print axioms MultitapeReplay.thm1_witness_three_fifths
#print axioms MultitapeReplay.thm1_witness_two_thirds
#print axioms MultitapeReplay.thm2_balance
#print axioms MultitapeReplay.thm2_sub_sqrt_iff
#print axioms MultitapeReplay.thm2_witness_one_third
#print axioms MultitapeReplay.thm3_balance
#print axioms MultitapeReplay.thm3_sub_sqrt_iff
#print axioms MultitapeReplay.thm3_witness_one_fifth
#print axioms MultitapeReplay.unified_thm1_thm3_sub_sqrt_iff
#print axioms MultitapeReplay.single_level_universal_lower_bound
#print axioms MultitapeReplay.single_level_fifth_power_lower_bound
#print axioms MultitapeReplay.thm1_architecture_tight
#print axioms MultitapeReplay.thm1_beta_three_quarters_barrier
#print axioms MultitapeReplay.thm3_architecture_tight
#print axioms MultitapeReplay.thm3_alpha_quarter_barrier
#print axioms MultitapeReplay.thm2_architecture_tight_pow
#print axioms MultitapeReplay.thm2_architecture_tight_linear
#print axioms MultitapeReplay.thm2_gamma_half_barrier
