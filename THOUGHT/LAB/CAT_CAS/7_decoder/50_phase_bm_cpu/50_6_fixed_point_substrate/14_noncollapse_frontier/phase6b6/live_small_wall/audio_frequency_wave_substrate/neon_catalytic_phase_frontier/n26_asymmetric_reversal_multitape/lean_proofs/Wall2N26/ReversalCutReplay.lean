/-!
  Wall2N26/ReversalCutReplay.lean

  Stage N26 (Module 1): Unconditional Non-Oblivious Full-Speed (beta = 1, alpha = 1)
  Asymmetric Secondary-Reversal k-Tape Factored Replay.

  Formalizes with zero Mathlib, zero sorry/admit/native_decide/custom axioms:
  1. Single Global Tape-1 Offset Averaging over r + 1 Reversal-Cut Epochs
     (`global_offset_averaging_with_r_cuts`, cleared Nat & Nat-div forms) and
     Bottom-Up `E_cap[0..r]` Budget Conservation (`bottom_up_budget_sum_bound`).
  2. Direction-Reset (`dir_h := NONE`) Monotonic Epoch Engine:
     - `dir_reset_epoch_count_le_r_plus_1` (<= r_sec + 1 epochs),
     - `monotonic_written_cells_no_revisit` (automatic c_max = 1 per secondary tape),
     - `evalCell_closed_interval_exact` & `pos_end_outside_written_interval_when_fresh_step`
       (explicitly separating last written cell `pos_last_h = pos_h(t_end - 1)` from
        an unwritten fresh cell `pos_h(t_end)` when another tape triggers reversal!),
     - `evalCell_last_visit_discrete_ivt` (last visit `i*` with `pos_h_start(i*) <=_d j`
        contains the exact final write to `j`, covering stationary spans & 1-step epochs),
     - `stationary_span_cur_sym_exact` (1-bit `cur_sym_h` in controller matches full tape).
  3. Characteristic-2 Factored Uniqueness with Deterministic Prior-Epoch Oracle
     `EvalCell_{e-1}` and ZERO `P^{(sec)}` (0 secondary block bits in Y):
     - `asym_rev_replay_iff_true_trace` (Guard 1 Epoch-End Terminal Padding freezing
       `pos_last_h` + Guard 2 in-range `sel_1`),
     - `asym_rev_char2_sum_unique_witness`,
     - `epoch_stack_strictly_decreasing_e` & `nested_epoch_stack_depth_le_r_plus_1`,
     - Sharp negative control `nonmonotonic_t2_stale_read_corrupts`.
-/

namespace Wall2N26

/-! ## Section 1: Finite Sums, Global Single-Offset Averaging With `r` Cuts, & Bottom-Up Budget -/

/-- Finite sum over `Fin n`. -/
def finSum : {n : Nat} -> (Fin n -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [finSum, ih]

theorem finSum_add {n : Nat} (f g : Fin n -> Nat) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_const (n c : Nat) : finSum (fun _ : Fin n => c) = n * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Nat.succ_mul]

theorem finSum_mul_left {n : Nat} (c : Nat) (f : Fin n -> Nat) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Nat.mul_add]

theorem finSum_le_finSum {n : Nat} (f g : Fin n -> Nat)
    (h : ∀ i : Fin n, f i ≤ g i) : finSum f ≤ finSum g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem finSum_swap {m n : Nat} (f : Fin m -> Fin n -> Nat) :
    finSum (fun i : Fin m => finSum (fun j : Fin n => f i j)) =
      finSum (fun j : Fin n => finSum (fun i : Fin m => f i j)) := by
  induction m with
  | zero =>
    simp [finSum, finSum_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_eq_single {n : Nat} (f : Fin n -> Nat) (j : Fin n)
    (hzero : ∀ i : Fin n, i ≠ j -> f i = 0) : finSum f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [finSum]
    by_cases hj : j.val = n
    · have hj_eq : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hj
      have hprefix : finSum (fun i : Fin n => f i.castSucc) = 0 := by
        have hle : finSum (fun i : Fin n => f i.castSucc) ≤ finSum (fun _ : Fin n => 0) := by
          apply finSum_le_finSum
          intro i
          have hne : i.castSucc ≠ j := by
            intro heq
            have hval := congrArg Fin.val heq
            simp [Fin.castSucc] at hval
            omega
          rw [hzero i.castSucc hne]
          exact Nat.le_refl 0
        rw [finSum_zero] at hle
        exact Nat.eq_zero_of_le_zero hle
      rw [hprefix, Nat.zero_add, hj_eq]
    · have hlt : j.val < n := by omega
      let j' : Fin n := ⟨j.val, hlt⟩
      have hj_cast : j'.castSucc = j := Fin.ext rfl
      have hlast : f ⟨n, Nat.lt_succ_self n⟩ = 0 := by
        apply hzero
        intro heq
        have hval := congrArg Fin.val heq
        simp at hval
        omega
      rw [hlast, Nat.add_zero]
      have hsub := ih (fun i : Fin n => f i.castSucc) j' (by
        intro i hne
        apply hzero i.castSucc
        intro heq
        apply hne
        apply Fin.ext
        have hval := congrArg Fin.val heq
        simpa [Fin.castSucc, j'] using hval)
      rw [hsub, hj_cast]

/-- Constructive argmin achieving at most the average value on `Fin (n + 1)`. -/
def argminFin : {n : Nat} -> (Fin (n + 1) -> Nat) -> Fin (n + 1)
  | 0, _ => ⟨0, Nat.zero_lt_one⟩
  | n + 1, f =>
    let best := argminFin (fun i : Fin (n + 1) => f i.castSucc)
    if f best.castSucc ≤ f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ then
      best.castSucc
    else
      ⟨n + 1, Nat.lt_succ_self (n + 1)⟩

theorem argminFin_le_avg {n : Nat} (f : Fin (n + 1) -> Nat) :
    (n + 1) * f (argminFin f) ≤ finSum f := by
  induction n with
  | zero =>
    simp [argminFin, finSum]
  | succ n ih =>
    let g : Fin (n + 1) -> Nat := fun i => f i.castSucc
    let best := argminFin g
    have hih : (n + 1) * g best ≤ finSum g := ih g
    have hsplit : finSum f = finSum g + f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ := rfl
    rw [hsplit]
    dsimp only [argminFin]
    split
    · rename_i hle
      have hle' : g best ≤ f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ := hle
      have hmul : (n + 2) * g best = (n + 1) * g best + g best := Nat.succ_mul (n + 1) (g best)
      change (n + 2) * g best ≤ finSum g + f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩
      rw [hmul]
      omega
    · rename_i hgt
      have hgt' : ¬ (g best ≤ f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩) := hgt
      have hlt : f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ ≤ g best := by omega
      have hmul_le : (n + 1) * f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ ≤ (n + 1) * g best :=
        Nat.mul_le_mul_left (n + 1) hlt
      have hmul :
          (n + 2) * f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ =
            (n + 1) * f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ +
              f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ :=
        Nat.succ_mul (n + 1) (f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩)
      rw [hmul]
      omega

theorem exists_fin_le_avg {b : Nat} (hb : 0 < b) (f : Fin b -> Nat) (M : Nat)
    (hsum : finSum f ≤ M) : ∃ a : Fin b, b * f a ≤ M := by
  cases b with
  | zero => exact absurd hb (Nat.lt_irrefl 0)
  | succ n =>
    refine ⟨argminFin f, ?_⟩
    exact Nat.le_trans (argminFin_le_avg f) hsum

/-- Shifted block index of integer tape coordinate `x` under width `b` and global offset `a`. -/
def blockIdx (b : Nat) (a : Fin b) (x : Int) : Int :=
  (x - (a.val : Int)) / (b : Int)

/-- Indicator (0 or 1) that head move `p -> q` crosses a block boundary for offset `a`. -/
def stepCrosses (b : Nat) (a : Fin b) (p q : Int) : Nat :=
  if blockIdx b a p = blockIdx b a q then 0 else 1

private theorem ediv_sub_one_eq_of_emod_ne_zero (u : Int) {b : Nat} (hb : 0 < b)
    (hmod : u % (b : Int) ≠ 0) :
    (u - 1) / (b : Int) = u / (b : Int) := by
  have hbpos : (0 : Int) < (b : Int) := by omega
  have hbne : (b : Int) ≠ 0 := by omega
  have h0 : 0 ≤ u % (b : Int) := Int.emod_nonneg u hbne
  have hlt : u % (b : Int) < (b : Int) := Int.emod_lt_of_pos u hbpos
  have hdecomp : (b : Int) * (u / (b : Int)) + u % (b : Int) = u :=
    Int.mul_ediv_add_emod u (b : Int)
  have hr_eq : u - 1 = (u % (b : Int) - 1) + (b : Int) * (u / (b : Int)) := by omega
  rw [hr_eq, Int.add_mul_ediv_left _ _ hbne]
  have hsmall : (u % (b : Int) - 1) / (b : Int) = 0 :=
    Int.ediv_eq_zero_of_lt (by omega) (by omega)
  omega

private theorem emod_sub_ne_zero_of_ne_rem (v : Int) {b : Nat} (hb : 0 < b) (a : Fin b)
    (hne : a.val ≠ (v % (b : Int)).toNat) :
    (v - (a.val : Int)) % (b : Int) ≠ 0 := by
  have hbpos : (0 : Int) < (b : Int) := by omega
  have hbne : (b : Int) ≠ 0 := by omega
  have h0 : 0 ≤ v % (b : Int) := Int.emod_nonneg v hbne
  have hlt : v % (b : Int) < (b : Int) := Int.emod_lt_of_pos v hbpos
  intro hzero
  have hdecomp : (b : Int) * (v / (b : Int)) + v % (b : Int) = v :=
    Int.mul_ediv_add_emod v (b : Int)
  have hdiff : v - (a.val : Int) = (v % (b : Int) - (a.val : Int)) + (b : Int) * (v / (b : Int)) := by
    omega
  rw [hdiff, Int.add_mul_emod_self_left] at hzero
  have ha_lt : (a.val : Int) < (b : Int) := by omega
  have ha_ge : (0 : Int) ≤ (a.val : Int) := by omega
  have hdiv : (b : Int) * ((v % (b : Int) - (a.val : Int)) / (b : Int)) +
      (v % (b : Int) - (a.val : Int)) % (b : Int) = v % (b : Int) - (a.val : Int) :=
    Int.mul_ediv_add_emod _ (b : Int)
  rw [hzero, Int.add_zero] at hdiv
  have hq0 : (v % (b : Int) - (a.val : Int)) / (b : Int) = 0 := by
    let q := (v % (b : Int) - (a.val : Int)) / (b : Int)
    have hdiv' : (b : Int) * q = v % (b : Int) - (a.val : Int) := hdiv
    have hq_tri : q = 0 ∨ q ≥ 1 ∨ q ≤ -1 := by omega
    rcases hq_tri with hq_eq | hq_pos | hq_neg
    · exact hq_eq
    · have hmul : (b : Int) * 1 ≤ (b : Int) * q :=
        Int.mul_le_mul_of_nonneg_left hq_pos (Int.le_of_lt hbpos)
      omega
    · have hmul : (b : Int) * q ≤ (b : Int) * (-1) :=
        Int.mul_le_mul_of_nonneg_left hq_neg (Int.le_of_lt hbpos)
      omega
  rw [hq0, Int.mul_zero] at hdiv
  have heq_nat : a.val = (v % (b : Int)).toNat := by omega
  exact hne heq_nat

theorem finSum_stepCrosses_succ_le_one {b : Nat} (hb : 0 < b) (p : Int) :
    finSum (fun a : Fin b => stepCrosses b a p (p + 1)) ≤ 1 := by
  have hbpos : (0 : Int) < (b : Int) := by omega
  have hbne : (b : Int) ≠ 0 := by omega
  have h0 : 0 ≤ (p + 1) % (b : Int) := Int.emod_nonneg (p + 1) hbne
  have hlt : (p + 1) % (b : Int) < (b : Int) := Int.emod_lt_of_pos (p + 1) hbpos
  let rem : Nat := ((p + 1) % (b : Int)).toNat
  have hrem : rem < b := by omega
  let j : Fin b := ⟨rem, hrem⟩
  have heq := finSum_eq_single (fun a : Fin b => stepCrosses b a p (p + 1)) j (by
    intro a hne
    have hne_val : a.val ≠ rem := by
      intro hv
      apply hne
      exact Fin.ext hv
    have hmod := emod_sub_ne_zero_of_ne_rem (p + 1) hb a hne_val
    have hsub := ediv_sub_one_eq_of_emod_ne_zero (p + 1 - (a.val : Int)) hb hmod
    have harg : p + 1 - (a.val : Int) - 1 = p - (a.val : Int) := by omega
    rw [harg] at hsub
    simp only [stepCrosses, blockIdx, hsub, ↓reduceIte])
  rw [heq]
  simp only [stepCrosses]
  split <;> omega

theorem finSum_stepCrosses_pred_le_one {b : Nat} (hb : 0 < b) (p : Int) :
    finSum (fun a : Fin b => stepCrosses b a p (p - 1)) ≤ 1 := by
  have hsym : ∀ a : Fin b, stepCrosses b a p (p - 1) = stepCrosses b a (p - 1) ((p - 1) + 1) := by
    intro a
    have harg : p - 1 + 1 = p := by omega
    rw [harg]
    simp only [stepCrosses]
    by_cases h : blockIdx b a p = blockIdx b a (p - 1)
    · rw [h]
    · have h' : blockIdx b a (p - 1) ≠ blockIdx b a p := fun hsym' => h hsym'.symm
      simp only [h, h', ↓reduceIte]
  have hcongr : (fun a : Fin b => stepCrosses b a p (p - 1)) =
      (fun a : Fin b => stepCrosses b a (p - 1) ((p - 1) + 1)) := funext hsym
  rw [hcongr]
  exact finSum_stepCrosses_succ_le_one hb (p - 1)

theorem finSum_stepCrosses_zero {b : Nat} (p : Int) :
    finSum (fun a : Fin b => stepCrosses b a p p) = 0 := by
  have hz : (fun a : Fin b => stepCrosses b a p p) = (fun _ : Fin b => 0) := by
    funext a
    simp [stepCrosses]
  rw [hz, finSum_zero]

/-- Total Tape-1 block boundary crossings along a trajectory starting at `p0` with step deltas `steps`. -/
def trajCrossings (b : Nat) (a : Fin b) : Int -> List Int -> Nat
  | _, [] => 0
  | p, d :: ds => stepCrosses b a p (p + d) + trajCrossings b a (p + d) ds

/-- Count of non-stationary head moves (`d != 0`) in a step-delta list. -/
def nonStationaryCount : List Int -> Nat
  | [] => 0
  | d :: ds => (if d = 0 then 0 else 1) + nonStationaryCount ds

theorem finSum_trajCrossings_le_moves {b : Nat} (hb : 0 < b) (p0 : Int) (steps : List Int)
    (hunit : ∀ d, d ∈ steps -> d = 0 ∨ d = 1 ∨ d = -1) :
    finSum (fun a : Fin b => trajCrossings b a p0 steps) ≤ nonStationaryCount steps := by
  induction steps generalizing p0 with
  | nil =>
    simp [trajCrossings, nonStationaryCount, finSum_zero]
  | cons d ds ih =>
    simp only [trajCrossings, nonStationaryCount]
    rw [finSum_add]
    have hhead : d = 0 ∨ d = 1 ∨ d = -1 := hunit d (List.mem_cons_self ..)
    have htail : ∀ x, x ∈ ds -> x = 0 ∨ x = 1 ∨ x = -1 :=
      fun x hx => hunit x (List.mem_cons_of_mem d hx)
    have hrest := ih (p0 + d) htail
    rcases hhead with rfl | rfl | rfl
    · have h0 : finSum (fun a : Fin b => stepCrosses b a p0 (p0 + 0)) = 0 := by
        simpa using finSum_stepCrosses_zero (b := b) p0
      rw [h0]
      simp only [↓reduceIte, Nat.zero_add]
      exact hrest
    · have h1 := finSum_stepCrosses_succ_le_one hb p0
      simp only [show (1 : Int) ≠ 0 by decide, ↓reduceIte]
      omega
    · have hm1 : finSum (fun a : Fin b => stepCrosses b a p0 (p0 + (-1))) ≤ 1 := by
        simpa [Int.sub_eq_add_neg] using finSum_stepCrosses_pred_le_one hb p0
      simp only [show (-1 : Int) ≠ 0 by decide, ↓reduceIte]
      omega

/-- Super-additivity of `Nat` floor division across finite sums:
    `sum_i (f i / L) <= (sum_i f i) / L`. -/
theorem finSum_div_le_div_finSum {n : Nat} (L : Nat) (hL : 0 < L) (f : Fin n -> Nat) :
    finSum (fun i : Fin n => f i / L) ≤ (finSum f) / L := by
  have hmul : L * finSum (fun i : Fin n => f i / L) ≤ finSum f := by
    rw [← finSum_mul_left]
    apply finSum_le_finSum
    intro i
    have hdm := Nat.div_add_mod (f i) L
    omega
  have hdiv := Nat.div_le_div_right (c := L) hmul
  rw [Nat.mul_div_cancel_left _ hL] at hdiv
  exact hdiv

/-- **REFINEMENT 2 (Single Global Tape-1 Offset Averaging Across `r + 1` Reversal-Cut Epochs):**
    For ANY partition of a `T`-step trace into `r + 1` reversal-cut epochs `e : Fin (r + 1)`
    with arbitrary non-uniform Tape-1 trajectories `(p0 e, steps e)` totaling `<= T` moves,
    there exists a SINGLE global offset `a_1 : Fin b` (`b > 0`) such that the total Tape-1
    visit count `R_e(a_1) = 1 + trajCrossings b a_1 (p0 e) (steps e)` satisfies BOTH:
    - Cleared `Nat` form: `b * sum_{e=0}^r R_e(a_1) <= b * (r + 1) + T`, and
    - Direct `Nat`-div form: `sum_{e=0}^r R_e(a_1) <= (r + 1) + T / b`. -/
theorem global_offset_averaging_with_r_cuts {r b T : Nat} (hb : 0 < b)
    (p0 : Fin (r + 1) -> Int) (steps : Fin (r + 1) -> List Int)
    (hunit : ∀ (e : Fin (r + 1)) (d : Int), d ∈ steps e -> d = 0 ∨ d = 1 ∨ d = -1)
    (hT : finSum (fun e : Fin (r + 1) => nonStationaryCount (steps e)) ≤ T) :
    ∃ a1 : Fin b,
      b * finSum (fun e : Fin (r + 1) => 1 + trajCrossings b a1 (p0 e) (steps e)) ≤
        b * (r + 1) + T ∧
      finSum (fun e : Fin (r + 1) => 1 + trajCrossings b a1 (p0 e) (steps e)) ≤
        (r + 1) + T / b := by
  let totalCross : Fin b -> Nat :=
    fun a1 => finSum (fun e : Fin (r + 1) => trajCrossings b a1 (p0 e) (steps e))
  have hsum : finSum totalCross ≤ T := by
    dsimp only [totalCross]
    rw [finSum_swap]
    have hpt :
        finSum (fun e : Fin (r + 1) => finSum (fun a1 : Fin b => trajCrossings b a1 (p0 e) (steps e))) ≤
          finSum (fun e : Fin (r + 1) => nonStationaryCount (steps e)) := by
      apply finSum_le_finSum
      intro e
      exact finSum_trajCrossings_le_moves hb (p0 e) (steps e) (hunit e)
    exact Nat.le_trans hpt hT
  obtain ⟨a1, ha1⟩ := exists_fin_le_avg hb totalCross T hsum
  refine ⟨a1, ?_, ?_⟩
  · have hsplit :
        finSum (fun e : Fin (r + 1) => 1 + trajCrossings b a1 (p0 e) (steps e)) =
          (r + 1) + totalCross a1 := by
      rw [finSum_add, finSum_const, Nat.mul_one]
    rw [hsplit, Nat.mul_add]
    exact Nat.add_le_add_left ha1 (b * (r + 1))
  · have hsplit :
        finSum (fun e : Fin (r + 1) => 1 + trajCrossings b a1 (p0 e) (steps e)) =
          (r + 1) + totalCross a1 := by
      rw [finSum_add, finSum_const, Nat.mul_one]
    have hdiv := Nat.div_le_div_right (c := b) ha1
    rw [Nat.mul_div_cancel_left _ hb] at hdiv
    rw [hsplit]
    exact Nat.add_le_add_left hdiv (r + 1)

/-- **REFINEMENT 2 (Bottom-Up `E_cap[0..r]` Global Budget Bound):**
    For chunk size `L > 0` and per-epoch visit counts `R_e : Fin (r + 1) -> Nat`,
    each epoch's bottom-up discovered chunk count `E_cap e = (R_e e + L - 1) / L`
    satisfies `sum_{e=0}^r E_cap e <= (r + 1) + (sum_{e=0}^r R_e e) / L`.
    When `sum_{e=0}^r R_e e <= (r + 1) + T / b`, the total chunks across all `r + 1`
    non-uniform epochs never exceed the global budget `E_tot_max = (r + 1) + ((r + 1) + T / b) / L`. -/
theorem bottom_up_budget_sum_bound {r b L T : Nat} (hL : 0 < L)
    (R_e : Fin (r + 1) -> Nat)
    (hR : finSum R_e ≤ (r + 1) + T / b) :
    finSum (fun e : Fin (r + 1) => (R_e e + L - 1) / L) ≤
      (r + 1) + ((r + 1) + T / b) / L := by
  have hstep1 :
      finSum (fun e : Fin (r + 1) => (R_e e + L - 1) / L) ≤
        finSum (fun e : Fin (r + 1) => 1 + R_e e / L) := by
    apply finSum_le_finSum
    intro e
    have hle : R_e e + L - 1 ≤ R_e e + L := by omega
    have hdiv := Nat.div_le_div_right (c := L) hle
    rw [Nat.add_div_right (R_e e) hL] at hdiv
    omega
  rw [finSum_add, finSum_const, Nat.mul_one] at hstep1
  have hstep2 : finSum (fun e : Fin (r + 1) => R_e e / L) ≤ (finSum R_e) / L :=
    finSum_div_le_div_finSum L hL R_e
  have hstep3 : (finSum R_e) / L ≤ ((r + 1) + T / b) / L :=
    Nat.div_le_div_right hR
  omega

/-- Concrete 0-axiom global offset witness across `r + 1 = 3` non-uniform epochs
    (`T_0 = 8, T_1 = 2, T_2 = 2`, `T = 12`, `b = 4`, `L = 2`, global offset `a1 = 3`):
    proves `sum R_e(a1) = 4 <= 3 + 12 / 4 = 6` and `sum E_cap = 3 <= 3 + 6 / 2 = 6`. -/
theorem concrete_global_offset_r_cuts_witness :
    let a1 : Fin 4 := ⟨1, by decide⟩
    let p0 : Fin 3 -> Int := fun e => match e.val with | 0 => 0 | 1 => 4 | _ => 3
    let steps : Fin 3 -> List Int := fun e =>
      match e.val with
      | 0 => [1, 1, 1, -1, 1, 1, -1, 1]
      | 1 => [-1, 0]
      | _ => [1, 1]
    let R_e : Fin 3 -> Nat := fun e => 1 + trajCrossings 4 a1 (p0 e) (steps e)
    finSum (fun e : Fin 3 => nonStationaryCount (steps e)) ≤ 12 ∧
    4 * finSum R_e ≤ 4 * 3 + 12 ∧
    finSum R_e ≤ 3 + 12 / 4 ∧
    finSum (fun e : Fin 3 => (R_e e + 2 - 1) / 2) ≤ 3 + (3 + 12 / 4) / 2 := by
  decide

/-! ## Section 2: Direction-Reset Monotonic Epoch Engine, `pos_last_h`, & Discrete IVT -/

/-- Boolean universal quantifier over `Fin n`. -/
def allFin : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => true
  | n + 1, p => allFin (fun i : Fin n => p i.castSucc) && p ⟨n, Nat.lt_succ_self n⟩

theorem allFin_eq_true_iff {n : Nat} (p : Fin n -> Bool) :
    allFin p = true ↔ ∀ i : Fin n, p i = true := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    simp only [allFin, Bool.and_eq_true]
    rw [ih (fun i : Fin n => p i.castSucc)]
    constructor
    · rintro ⟨hpref, hlast⟩ i
      by_cases hi : i.val = n
      · have heq : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hi
        rw [heq]; exact hlast
      · have hlt : i.val < n := by omega
        have heq : i = (⟨i.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
        rw [heq]; exact hpref ⟨i.val, hlt⟩
    · intro hall
      exact ⟨fun i => hall i.castSucc, hall ⟨n, Nat.lt_succ_self n⟩⟩

theorem allFin_true (n : Nat) : allFin (fun _ : Fin n => true) = true :=
  (allFin_eq_true_iff _).mpr (fun _ => rfl)

/-- Boolean existential quantifier over `Fin n`. -/
def anyFin : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => false
  | n + 1, p => anyFin (fun i : Fin n => p i.castSucc) || p ⟨n, Nat.lt_succ_self n⟩

theorem anyFin_eq_true_iff {n : Nat} (p : Fin n -> Bool) :
    anyFin p = true ↔ ∃ i : Fin n, p i = true := by
  induction n with
  | zero =>
    constructor
    · intro h; cases h
    · rintro ⟨i, _⟩; exact Fin.elim0 i
  | succ n ih =>
    simp only [anyFin, Bool.or_eq_true]
    rw [ih (fun i : Fin n => p i.castSucc)]
    constructor
    · rintro (⟨i, hi⟩ | hlast)
      · exact ⟨i.castSucc, hi⟩
      · exact ⟨⟨n, Nat.lt_succ_self n⟩, hlast⟩
    · rintro ⟨i, hi⟩
      by_cases h : i.val = n
      · right
        have heq : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext h
        rw [← heq]; exact hi
      · left
        have hlt : i.val < n := by omega
        refine ⟨⟨i.val, hlt⟩, ?_⟩
        have heq : (⟨i.val, hlt⟩ : Fin n).castSucc = i := Fin.ext rfl
        rw [heq]; exact hi

/-- Secondary-tape direction register reset to `none` at the start of every epoch (`2` bits/tape). -/
inductive SecDir where
  | none : SecDir
  | pos : SecDir
  | neg : SecDir
  deriving DecidableEq, Repr

def SecDir.ofMove (m : Int) : SecDir :=
  if m = 1 then .pos else if m = -1 then .neg else .none

def SecDir.isOpposite : SecDir -> Int -> Bool
  | .pos, m => decide (m = -1)
  | .neg, m => decide (m = 1)
  | .none, _ => false

/-- Lock direction on first nonzero move inside an epoch; once locked, stay locked. -/
def SecDir.lockInEpoch : SecDir -> Int -> SecDir
  | .none, m => SecDir.ofMove m
  | d, _ => d

/-- Global persistent direction tracker (updates on every nonzero move). -/
def SecDir.updateGlobal (d : SecDir) (m : Int) : SecDir :=
  if m = 1 then .pos else if m = -1 then .neg else d

/-- Whether ANY secondary tape triggers an epoch-ending reversal at the current step. -/
def stepTriggersRev {numSec : Nat} (dirs : Fin numSec -> SecDir) (m : Fin numSec -> Int) : Bool :=
  anyFin (fun h => (dirs h).isOpposite (m h))

/-- Count of direction-reset epoch cuts along a secondary-tape move trace. -/
def dirResetCutCount {numSec : Nat} (dirs : Fin numSec -> SecDir) :
    List (Fin numSec -> Int) -> Nat
  | [] => 0
  | m :: ms =>
    if stepTriggersRev dirs m = true then
      1 + dirResetCutCount (fun _ => .none) ms
    else
      dirResetCutCount (fun h => (dirs h).lockInEpoch (m h)) ms

/-- Count of steps where ANY secondary tape globally reverses its persistent direction. -/
def globalRevStepCount {numSec : Nat} (gdirs : Fin numSec -> SecDir) :
    List (Fin numSec -> Int) -> Nat
  | [] => 0
  | m :: ms =>
    let rev := if stepTriggersRev gdirs m = true then 1 else 0
    rev + globalRevStepCount (fun h => (gdirs h).updateGlobal (m h)) ms

/-- Total number of direction-reset epochs (`1 + cuts`). -/
def dirResetEpochCount {numSec : Nat} (moves : List (Fin numSec -> Int)) : Nat :=
  1 + dirResetCutCount (fun _ => .none) moves

private theorem dirResetCutCount_le_globalRevStepCount {numSec : Nat} :
    ∀ (moves : List (Fin numSec -> Int))
      (edirs gdirs : Fin numSec -> SecDir),
      (∀ h : Fin numSec, edirs h = .none ∨ edirs h = gdirs h) ->
      dirResetCutCount edirs moves ≤ globalRevStepCount gdirs moves
  | [], _, _, _ => Nat.le_refl 0
  | m :: ms, edirs, gdirs, hinv => by
    simp only [dirResetCutCount, globalRevStepCount]
    by_cases hcut : stepTriggersRev edirs m = true
    · have hglob : stepTriggersRev gdirs m = true := by
        rw [stepTriggersRev, anyFin_eq_true_iff] at hcut ⊢
        rcases hcut with ⟨h, hh⟩
        refine ⟨h, ?_⟩
        rcases hinv h with hnone | heq
        · rw [hnone] at hh; simp [SecDir.isOpposite] at hh
        · rw [← heq]; exact hh
      simp only [hcut, hglob, ↓reduceIte]
      have hrest := dirResetCutCount_le_globalRevStepCount ms
        (fun _ => .none) (fun h => (gdirs h).updateGlobal (m h))
        (fun _ => Or.inl rfl)
      omega
    · have hcut_false : stepTriggersRev edirs m = false := Bool.eq_false_iff.mpr hcut
      simp only [hcut_false, Bool.false_eq_true, ↓reduceIte]
      have hinv' : ∀ h : Fin numSec,
          (edirs h).lockInEpoch (m h) = .none ∨
            (edirs h).lockInEpoch (m h) = (gdirs h).updateGlobal (m h) := by
        intro h
        rcases hinv h with hnone | heq
        · rw [hnone]
          simp only [SecDir.lockInEpoch, SecDir.ofMove, SecDir.updateGlobal]
          by_cases hm1 : m h = 1
          · right; simp [hm1]
          · by_cases hmm1 : m h = -1
            · right; simp [hmm1]
            · left; simp [hm1, hmm1]
        · rw [heq]
          have hno_opp : (gdirs h).isOpposite (m h) = false := by
            cases hopp : (gdirs h).isOpposite (m h) with
            | false => rfl
            | true =>
              exfalso
              apply hcut
              rw [stepTriggersRev, anyFin_eq_true_iff]
              exact ⟨h, heq ▸ hopp⟩
          cases hg : gdirs h with
          | none =>
            right
            simp only [SecDir.lockInEpoch, SecDir.ofMove, SecDir.updateGlobal]
          | pos =>
            rw [hg] at hno_opp
            simp only [SecDir.isOpposite, decide_eq_false_iff_not] at hno_opp
            right
            simp only [SecDir.lockInEpoch, SecDir.updateGlobal, hno_opp, ↓reduceIte]
            split <;> rfl
          | neg =>
            rw [hg] at hno_opp
            simp only [SecDir.isOpposite, decide_eq_false_iff_not] at hno_opp
            right
            simp only [SecDir.lockInEpoch, SecDir.updateGlobal, hno_opp, ↓reduceIte]
            split <;> rfl
      have hrest := dirResetCutCount_le_globalRevStepCount ms
        (fun h => (edirs h).lockInEpoch (m h))
        (fun h => (gdirs h).updateGlobal (m h))
        hinv'
      split <;> omega

/-- **REFINEMENT 3 (Direction-Reset Epoch Count Bound `<= r_sec + 1`):**
    Resetting `dir_h := NONE` at the start of every epoch and cutting immediately upon
    the first opposite secondary move produces at most `globalRevStepCount + 1` epochs. -/
theorem dir_reset_epoch_count_le_r_plus_1 {numSec : Nat} (moves : List (Fin numSec -> Int)) :
    dirResetEpochCount moves ≤ globalRevStepCount (fun _ => .none) moves + 1 := by
  unfold dirResetEpochCount
  have h := dirResetCutCount_le_globalRevStepCount moves
    (fun _ => .none) (fun _ => .none) (fun _ => Or.inl rfl)
  omega

/-- Direction-aware order `a <=_d b`: standard `a <= b` for `d = +1`, reversed `b <= a` for `d = -1`. -/
def dirLe (d x y : Int) : Prop :=
  if d = 1 then x ≤ y else y ≤ x

/-- Monotone unit-step written-position trace of length `L_steps` with fixed epoch sign `d in {+1, -1}`. -/
def IsMonoUnitTrace (pos : Nat -> Int) (L_steps : Nat) (d : Int) : Prop :=
  (d = 1 ∨ d = -1) ∧
    ∀ t : Nat, t + 1 < L_steps -> (pos (t + 1) = pos t ∨ pos (t + 1) = pos t + d)

theorem mono_trace_dirLe_of_le {pos : Nat -> Int} {L_steps : Nat} {d : Int}
    (hmono : IsMonoUnitTrace pos L_steps d) :
    ∀ {t1 t2 : Nat}, t1 ≤ t2 -> t2 < L_steps -> dirLe d (pos t1) (pos t2) := by
  intro t1 t2 hle hlt
  rcases hmono with ⟨hd, hstep⟩
  have haux : ∀ k : Nat, t1 + k < L_steps -> dirLe d (pos t1) (pos (t1 + k)) := by
    intro k
    induction k with
    | zero =>
      intro _
      simp only [Nat.add_zero, dirLe]
      split <;> omega
    | succ k ih =>
      intro hlt'
      have hprev := ih (by omega)
      have hst := hstep (t1 + k) (by omega)
      have heq : t1 + (k + 1) = (t1 + k) + 1 := by omega
      rw [heq]
      rcases hd with rfl | rfl
      · simp only [dirLe, ↓reduceIte] at hprev ⊢
        rcases hst with h0 | h1 <;> omega
      · simp only [dirLe, show (-1 : Int) ≠ 1 by decide, ↓reduceIte] at hprev ⊢
        rcases hst with h0 | h1 <;> omega
  have hrew : t1 + (t2 - t1) = t2 := by omega
  rw [← hrew]
  exact haux (t2 - t1) (by omega)

/-- **AUTOMATIC `c_max = 1` (No Cell Revisit Inside Monotonic Epoch):**
    For any three written steps `t1 <= t2 <= t3 < L_steps`, if `pos t1 = pos t3` then
    `pos t2 = pos t1` (contiguous visit chunk -> `c_max = 1`). Equivalently, once the
    head leaves `pos t1` (`pos t1 != pos t2`), it NEVER returns to `pos t1` at any later
    written step `t3 >= t2`. -/
theorem monotonic_written_cells_no_revisit {pos : Nat -> Int} {L_steps : Nat} {d : Int}
    (hmono : IsMonoUnitTrace pos L_steps d)
    {t1 t2 t3 : Nat} (h12 : t1 ≤ t2) (h23 : t2 ≤ t3) (h3 : t3 < L_steps) :
    (pos t1 = pos t3 -> pos t2 = pos t1) ∧
    (pos t1 ≠ pos t2 -> pos t3 ≠ pos t1) := by
  have hd12 := mono_trace_dirLe_of_le hmono h12 (by omega)
  have hd23 := mono_trace_dirLe_of_le hmono h23 h3
  rcases hmono.1 with rfl | rfl
  · simp only [dirLe, ↓reduceIte] at hd12 hd23
    exact ⟨fun heq => by omega, fun hne heq => hne (by omega)⟩
  · simp only [dirLe, show (-1 : Int) ≠ 1 by decide, ↓reduceIte] at hd12 hd23
    exact ⟨fun heq => by omega, fun hne heq => hne (by omega)⟩

/-- Whenever a monotonic head steps onto a different cell (`pos (t + 1) != pos t`),
    that cell was NEVER written at any earlier step `u <= t` in the epoch. -/
theorem monotonic_step_fresh_cell {pos : Nat -> Int} {L_steps : Nat} {d : Int}
    (hmono : IsMonoUnitTrace pos L_steps d)
    {t u : Nat} (hut : u ≤ t) (ht : t + 1 < L_steps) (hmove : pos (t + 1) ≠ pos t) :
    pos u ≠ pos (t + 1) := by
  intro heq
  have h1 := (monotonic_written_cells_no_revisit hmono hut (Nat.le_succ t) ht).1 heq
  exact hmove (by omega)

/-- **REFINEMENT 3 (`EvalCell` Exact Closed Written Interval Using `pos_last = pos(t_end - 1)`):**
    A cell `j : Int` is written during epoch `e` (steps `0 .. L_steps - 1`) IF AND ONLY IF
    `j` lies in `[min (pos 0) (pos (L_steps - 1)), max (pos 0) (pos (L_steps - 1))]`. -/
theorem evalCell_closed_interval_exact {pos : Nat -> Int} {L_steps : Nat} {d : Int}
    (hL : 0 < L_steps) (hmono : IsMonoUnitTrace pos L_steps d) (j : Int) :
    (∃ t : Nat, t < L_steps ∧ pos t = j) ↔
      (min (pos 0) (pos (L_steps - 1)) ≤ j ∧ j ≤ max (pos 0) (pos (L_steps - 1))) := by
  constructor
  · rintro ⟨t, ht, rfl⟩
    have h0 := mono_trace_dirLe_of_le hmono (Nat.zero_le t) ht
    have h1 := mono_trace_dirLe_of_le hmono (by omega : t ≤ L_steps - 1) (by omega)
    rcases hmono.1 with rfl | rfl
    · simp only [dirLe, ↓reduceIte] at h0 h1
      omega
    · simp only [dirLe, show (-1 : Int) ≠ 1 by decide, ↓reduceIte] at h0 h1
      omega
  · intro hj
    induction L_steps with
    | zero => exact absurd hL (Nat.lt_irrefl 0)
    | succ m ih =>
      cases m with
      | zero =>
        simp only [Nat.add_sub_cancel] at hj
        refine ⟨0, Nat.zero_lt_one, ?_⟩
        omega
      | succ k =>
        have hmono_prev : IsMonoUnitTrace pos (k + 1) d :=
          ⟨hmono.1, fun t ht => hmono.2 t (by omega)⟩
        have hstep_last := hmono.2 k (by omega)
        have h0k := mono_trace_dirLe_of_le hmono_prev (Nat.zero_le k) (by omega)
        by_cases hhit : pos (k + 1) = j
        · exact ⟨k + 1, by omega, hhit⟩
        · have hj_prev : min (pos 0) (pos k) ≤ j ∧ j ≤ max (pos 0) (pos k) := by
            simp only [Nat.add_sub_cancel] at hj
            rcases hmono.1 with rfl | rfl
            · simp only [dirLe, ↓reduceIte] at h0k
              rcases hstep_last with h0 | h1 <;> omega
            · simp only [dirLe, show (-1 : Int) ≠ 1 by decide, ↓reduceIte] at h0k
              rcases hstep_last with h0 | h1 <;> omega
          rcases ih (by omega) hmono_prev hj_prev with ⟨t, ht, hpt⟩
          exact ⟨t, by omega, hpt⟩

/-- **REFINEMENT 3 (Critical Cross-Tape Boundary Separation: `pos_last` vs Unwritten `pos_end`):**
    If at step `t_end - 1 = L_steps - 1` another tape `h' != h` triggers the epoch-ending
    reversal while tape `h` steps onto fresh cell `pos_end = pos (L_steps - 1) + d`,
    then `pos_end` lies STRICTLY OUTSIDE `[min (pos 0) (pos (L_steps - 1)), max (pos 0) (pos (L_steps - 1))]`
    and was NEVER written in epoch `e`! Hence `EvalCell_h(e, pos_end)` cleanly tail-calls
    `EvalCell_h(e - 1, pos_end)`. -/
theorem pos_end_outside_written_interval_when_fresh_step
    {pos : Nat -> Int} {L_steps : Nat} {d : Int}
    (hL : 0 < L_steps) (hmono : IsMonoUnitTrace pos L_steps d) :
    let pos_start := pos 0
    let pos_last := pos (L_steps - 1)
    let pos_end := pos_last + d
    ¬ (min pos_start pos_last ≤ pos_end ∧ pos_end ≤ max pos_start pos_last) ∧
    (∀ t : Nat, t < L_steps -> pos t ≠ pos_end) := by
  dsimp only
  have h0 := mono_trace_dirLe_of_le hmono (Nat.zero_le (L_steps - 1)) (by omega)
  have hout : ¬ (min (pos 0) (pos (L_steps - 1)) ≤ pos (L_steps - 1) + d ∧
      pos (L_steps - 1) + d ≤ max (pos 0) (pos (L_steps - 1))) := by
    rcases hmono.1 with rfl | rfl
    · simp only [dirLe, ↓reduceIte] at h0; omega
    · simp only [dirLe, show (-1 : Int) ≠ 1 by decide, ↓reduceIte] at h0; omega
  refine ⟨hout, ?_⟩
  intro t ht heq
  exact hout ((evalCell_closed_interval_exact hL hmono (pos (L_steps - 1) + d)).mp ⟨t, ht, heq⟩)

/-- Constructive largest index `< n` satisfying a decidable predicate `P` (or `0` if none). -/
def lastSat : Nat -> (Nat -> Bool) -> Nat
  | 0, _ => 0
  | n + 1, P => if P n = true then n else lastSat n P

private theorem lastSat_spec (n : Nat) (P : Nat -> Bool) (hex : ∃ i, i < n ∧ P i = true) :
    let idx := lastSat n P
    idx < n ∧ P idx = true ∧ (∀ k : Nat, idx < k -> k < n -> P k = false) := by
  induction n with
  | zero =>
    rcases hex with ⟨i, hi, _⟩
    omega
  | succ m ih =>
    dsimp only [lastSat]
    by_cases hPm : P m = true
    · simp only [hPm, ↓reduceIte]
      refine ⟨Nat.lt_succ_self m, trivial, ?_⟩
      intro k hk1 hk2; omega
    · have hPm_false : P m = false := Bool.eq_false_iff.mpr hPm
      simp only [hPm_false, Bool.false_eq_true, ↓reduceIte]
      have hex_prev : ∃ i, i < m ∧ P i = true := by
        rcases hex with ⟨i, hi, hPi⟩
        by_cases him : i = m
        · subst him; exact absurd hPi hPm
        · exact ⟨i, by omega, hPi⟩
      rcases ih hex_prev with ⟨h1, h2, h3⟩
      refine ⟨by omega, h2, ?_⟩
      intro k hk1 hk2
      by_cases hkm : k = m
      · subst hkm; exact hPm_false
      · exact h3 k hk1 (by omega)

/-- Constructive finder of the unique visit `v < R` containing step `t < vStart R`. -/
def findVisit (vStart : Nat -> Nat) (t : Nat) : Nat -> Nat
  | 0 => 0
  | r + 1 => if vStart r ≤ t then r else findVisit vStart t r

private theorem findVisit_spec (vStart : Nat -> Nat)
    (h0 : vStart 0 = 0) :
    ∀ (R t : Nat), t < vStart R ->
      let v := findVisit vStart t R
      v < R ∧ vStart v ≤ t ∧ t < vStart (v + 1) := by
  intro R
  induction R with
  | zero =>
    intro t ht; omega
  | succ r ih =>
    intro t ht
    dsimp only [findVisit]
    by_cases hle : vStart r ≤ t
    · simp only [hle, ↓reduceIte]
      exact ⟨Nat.lt_succ_self r, trivial, ht⟩
    · simp only [hle, ↓reduceIte]
      have hlt : t < vStart r := by omega
      rcases ih t hlt with ⟨h1, h2, h3⟩
      exact ⟨by omega, h2, h3⟩

/-- Boolean version of `dirLe`. -/
def dirLeBool (d x y : Int) : Bool :=
  if d = 1 then decide (x ≤ y) else decide (y ≤ x)

private theorem dirLeBool_eq_true_iff (d x y : Int) :
    dirLeBool d x y = true ↔ dirLe d x y := by
  unfold dirLeBool dirLe
  split <;> simp

/-- **REFINEMENT 3 (Discrete IVT Last-Visit Theorem for `EvalCell_h(e, j)`):**
    For any partition of epoch `e`'s `L_steps > 0` steps into `R > 0` contiguous non-empty
    Tape-1 visits (`vStart 0 = 0`, `vStart R = L_steps`, strictly increasing `vStart`),
    and ANY cell `j` in the closed written interval `[min (pos 0) (pos (L_steps - 1)), max (pos 0) (pos (L_steps - 1))]`:
    the LAST visit `i_star < R` satisfying `pos(vStart i_star) <=_d j` is GUARANTEED to
    contain the exact final write step `t_last < L_steps` to cell `j`!
    This simultaneously handles multi-visit stationary spans, 1-step epochs, and boundary reversals. -/
theorem evalCell_last_visit_discrete_ivt
    {pos : Nat -> Int} {L_steps R : Nat} {d : Int}
    (vStart : Nat -> Nat)
    (hL : 0 < L_steps) (_hR : 0 < R)
    (h0 : vStart 0 = 0)
    (hEnd : vStart R = L_steps)
    (hInc : ∀ v : Nat, vStart v < vStart (v + 1))
    (hmono : IsMonoUnitTrace pos L_steps d)
    (j : Int)
    (hj : min (pos 0) (pos (L_steps - 1)) ≤ j ∧ j ≤ max (pos 0) (pos (L_steps - 1))) :
    let t_last := lastSat L_steps (fun t => decide (pos t = j))
    let i_star := lastSat R (fun v => dirLeBool d (pos (vStart v)) j)
    t_last < L_steps ∧
    pos t_last = j ∧
    (∀ t : Nat, t_last < t -> t < L_steps -> pos t ≠ j) ∧
    i_star < R ∧
    dirLe d (pos (vStart i_star)) j ∧
    (∀ v : Nat, i_star < v -> v < R -> ¬ dirLe d (pos (vStart v)) j) ∧
    vStart i_star ≤ t_last ∧ t_last < vStart (i_star + 1) := by
  have hex_t : ∃ t, t < L_steps ∧ decide (pos t = j) = true := by
    rcases (evalCell_closed_interval_exact hL hmono j).mpr hj with ⟨t, ht, hpt⟩
    exact ⟨t, ht, decide_eq_true hpt⟩
  have ht_spec := lastSat_spec L_steps (fun t => decide (pos t = j)) hex_t
  let t_last := lastSat L_steps (fun t => decide (pos t = j))
  have ht_lt : t_last < L_steps := ht_spec.1
  have ht_eq : pos t_last = j := of_decide_eq_true ht_spec.2.1
  have ht_max : ∀ t, t_last < t -> t < L_steps -> pos t ≠ j := by
    intro t h1 h2
    have hf := ht_spec.2.2 t h1 h2
    simpa [decide_eq_false_iff_not] using hf
  have hvStart_mono : ∀ {a b : Nat}, a ≤ b -> vStart a ≤ vStart b := by
    intro a b hab
    have haux : ∀ k, vStart a ≤ vStart (a + k) := by
      intro k
      induction k with
      | zero => exact Nat.le_refl _
      | succ k ih =>
        have hk := hInc (a + k)
        have heq : a + (k + 1) = (a + k) + 1 := by omega
        rw [heq]; omega
    have hrew : a + (b - a) = b := by omega
    rw [← hrew]; exact haux (b - a)
  -- Find the unique visit `v0` containing `t_last`
  have hv0_spec := findVisit_spec vStart h0 R t_last (hEnd.symm ▸ ht_lt)
  let v0 := findVisit vStart t_last R
  have hv0_lt : v0 < R := hv0_spec.1
  have hv0_lo : vStart v0 ≤ t_last := hv0_spec.2.1
  have hv0_hi : t_last < vStart (v0 + 1) := hv0_spec.2.2
  have hv0_dir : dirLe d (pos (vStart v0)) j := by
    rw [← ht_eq]
    exact mono_trace_dirLe_of_le hmono hv0_lo ht_lt
  have hex_v : ∃ v, v < R ∧ dirLeBool d (pos (vStart v)) j = true :=
    ⟨v0, hv0_lt, (dirLeBool_eq_true_iff d _ j).mpr hv0_dir⟩
  have hi_spec := lastSat_spec R (fun v => dirLeBool d (pos (vStart v)) j) hex_v
  let i_star := lastSat R (fun v => dirLeBool d (pos (vStart v)) j)
  have hi_lt : i_star < R := hi_spec.1
  have hi_dir : dirLe d (pos (vStart i_star)) j :=
    (dirLeBool_eq_true_iff d _ j).mp hi_spec.2.1
  have hi_max : ∀ v, i_star < v -> v < R -> ¬ dirLe d (pos (vStart v)) j := by
    intro v h1 h2 hdir
    have hf := hi_spec.2.2 v h1 h2
    have ht' := (dirLeBool_eq_true_iff d _ j).mpr hdir
    rw [hf] at ht'; cases ht'
  -- Prove `v0 = i_star`!
  have hv0_eq : v0 = i_star := by
    by_cases hlt1 : i_star < v0
    · exact absurd hv0_dir (hi_max v0 hlt1 hv0_lt)
    · by_cases hlt2 : v0 < i_star
      · exfalso
        have hstep_le : vStart (v0 + 1) ≤ vStart i_star := hvStart_mono (by omega)
        have htl_lt_si : t_last < vStart i_star := by omega
        have hsi_lt_L : vStart i_star < L_steps := by
          have h1 := hInc i_star
          have h2 : vStart (i_star + 1) ≤ vStart R := hvStart_mono (by omega)
          omega
        have hdir_le : dirLe d (pos t_last) (pos (vStart i_star)) :=
          mono_trace_dirLe_of_le hmono (by omega) hsi_lt_L
        rw [ht_eq] at hdir_le
        have hpos_eq : pos (vStart i_star) = j := by
          rcases hmono.1 with rfl | rfl
          · simp only [dirLe, ↓reduceIte] at hdir_le hi_dir; omega
          · simp only [dirLe, show (-1 : Int) ≠ 1 by decide, ↓reduceIte] at hdir_le hi_dir; omega
        exact ht_max (vStart i_star) htl_lt_si hsi_lt_L hpos_eq
      · omega
  refine ⟨ht_lt, ht_eq, ht_max, hi_lt, hi_dir, hi_max, ?_, ?_⟩
  · change vStart i_star ≤ t_last
    rw [← hv0_eq]; exact hv0_lo
  · change t_last < vStart (i_star + 1)
    rw [← hv0_eq]; exact hv0_hi

/-- Full-tape evolution of a secondary tape during a single monotonic epoch. -/
def fullTapeEpoch (initTape : Int -> Bool) (pos : Nat -> Int) (writeVal : Nat -> Bool -> Bool) :
    Nat -> (Int -> Bool)
  | 0 => initTape
  | t + 1 =>
    let tape := fullTapeEpoch initTape pos writeVal t
    let p := pos t
    let w := writeVal t (tape p)
    fun j => if j = p then w else tape j

/-- 1-bit `cur_sym_h` evolution inside controller `z`: keeps `w` across stationary spans
    (even across Tape-1 block crossings!), and reloads `initTape (pos (t + 1))` ONLY on
    a nonzero move `pos (t + 1) != pos t`. -/
def curSymEpoch (initTape : Int -> Bool) (pos : Nat -> Int) (writeVal : Nat -> Bool -> Bool) :
    Nat -> Bool
  | 0 => initTape (pos 0)
  | t + 1 =>
    let cur := curSymEpoch initTape pos writeVal t
    let w := writeVal t cur
    if pos (t + 1) = pos t then w else initTape (pos (t + 1))

private theorem fullTapeEpoch_eq_init_of_unvisited
    (initTape : Int -> Bool) (pos : Nat -> Int) (writeVal : Nat -> Bool -> Bool) :
    ∀ (t : Nat) (j : Int), (∀ u : Nat, u < t -> pos u ≠ j) ->
      fullTapeEpoch initTape pos writeVal t j = initTape j
  | 0, _, _ => rfl
  | t + 1, j, hunv => by
    simp only [fullTapeEpoch]
    have hne : j ≠ pos t := fun heq => hunv t (Nat.lt_succ_self t) heq.symm
    simp only [hne, ↓reduceIte]
    exact fullTapeEpoch_eq_init_of_unvisited initTape pos writeVal t j
      (fun u hu => hunv u (by omega))

/-- **STATIONARY SPAN & 1-BIT `cur_sym_h` EXACTNESS:**
    Under a monotonic epoch trace (`IsMonoUnitTrace pos L_steps d`), maintaining ONLY
    the 1-bit register `cur_sym_h` in controller state `z` (reloading from prior epoch
    `initTape` on nonzero moves and preserving writes across stationary spans) agrees
    bit-for-bit with the true full secondary tape at EVERY step `t < L_steps`! -/
theorem stationary_span_cur_sym_exact
    (initTape : Int -> Bool) (pos : Nat -> Int) (writeVal : Nat -> Bool -> Bool)
    {L_steps : Nat} {d : Int}
    (hmono : IsMonoUnitTrace pos L_steps d) :
    ∀ t : Nat, t < L_steps ->
      curSymEpoch initTape pos writeVal t = fullTapeEpoch initTape pos writeVal t (pos t) := by
  intro t
  induction t with
  | zero =>
    intro _; rfl
  | succ t ih =>
    intro ht
    have hprev := ih (by omega)
    simp only [curSymEpoch, fullTapeEpoch]
    rw [hprev]
    by_cases hstay : pos (t + 1) = pos t
    · simp only [hstay, ↓reduceIte]
    · simp only [hstay, ↓reduceIte]
      symm
      exact fullTapeEpoch_eq_init_of_unvisited initTape pos writeVal t (pos (t + 1))
        (fun u hu => monotonic_step_fresh_cell hmono (by omega) ht hstay)

/-- Concrete 0-axiom witness for Refinement 3's cross-tape boundary edge case:
    Tape 2 moves `0 -> 1` (written interval `[0, 1]`, `pos_last = 1`), then at `t_end - 1 = 1`
    Tape 3 triggers a reversal while Tape 2 steps onto fresh unwritten cell `pos_end = 2`.
    Verifies `2` lies strictly outside `[0, 1]` while `0, 1` lie inside `[0, 1]`. -/
theorem concrete_cross_tape_boundary_pos_last_witness :
    let pos2 : Nat -> Int := fun t => match t with | 0 => 0 | 1 => 1 | _ => 2
    let pos_start := pos2 0
    let pos_last := pos2 1
    let pos_end := pos_last + 1
    pos_start = 0 ∧
    pos_last = 1 ∧
    pos_end = 2 ∧
    (min pos_start pos_last ≤ 0 ∧ 0 ≤ max pos_start pos_last) ∧
    (min pos_start pos_last ≤ 1 ∧ 1 ≤ max pos_start pos_last) ∧
    ¬ (min pos_start pos_last ≤ pos_end ∧ pos_end ≤ max pos_start pos_last) := by
  decide

/-- Concrete 0-axiom witness for multi-visit stationary span AND 1-step reversal epoch:
    - Stationary span: `pos = [0, 1, 1, 1, 2]` split across visits `[0, 1), [1, 2), [2, 4), [4, 5)`;
      for `j = 1`, `lastSat` selects visit `i* = 2` containing final write `t_last = 3`!
    - 1-step epoch: `L_steps = 1`, `pos = [5]`, `R = 1`, `i* = 0`, `t_last = 0`. -/
theorem concrete_stationary_and_1step_epoch_witness :
    let posStat : Nat -> Int := fun t =>
      match t with | 0 => 0 | 1 => 1 | 2 => 1 | 3 => 1 | _ => 2
    let vStartStat : Nat -> Nat := fun v =>
      match v with | 0 => 0 | 1 => 1 | 2 => 2 | 3 => 4 | _ => 5
    let t_last := lastSat 5 (fun t => decide (posStat t = 1))
    let i_star := lastSat 4 (fun v => dirLeBool 1 (posStat (vStartStat v)) 1)
    t_last = 3 ∧
    i_star = 2 ∧
    vStartStat i_star ≤ t_last ∧ t_last < vStartStat (i_star + 1) ∧
    lastSat 1 (fun t => decide ((fun _ : Nat => (5 : Int)) t = 5)) = 0 ∧
    lastSat 1 (fun v => dirLeBool 1 ((fun _ : Nat => (5 : Int)) v) 5) = 0 := by
  decide

/-! ## Section 3: Char-2 Factored Uniqueness (ZERO `P^{(sec)}`), Stack Descent, & Negative Control -/

/-- Point update on a `Fin n`-indexed array. -/
def updateFin {n : Nat} {α : Type} (f : Fin n -> α) (idx : Fin n) (v : α) : Fin n -> α :=
  fun i => if i = idx then v else f i

theorem updateFin_same {n : Nat} {α : Type} (f : Fin n -> α) (idx : Fin n) (v : α) :
    updateFin f idx v idx = v := by
  simp [updateFin]

theorem updateFin_other {n : Nat} {α : Type} (f : Fin n -> α) (idx i : Fin n) (v : α)
    (hne : i ≠ idx) : updateFin f idx v i = f i := by
  simp [updateFin, hne]

/-- Asymmetric secondary-reversal epoch specification:
    - Tape 1 is partitioned into `numB1` blocks of type `Blk1`.
    - Secondary tapes carry ZERO block witnesses in `Y` (`0` secondary block bits!);
      `localVisit` queries a deterministic prior-epoch oracle `priorOracle : Fin numSec -> Int -> Bool`
      (representing `EvalCell_h(e - 1, j)`), which is completely independent of epoch `e`'s guess `Y`.
    - Controller `Ctrl` holds `(q, t, h_1, pos_sec, dir_sec, cur_sym_sec, pos_last_sec, isEpochEnd)`. -/
structure AsymRevEpochSpec where
  numSec : Nat
  numB1 : Nat
  Ctrl : Type
  Blk1 : Type
  decCtrl : DecidableEq Ctrl
  decBlk1 : DecidableEq Blk1
  isEpochEnd : Ctrl -> Bool
  validCtrl : Ctrl -> Bool
  sel1 : Ctrl -> Nat
  localVisit : (Fin numSec -> Int -> Bool) -> Ctrl -> Blk1 -> Ctrl × Blk1

attribute [instance] AsymRevEpochSpec.decCtrl AsymRevEpochSpec.decBlk1

/-- Guard 2 (in-range `sel1` check): controller is syntactically valid and selects
    an in-range Tape-1 block `< numB1`. ZERO secondary block selector needed! -/
def asymInRangeCtrl (M : AsymRevEpochSpec) (z : M.Ctrl) : Bool :=
  M.validCtrl z && decide (M.sel1 z < M.numB1)

theorem asymInRangeCtrl_sel1 {M : AsymRevEpochSpec} {z : M.Ctrl}
    (h : asymInRangeCtrl M z = true) : M.sel1 z < M.numB1 := by
  simp only [asymInRangeCtrl, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2

/-- Global reference state for one monotonic secondary-reversal epoch:
    controller `z` + Tape-1 blocks `A1` (secondary cells come strictly from `priorOracle` + `cur_sym` in `z`). -/
structure AsymRefState (M : AsymRevEpochSpec) where
  z : M.Ctrl
  A1 : Fin M.numB1 -> M.Blk1

/-- One reference visit step with Guard 1 (Epoch-End Terminal Padding freezing `z_out = z`,
    preserving `pos_last_h` and Tape-1 blocks unchanged once `isEpochEnd z = true`). -/
def asymRefStep (M : AsymRevEpochSpec) (oracle : Fin M.numSec -> Int -> Bool)
    (st : AsymRefState M) : AsymRefState M × M.Ctrl :=
  if M.isEpochEnd st.z = true then
    (st, st.z)
  else
    if h1 : M.sel1 st.z < M.numB1 then
      let i : Fin M.numB1 := ⟨M.sel1 st.z, h1⟩
      let res := M.localVisit oracle st.z (st.A1 i)
      (⟨res.1, updateFin st.A1 i res.2⟩, res.1)
    else
      (st, st.z)

/-- Reference multi-visit evolution of length `m` for epoch `e` (transcript `Y : List M.Ctrl`
    contains ONLY controller outputs `z_t` — ZERO secondary block bits!). -/
def asymRefRun (M : AsymRevEpochSpec) (oracle : Fin M.numSec -> Int -> Bool) :
    Nat -> AsymRefState M -> AsymRefState M × List M.Ctrl
  | 0, st => (st, [])
  | m + 1, st =>
    let prev := asymRefRun M oracle m st
    let next := asymRefStep M oracle prev.1
    (next.1, prev.2 ++ [next.2])

theorem asymRefRun_length (M : AsymRevEpochSpec) (oracle : Fin M.numSec -> Int -> Bool)
    (m : Nat) (st : AsymRefState M) :
    (asymRefRun M oracle m st).2.length = m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp [asymRefRun, ih]

/-- Last outgoing controller in a visit transcript `Y : List M.Ctrl` (or `z0` if empty). -/
def asymLastCtrl {Ctrl : Type} (z0 : Ctrl) : List Ctrl -> Ctrl
  | [] => z0
  | z :: zs => asymLastCtrl z zs

theorem asymLastCtrl_append_singleton {Ctrl : Type} (z0 : Ctrl) (pref : List Ctrl) (z : Ctrl) :
    asymLastCtrl z0 (pref ++ [z]) = z := by
  induction pref generalizing z0 with
  | nil => rfl
  | cons x xs ih => exact ih x

/-- Guard 2 check on transcript `Y`: `z0` and every `z_t` in `Y` satisfy `asymInRangeCtrl`. -/
def asymGuardValidY (M : AsymRevEpochSpec) (z0 : M.Ctrl) (Y : List M.Ctrl) : Bool :=
  asymInRangeCtrl M z0 && Y.all (fun z => asymInRangeCtrl M z)

theorem asymGuardValidY_append_singleton (M : AsymRevEpochSpec) (z0 : M.Ctrl)
    (pref : List M.Ctrl) (z : M.Ctrl) :
    asymGuardValidY M z0 (pref ++ [z]) = (asymGuardValidY M z0 pref && asymInRangeCtrl M z) := by
  simp [asymGuardValidY, List.all_append, Bool.and_assoc]

/-- One step of Tape-1 factored replay `P^{(1)}_i` with deterministic prior-epoch oracle
    `EvalCell_{e-1}` and Guard 1 (Epoch-End Terminal Padding freezing `z_out = z_prev`). -/
def asymStepTape1 (M : AsymRevEpochSpec) (oracle : Fin M.numSec -> Int -> Bool)
    (i : Fin M.numB1) (acc : M.Ctrl × M.Blk1 × Bool) (z_out : M.Ctrl) :
    M.Ctrl × M.Blk1 × Bool :=
  let z_prev := acc.1
  let buf := acc.2.1
  let ok := acc.2.2
  if M.sel1 z_prev = i.val then
    if M.isEpochEnd z_prev = true then
      (z_out, buf, ok && decide (z_out = z_prev))
    else
      let res := M.localVisit oracle z_prev buf
      (z_out, res.2, ok && decide (z_out = res.1))
  else
    (z_out, buf, ok)

/-- Tape-1 factored replay `P^{(1)}_i(Y, A1_i)` (the ONLY family of predicates checked;
    ZERO `P^{(sec)}` predicates exist!). -/
def asymReplayTape1 (M : AsymRevEpochSpec) (oracle : Fin M.numSec -> Int -> Bool)
    (z0 : M.Ctrl) (i : Fin M.numB1) (initB1 : M.Blk1) (Y : List M.Ctrl) : M.Blk1 × Bool :=
  let res := Y.foldl (asymStepTape1 M oracle i) (z0, initB1, true)
  (res.2.1, res.2.2)

private theorem foldl_asymStepTape1_fst (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (i : Fin M.numB1)
    (z0 : M.Ctrl) (buf : M.Blk1) (ok : Bool) (Y : List M.Ctrl) :
    (Y.foldl (asymStepTape1 M oracle i) (z0, buf, ok)).1 = asymLastCtrl z0 Y := by
  induction Y generalizing z0 buf ok with
  | nil => rfl
  | cons z zs ih =>
    simp only [List.foldl, asymLastCtrl]
    have hstep : (asymStepTape1 M oracle i (z0, buf, ok) z).1 = z := by
      simp only [asymStepTape1]
      split
      · split <;> rfl
      · rfl
    let next := asymStepTape1 M oracle i (z0, buf, ok) z
    have hnext : next = (z, next.2.1, next.2.2) := Prod.ext hstep (Prod.ext rfl rfl)
    change (zs.foldl (asymStepTape1 M oracle i) next).1 = asymLastCtrl z zs
    rw [hnext]
    exact ih z next.2.1 next.2.2

private theorem asymStepTape1_ok_implies (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (i : Fin M.numB1)
    (acc : M.Ctrl × M.Blk1 × Bool) (z : M.Ctrl)
    (hok : (asymStepTape1 M oracle i acc z).2.2 = true) : acc.2.2 = true := by
  simp only [asymStepTape1] at hok
  split at hok
  · split at hok
    · simp only [Bool.and_eq_true] at hok; exact hok.1
    · simp only [Bool.and_eq_true] at hok; exact hok.1
  · exact hok

private theorem asymRefStep_preserves_inRange (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (st : AsymRefState M)
    (hpres : ∀ z b1, asymInRangeCtrl M z = true -> M.isEpochEnd z = false ->
      asymInRangeCtrl M (M.localVisit oracle z b1).1 = true)
    (hin : asymInRangeCtrl M st.z = true) :
    asymInRangeCtrl M (asymRefStep M oracle st).1.z = true ∧
      (asymRefStep M oracle st).2 = (asymRefStep M oracle st).1.z := by
  unfold asymRefStep
  split
  · exact ⟨hin, rfl⟩
  · rename_i hnt
    have hnt_false : M.isEpochEnd st.z = false := Bool.eq_false_iff.mpr hnt
    have h1 : M.sel1 st.z < M.numB1 := asymInRangeCtrl_sel1 hin
    simp only [h1, ↓reduceDIte]
    exact ⟨hpres st.z _ hin hnt_false, trivial⟩

private theorem asymRefRun_invariants (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (st0 : AsymRefState M)
    (hpres : ∀ z b1, asymInRangeCtrl M z = true -> M.isEpochEnd z = false ->
      asymInRangeCtrl M (M.localVisit oracle z b1).1 = true)
    (hin0 : asymInRangeCtrl M st0.z = true) :
    ∀ m : Nat,
      let st_m := (asymRefRun M oracle m st0).1
      let Y_m := (asymRefRun M oracle m st0).2
      asymInRangeCtrl M st_m.z = true ∧
      asymLastCtrl st0.z Y_m = st_m.z ∧
      asymGuardValidY M st0.z Y_m = true ∧
      (∀ i : Fin M.numB1, asymReplayTape1 M oracle st0.z i (st0.A1 i) Y_m = (st_m.A1 i, true)) := by
  intro m
  induction m with
  | zero =>
    refine ⟨hin0, rfl, ?_, ?_⟩
    · simp [asymGuardValidY, asymRefRun, hin0]
    · intro i; simp [asymReplayTape1, asymRefRun]
  | succ m ih =>
    rcases ih with ⟨hin_m, hlast_m, hguard_m, htap1_m⟩
    let st_m := (asymRefRun M oracle m st0).1
    let Y_m := (asymRefRun M oracle m st0).2
    let stepRes := asymRefStep M oracle st_m
    have hstep_pres := asymRefStep_preserves_inRange M oracle st_m hpres hin_m
    have hlast_next : asymLastCtrl st0.z (Y_m ++ [stepRes.2]) = stepRes.1.z := by
      rw [asymLastCtrl_append_singleton, hstep_pres.2]
    have hguard_next : asymGuardValidY M st0.z (Y_m ++ [stepRes.2]) = true := by
      rw [asymGuardValidY_append_singleton, hguard_m, hstep_pres.2, hstep_pres.1]
      rfl
    have htap1_next : ∀ i : Fin M.numB1,
        asymReplayTape1 M oracle st0.z i (st0.A1 i) (Y_m ++ [stepRes.2]) = (stepRes.1.A1 i, true) := by
      intro i
      unfold asymReplayTape1
      rw [List.foldl_append]
      have hfold_fst := foldl_asymStepTape1_fst M oracle i st0.z (st0.A1 i) true Y_m
      have hfold_snd :
          (Y_m.foldl (asymStepTape1 M oracle i) (st0.z, st0.A1 i, true)).2.1 = st_m.A1 i ∧
          (Y_m.foldl (asymStepTape1 M oracle i) (st0.z, st0.A1 i, true)).2.2 = true := by
        have h := htap1_m i
        unfold asymReplayTape1 at h
        exact ⟨congrArg Prod.fst h, congrArg Prod.snd h⟩
      have hfold_eq :
          Y_m.foldl (asymStepTape1 M oracle i) (st0.z, st0.A1 i, true) = (st_m.z, st_m.A1 i, true) := by
        cases hacc : Y_m.foldl (asymStepTape1 M oracle i) (st0.z, st0.A1 i, true) with
        | mk zacc rest =>
          cases rest with
          | mk bacc okacc =>
            rw [hacc] at hfold_fst hfold_snd
            simp only at hfold_fst hfold_snd
            rw [hfold_fst, hlast_m, hfold_snd.1, hfold_snd.2]
      rw [hfold_eq]
      simp only [List.foldl, stepRes]
      unfold asymRefStep
      by_cases hterm : M.isEpochEnd st_m.z = true
      · simp only [hterm, ↓reduceIte, asymStepTape1]
        by_cases hsel : M.sel1 st_m.z = i.val
        · simp only [hsel, ↓reduceIte, decide_true, Bool.true_and]
        · simp only [hsel, ↓reduceIte]
      · have h1 : M.sel1 st_m.z < M.numB1 := asymInRangeCtrl_sel1 hin_m
        simp only [hterm, Bool.false_eq_true, ↓reduceIte, h1, ↓reduceDIte, asymStepTape1]
        by_cases hsel : M.sel1 st_m.z = i.val
        · simp only [hsel, ↓reduceIte, Fin.eta, updateFin_same, decide_true, Bool.true_and]
        · simp only [hsel, ↓reduceIte]
          have hne : i ≠ ⟨M.sel1 st_m.z, h1⟩ := by
            intro heq
            exact hsel (congrArg Fin.val heq).symm
          rw [updateFin_other _ _ _ _ hne]
    exact ⟨hstep_pres.1, hlast_next, hguard_next, htap1_next⟩

private theorem list_eq_append_singleton {α : Type} {m : Nat} (L : List α)
    (hlen : L.length = m + 1) :
    ∃ (pref : List α) (e : α), pref.length = m ∧ L = pref ++ [e] := by
  induction L generalizing m with
  | nil => simp at hlen
  | cons x xs ih =>
    cases xs with
    | nil =>
      simp only [List.length] at hlen
      have hm0 : m = 0 := by omega
      subst hm0
      exact ⟨[], x, rfl, rfl⟩
    | cons y ys =>
      simp only [List.length] at hlen
      cases m with
      | zero => omega
      | succ m' =>
        have hlen' : (y :: ys).length = m' + 1 := by simp at hlen ⊢; omega
        obtain ⟨pref', e, hplen', heq'⟩ := ih hlen'
        refine ⟨x :: pref', e, ?_, ?_⟩
        · simp [hplen']
        · simp [heq']

/-- **MAIN UNIQUENESS THEOREM (ZERO `P^{(sec)}`, Deterministic Prior-Epoch Oracle):**
    With epochs `0 .. e - 1` fixed so `oracle = EvalCell_{e-1}` is deterministic and
    independent of `Y`, a proposed transcript `Y` (carrying ZERO secondary block bits!)
    satisfies Guard 2 (`asymGuardValidY`) and Tape-1 factored predicates `P^{(1)}_i`
    (with Guard 1 Epoch-End Terminal Padding freezing `pos_last_h`) IF AND ONLY IF
    `Y = Y_true` (`(asymRefRun M oracle m st0).2`)! -/
theorem asym_rev_replay_iff_true_trace (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (st0 : AsymRefState M)
    (hpres : ∀ z b1, asymInRangeCtrl M z = true -> M.isEpochEnd z = false ->
      asymInRangeCtrl M (M.localVisit oracle z b1).1 = true)
    (hin0 : asymInRangeCtrl M st0.z = true) :
    ∀ (m : Nat) (Y : List M.Ctrl), Y.length = m ->
      ((asymGuardValidY M st0.z Y = true ∧
        (∀ i : Fin M.numB1, (asymReplayTape1 M oracle st0.z i (st0.A1 i) Y).2 = true)) ↔
       Y = (asymRefRun M oracle m st0).2) := by
  intro m
  induction m with
  | zero =>
    intro Y hlen
    cases Y with
    | nil =>
      constructor
      · intro _; rfl
      · intro _
        exact ⟨by simp [asymGuardValidY, hin0], fun i => by simp [asymReplayTape1]⟩
    | cons _ _ => simp at hlen
  | succ m ih =>
    intro Y hlen
    constructor
    · rintro ⟨hguard, htap1⟩
      obtain ⟨pref, z, hplen, rfl⟩ := list_eq_append_singleton Y hlen
      rw [asymGuardValidY_append_singleton, Bool.and_eq_true] at hguard
      have htap1_pref : ∀ i : Fin M.numB1,
          (asymReplayTape1 M oracle st0.z i (st0.A1 i) pref).2 = true := by
        intro i
        have hi := htap1 i
        unfold asymReplayTape1 at hi ⊢
        rw [List.foldl_append] at hi
        simp only [List.foldl] at hi
        exact asymStepTape1_ok_implies M oracle i _ z hi
      have hpref_eq : pref = (asymRefRun M oracle m st0).2 :=
        (ih pref hplen).mp ⟨hguard.1, htap1_pref⟩
      subst hpref_eq
      have hinv := asymRefRun_invariants M oracle st0 hpres hin0 m
      rcases hinv with ⟨hin_m, hlast_m, _, htap1_m⟩
      let st_m := (asymRefRun M oracle m st0).1
      let Y_m := (asymRefRun M oracle m st0).2
      have hz_eq : z = (asymRefStep M oracle st_m).2 := by
        have h1 : M.sel1 st_m.z < M.numB1 := asymInRangeCtrl_sel1 hin_m
        let i0 : Fin M.numB1 := ⟨M.sel1 st_m.z, h1⟩
        have htap_i0 := htap1 i0
        unfold asymReplayTape1 at htap_i0
        rw [List.foldl_append] at htap_i0
        have hfold_fst := foldl_asymStepTape1_fst M oracle i0 st0.z (st0.A1 i0) true Y_m
        have hfold_snd :
            (Y_m.foldl (asymStepTape1 M oracle i0) (st0.z, st0.A1 i0, true)).2.1 = st_m.A1 i0 ∧
            (Y_m.foldl (asymStepTape1 M oracle i0) (st0.z, st0.A1 i0, true)).2.2 = true := by
          have h' := htap1_m i0
          unfold asymReplayTape1 at h'
          exact ⟨congrArg Prod.fst h', congrArg Prod.snd h'⟩
        have hfold_eq :
            Y_m.foldl (asymStepTape1 M oracle i0) (st0.z, st0.A1 i0, true) =
              (st_m.z, st_m.A1 i0, true) := by
          cases hacc : Y_m.foldl (asymStepTape1 M oracle i0) (st0.z, st0.A1 i0, true) with
          | mk zacc rest =>
            cases rest with
            | mk bacc okacc =>
              rw [hacc] at hfold_fst hfold_snd
              simp only at hfold_fst hfold_snd
              rw [hfold_fst, hlast_m, hfold_snd.1, hfold_snd.2]
        rw [hfold_eq] at htap_i0
        simp only [List.foldl, asymStepTape1, i0, ↓reduceIte] at htap_i0
        unfold asymRefStep
        by_cases hterm : M.isEpochEnd st_m.z = true
        · simp only [hterm, ↓reduceIte, Bool.true_and, decide_eq_true_eq] at htap_i0 ⊢
          exact htap_i0
        · simp only [hterm, Bool.false_eq_true, ↓reduceIte, h1, ↓reduceDIte,
            Bool.true_and, decide_eq_true_eq] at htap_i0 ⊢
          exact htap_i0
      simp [asymRefRun, st_m, hz_eq]
    · intro heq
      subst heq
      have hinv := asymRefRun_invariants M oracle st0 hpres hin0 (m + 1)
      exact ⟨hinv.2.2.1, fun i => by rw [hinv.2.2.2 i]⟩

/-- Exact Tape-1 checkpoint block outputs on the unique true transcript `Y_true`. -/
theorem asym_rev_replay_buffers_exact (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (st0 : AsymRefState M)
    (hpres : ∀ z b1, asymInRangeCtrl M z = true -> M.isEpochEnd z = false ->
      asymInRangeCtrl M (M.localVisit oracle z b1).1 = true)
    (hin0 : asymInRangeCtrl M st0.z = true) (m : Nat) :
    ∀ i : Fin M.numB1,
      (asymReplayTape1 M oracle st0.z i (st0.A1 i) (asymRefRun M oracle m st0).2).1 =
        (asymRefRun M oracle m st0).1.A1 i := by
  have hinv := asymRefRun_invariants M oracle st0 hpres hin0 m
  intro i
  exact congrArg Prod.fst (hinv.2.2.2 i)

/-- Characteristic-2 (XOR) sum over a list of candidate transcripts. -/
def xorSum {α : Type} (f : α -> Bool) : List α -> Bool
  | [] => false
  | x :: xs => xor (f x) (xorSum f xs)

/-- Duplicate-free list predicate. -/
def nodupList {α : Type} : List α -> Prop
  | [] => True
  | x :: xs => x ∉ xs ∧ nodupList xs

private theorem xorSum_all_false {α : Type} (f : α -> Bool) (L : List α)
    (h : ∀ x, x ∈ L -> f x = false) : xorSum f L = false := by
  induction L with
  | nil => rfl
  | cons x xs ih =>
    simp only [xorSum]
    rw [h x (List.mem_cons_self ..), ih (fun y hy => h y (List.mem_cons_of_mem x hy))]
    rfl

/-- General characteristic-2 unique-witness sum lemma. -/
theorem char2_sum_unique_witness {α : Type} (L : List α) (y_true : α)
    (pred val : α -> Bool)
    (hnodup : nodupList L)
    (hmem : y_true ∈ L)
    (huniq : ∀ y, y ∈ L -> (pred y = true ↔ y = y_true)) :
    xorSum (fun y => pred y && val y) L = val y_true := by
  induction L with
  | nil => cases hmem
  | cons x xs ih =>
    rcases hnodup with ⟨hx_not_mem, hnodup_xs⟩
    simp only [xorSum]
    rcases List.mem_cons.mp hmem with rfl | hmem_xs
    · have hpx : pred y_true = true := (huniq y_true (List.mem_cons_self ..)).mpr rfl
      have htail : xorSum (fun y => pred y && val y) xs = false := by
        apply xorSum_all_false
        intro y hy
        have hne : y ≠ y_true := fun heq => hx_not_mem (heq ▸ hy)
        have hp_false : pred y = false := by
          cases hp : pred y with
          | false => rfl
          | true => exact absurd ((huniq y (List.mem_cons_of_mem y_true hy)).mp hp) hne
        rw [hp_false]; rfl
      rw [hpx, Bool.true_and, htail, Bool.xor_false]
    · have hne : x ≠ y_true := fun heq => hx_not_mem (heq ▸ hmem_xs)
      have hpx : pred x = false := by
        cases hp : pred x with
        | false => rfl
        | true => exact absurd ((huniq x (List.mem_cons_self ..)).mp hp) hne
      rw [hpx, Bool.false_and, Bool.false_xor]
      exact ih hnodup_xs hmem_xs (fun y hy => huniq y (List.mem_cons_of_mem x hy))

/-- **CHARACTERISTIC-2 UNIQUE WITNESS SUM FOR ASYMMETRIC REVERSAL REPLAY (ZERO `P^{(sec)}`):**
    Summing `(guardValidY && prod_{blk} P^{(1)}_{blk}) * val(Y)` over `GF(2)` across any
    duplicate-free candidate set `L` of length-`m` transcripts containing `Y_true`
    recovers `val(Y_true)` with ZERO mod-2 cancellations and ZERO secondary block witnesses! -/
theorem asym_rev_char2_sum_unique_witness (M : AsymRevEpochSpec)
    (oracle : Fin M.numSec -> Int -> Bool) (st0 : AsymRefState M)
    (hpres : ∀ z b1, asymInRangeCtrl M z = true -> M.isEpochEnd z = false ->
      asymInRangeCtrl M (M.localVisit oracle z b1).1 = true)
    (hin0 : asymInRangeCtrl M st0.z = true)
    (m : Nat) (L : List (List M.Ctrl)) (val : List M.Ctrl -> Bool)
    (hnodup : nodupList L)
    (hlen : ∀ Y, Y ∈ L -> Y.length = m)
    (hmem : (asymRefRun M oracle m st0).2 ∈ L) :
    xorSum (fun Y =>
      asymGuardValidY M st0.z Y &&
        allFin (fun i : Fin M.numB1 => (asymReplayTape1 M oracle st0.z i (st0.A1 i) Y).2) &&
        val Y) L =
      val (asymRefRun M oracle m st0).2 := by
  let pred : List M.Ctrl -> Bool := fun Y =>
    asymGuardValidY M st0.z Y &&
      allFin (fun i : Fin M.numB1 => (asymReplayTape1 M oracle st0.z i (st0.A1 i) Y).2)
  have huniq : ∀ Y, Y ∈ L -> (pred Y = true ↔ Y = (asymRefRun M oracle m st0).2) := by
    intro Y hYL
    dsimp only [pred]
    rw [Bool.and_eq_true, allFin_eq_true_iff]
    exact asym_rev_replay_iff_true_trace M oracle st0 hpres hin0 m Y (hlen Y hYL)
  exact char2_sum_unique_witness L (asymRefRun M oracle m st0).2 pred val hnodup hmem huniq

/-- Active nested cross-epoch call stack where each cross-epoch invocation
    (`P^{(1)}_e -> EvalCell(e-1)`, `A^{(1)}_{e,0} -> A^{(1)}_{e-1, E_cap}`,
     `EvalCell(e) -> EvalCell(e-1)`) strictly decreases the epoch index `e`. -/
inductive StrictDescStack : List Nat -> Prop where
  | nil : StrictDescStack []
  | single (e : Nat) : StrictDescStack [e]
  | cons {e e' : Nat} {es : List Nat} (hlt : e' < e)
      (hrest : StrictDescStack (e' :: es)) : StrictDescStack (e :: e' :: es)

private theorem strictDescStack_tail_lt :
    ∀ {e : Nat} {es : List Nat}, StrictDescStack (e :: es) -> ∀ x, x ∈ es -> x < e
  | _, [], _, _, hx => by cases hx
  | e, e' :: rest, .cons hlt hrest, x, hx => by
    rcases List.mem_cons.mp hx with rfl | hmem
    · exact hlt
    · have hsub := strictDescStack_tail_lt hrest x hmem
      omega

/-- **EPOCH STACK STRICT DESCENT (`e` APPEARS AT MOST ONCE ON STACK):**
    Every valid nested cross-epoch call stack has strictly decreasing epoch indices
    and NO duplicate epoch (`nodupList`), so each epoch `e in {0, ..., r}` holds at most
    ONE live frame `(B_work, u_e, stack_e)` on the call stack simultaneously! -/
theorem epoch_stack_strictly_decreasing_e :
    ∀ {st : List Nat}, StrictDescStack st -> nodupList st
  | [], _ => trivial
  | [_], _ => ⟨by simp, trivial⟩
  | e :: e' :: rest, h => by
    have hlt_all := strictDescStack_tail_lt h
    have hnotmem : e ∉ e' :: rest := fun hm => Nat.lt_irrefl e (hlt_all e hm)
    cases h with
    | cons _ hrest =>
      exact ⟨hnotmem, epoch_stack_strictly_decreasing_e hrest⟩

/-- Maximum active nested-epoch stack depth bounded by `r + 1` whenever top epoch `<= r`. -/
theorem nested_epoch_stack_depth_le_r_plus_1 :
    ∀ {st : List Nat} {r : Nat}, StrictDescStack st -> (∀ e, e ∈ st -> e ≤ r) ->
      st.length ≤ r + 1
  | [], _, _, _ => Nat.zero_le _
  | [_], _, _, _ => Nat.le_add_left 1 _
  | e :: e' :: rest, r, .cons hlt hrest, hbound => by
    have he_le : e ≤ r := hbound e (List.mem_cons_self ..)
    have hr_pos : 0 < r := by omega
    have hbound' : ∀ x, x ∈ e' :: rest -> x ≤ r - 1 := by
      intro x hx
      have hlt_x := strictDescStack_tail_lt (.cons hlt hrest) x hx
      omega
    have hsub := nested_epoch_stack_depth_le_r_plus_1 hrest hbound'
    simp only [List.length] at hsub ⊢
    omega

/-- **SHARP NEGATIVE CONTROL (`nonmonotonic_t2_stale_read_corrupts`, 0 axioms):**
    If Tape 2 reverses inside epoch 0 (`pos = [0, 1, 0]`, violating `c_max = 1`),
    step 0 writes `true` to cell `0` (over initial `false`), step 1 steps to cell `1`,
    and step 2 returns to cell `0`. The true TM reads `true` at step 2, whereas
    reloading from `EvalCell_2(e - 1, 0)` returns stale `false` — strictly corrupting
    both the step-2 read and the final cell-0 write! -/
theorem nonmonotonic_t2_stale_read_corrupts :
    let initTape : Int -> Bool := fun _ => false
    let revPos : Nat -> Int := fun t => match t with | 0 => 0 | 1 => 1 | _ => 0
    let writeVal : Nat -> Bool -> Bool := fun _ b => !b
    let trueReadStep2 := fullTapeEpoch initTape revPos writeVal 2 (revPos 2)
    let staleReadStep2 := curSymEpoch initTape revPos writeVal 2
    let trueFinalCell0 := fullTapeEpoch initTape revPos writeVal 3 0
    let staleFinalCell0 := writeVal 2 staleReadStep2
    revPos 0 = 0 ∧ revPos 1 = 1 ∧ revPos 2 = 0 ∧
    trueReadStep2 = true ∧
    staleReadStep2 = false ∧
    trueReadStep2 ≠ staleReadStep2 ∧
    trueFinalCell0 = false ∧
    staleFinalCell0 = true ∧
    trueFinalCell0 ≠ staleFinalCell0 := by
  decide

end Wall2N26
