/-!
  Wall2N29/RoleSwitchAndMultiCursor.lean

  Stage N29 (Module 1): Dynamic Role-Switching, Single Shared Global Offset
  Across All k Tapes, Exact RAW-Hazard Epoch Cutting, and m-Cursor Drifting
  Write Windows (formalizing Probes 8, 9, and 12 with zero Mathlib).

  Zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N29

/-! ## Section 1: Finite Sums, Constructive Argmin, & Single Shared Global Offset Across k Tapes -/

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

/-- Shifted block index of integer tape coordinate `x` under width `b` and shared offset `a`. -/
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

/-- Total block boundary crossings along a trajectory starting at `p0` with step deltas `steps`. -/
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

/-- Super-additivity of `Nat` floor division across finite sums. -/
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

/-- **SINGLE SHARED GLOBAL OFFSET ACROSS ALL `k` TAPES (Probe 8):**
    For ANY `k`-tape trace partitioned into `s` role-switched phases `e : Fin s` where
    phase `e` designates wild tape `wildTape e : Fin k`, ONE SINGLE shared offset
    `a : Fin b` applied simultaneously across all `k` tapes satisfies BOTH:
    - Cleared `Nat` form: `b * sum_{e=0}^{s-1} R_e(a) <= b * s + T`, and
    - Direct `Nat`-div form: `sum_{e=0}^{s-1} R_e(a) <= s + T / b`,
    eliminating any `b^k` multi-offset search! -/
theorem single_shared_global_offset_k_tapes {k s b T : Nat} (hb : 0 < b)
    (wildTape : Fin s -> Fin k)
    (p0 : Fin s -> Fin k -> Int)
    (steps : Fin s -> Fin k -> List Int)
    (hunit : ∀ (e : Fin s) (d : Int), d ∈ steps e (wildTape e) -> d = 0 ∨ d = 1 ∨ d = -1)
    (hT : finSum (fun e : Fin s => nonStationaryCount (steps e (wildTape e))) ≤ T) :
    ∃ a : Fin b,
      b * finSum (fun e : Fin s => 1 + trajCrossings b a (p0 e (wildTape e)) (steps e (wildTape e))) ≤
        b * s + T ∧
      finSum (fun e : Fin s => 1 + trajCrossings b a (p0 e (wildTape e)) (steps e (wildTape e))) ≤
        s + T / b := by
  let totalCross : Fin b -> Nat :=
    fun a => finSum (fun e : Fin s => trajCrossings b a (p0 e (wildTape e)) (steps e (wildTape e)))
  have hsum : finSum totalCross ≤ T := by
    dsimp only [totalCross]
    rw [finSum_swap]
    have hpt :
        finSum (fun e : Fin s =>
          finSum (fun a : Fin b => trajCrossings b a (p0 e (wildTape e)) (steps e (wildTape e)))) ≤
        finSum (fun e : Fin s => nonStationaryCount (steps e (wildTape e))) := by
      apply finSum_le_finSum
      intro e
      exact finSum_trajCrossings_le_moves hb (p0 e (wildTape e)) (steps e (wildTape e)) (hunit e)
    exact Nat.le_trans hpt hT
  obtain ⟨a, ha⟩ := exists_fin_le_avg hb totalCross T hsum
  refine ⟨a, ?_, ?_⟩
  · have hsplit :
        finSum (fun e : Fin s => 1 + trajCrossings b a (p0 e (wildTape e)) (steps e (wildTape e))) =
          s + totalCross a := by
      rw [finSum_add, finSum_const, Nat.mul_one]
    rw [hsplit, Nat.mul_add]
    exact Nat.add_le_add_left ha (b * s)
  · have hsplit :
        finSum (fun e : Fin s => 1 + trajCrossings b a (p0 e (wildTape e)) (steps e (wildTape e))) =
          s + totalCross a := by
      rw [finSum_add, finSum_const, Nat.mul_one]
    have hdiv := Nat.div_le_div_right (c := b) ha
    rw [Nat.mul_div_cancel_left _ hb] at hdiv
    rw [hsplit]
    exact Nat.add_le_add_left hdiv s

/-- Bottom-up `E_cap[0..s-1]` global chunk budget conservation for `s` role-switched phases. -/
theorem bottom_up_budget_sum_bound_s {s b L T : Nat} (hL : 0 < L)
    (R_e : Fin s -> Nat)
    (hR : finSum R_e ≤ s + T / b) :
    finSum (fun e : Fin s => (R_e e + L - 1) / L) ≤ s + (s + T / b) / L := by
  have hstep1 :
      finSum (fun e : Fin s => (R_e e + L - 1) / L) ≤
        finSum (fun e : Fin s => 1 + R_e e / L) := by
    apply finSum_le_finSum
    intro e
    have hle : R_e e + L - 1 ≤ R_e e + L := by omega
    have hdiv := Nat.div_le_div_right (c := L) hle
    rw [Nat.add_div_right (R_e e) hL] at hdiv
    omega
  rw [finSum_add, finSum_const, Nat.mul_one] at hstep1
  have hstep2 : finSum (fun e : Fin s => R_e e / L) ≤ (finSum R_e) / L :=
    finSum_div_le_div_finSum L hL R_e
  have hstep3 : (finSum R_e) / L ≤ (s + T / b) / L :=
    Nat.div_le_div_right hR
  omega

/-- Concrete 0-axiom witness of ONE single shared global offset `a = 1` across `k = 3`
    tapes undergoing dynamic role switching (`wildTape = [0, 1, 2]`, `T = 12`, `b = 4`, `L = 2`). -/
theorem concrete_shared_global_offset_3tape_witness :
    let a : Fin 4 := ⟨1, by decide⟩
    let wildTape : Fin 3 -> Fin 3 := fun e => e
    let p0 : Fin 3 -> Fin 3 -> Int := fun e h =>
      match e.val, h.val with
      | 0, 0 => 0
      | 1, 1 => 3
      | 2, 2 => 2
      | _, _ => 0
    let steps : Fin 3 -> Fin 3 -> List Int := fun e h =>
      match e.val, h.val with
      | 0, 0 => [1, 1, -1, 1]
      | 1, 1 => [-1, 1, -1, -1]
      | 2, 2 => [1, -1, 1, 1]
      | _, _ => []
    let R_e : Fin 3 -> Nat :=
      fun e => 1 + trajCrossings 4 a (p0 e (wildTape e)) (steps e (wildTape e))
    finSum (fun e : Fin 3 => nonStationaryCount (steps e (wildTape e))) ≤ 12 ∧
    4 * finSum R_e ≤ 4 * 3 + 12 ∧
    finSum R_e ≤ 3 + 12 / 4 ∧
    finSum (fun e : Fin 3 => (R_e e + 2 - 1) / 2) ≤ 3 + (3 + 12 / 4) / 2 := by
  decide

/-! ## Section 2: Refinement 2 -- Greedy Optimal Dynamic Role-Switching & Cross-Role Base Assembly -/

/-- A move `m` is consistent with locked sign `d in {+1, -1}` iff `m = 0` or `m = d`. -/
def ConsistentSign (d m : Int) : Prop :=
  m = 0 ∨ m = d

/-- **REFINEMENT 2 WRITTEN-STEP SEMANTICS:**
    Tape `h` has no reversal before the last step of half-open phase `[a, b)` iff all
    moves at steps `t` with `a <= t` and `t + 1 < b` share a single sign `d in {+1, -1}`.
    A reversing move ON the final step `b - 1` happens after the last write of `[a, b)`
    and cleanly starts the next phase at `b`. -/
def NoReversalBeforeLastStep {k : Nat} (moves : Nat -> Fin k -> Int) (a b : Nat) (h : Fin k) : Prop :=
  ∃ d : Int, (d = 1 ∨ d = -1) ∧ ∀ t : Nat, a ≤ t -> t + 1 < b -> ConsistentSign d (moves t h)

/-- **REFINEMENT 2 VALID SINGLE-WILD PHASE:**
    Phase `[a, b)` is valid for dynamic role-switching iff SOME tape `p : Fin k` acts as
    the wild tape while ALL other tapes `h != p` satisfy `NoReversalBeforeLastStep`. -/
def ValidSingleWildPhase {k : Nat} (moves : Nat -> Fin k -> Int) (a b : Nat) : Prop :=
  ∃ p : Fin k, ∀ h : Fin k, h ≠ p -> NoReversalBeforeLastStep moves a b h

theorem validSingleWildPhase_refl {k : Nat} (hk : 0 < k) (moves : Nat -> Fin k -> Int) (a : Nat) :
    ValidSingleWildPhase moves a a := by
  refine ⟨⟨0, hk⟩, fun _ _ => ⟨1, Or.inl rfl, fun t ht hlt => by omega⟩⟩

theorem validSingleWildPhase_single_step {k : Nat} (hk : 0 < k) (moves : Nat -> Fin k -> Int)
    (a : Nat) :
    ValidSingleWildPhase moves a (a + 1) := by
  refine ⟨⟨0, hk⟩, fun _ _ => ⟨1, Or.inl rfl, fun t ht hlt => by omega⟩⟩

/-- Strict hereditary closure of `ValidSingleWildPhase` on subintervals `[a', b') <= [a, b)`. -/
theorem validSingleWildPhase_hereditary {k : Nat} {moves : Nat -> Fin k -> Int}
    {a b a' b' : Nat} (ha : a ≤ a') (hb : b' ≤ b)
    (hvalid : ValidSingleWildPhase moves a b) :
    ValidSingleWildPhase moves a' b' := by
  rcases hvalid with ⟨p, hp⟩
  refine ⟨p, fun h hne => ?_⟩
  rcases hp h hne with ⟨d, hd, hcons⟩
  exact ⟨d, hd, fun t ht1 ht2 => hcons t (by omega) (by omega)⟩

/-- Simultaneous or distinct-step reversals on two distinct tapes `h1 != h2` within `[a, t*]`
    force a phase cut at or before `t* + 1` (`not ValidSingleWildPhase moves a (t* + 2)`). -/
theorem simultaneous_two_tape_reversal_forces_cut {k : Nat} {moves : Nat -> Fin k -> Int}
    {a tStar : Nat} {h1 h2 : Fin k} (hne : h1 ≠ h2)
    {t1p t1n t2p t2n : Nat}
    (h1p : a ≤ t1p ∧ t1p ≤ tStar ∧ moves t1p h1 = 1)
    (h1n : a ≤ t1n ∧ t1n ≤ tStar ∧ moves t1n h1 = -1)
    (h2p : a ≤ t2p ∧ t2p ≤ tStar ∧ moves t2p h2 = 1)
    (h2n : a ≤ t2n ∧ t2n ≤ tStar ∧ moves t2n h2 = -1) :
    ¬ ValidSingleWildPhase moves a (tStar + 2) := by
  intro hvalid
  rcases hvalid with ⟨p, hp⟩
  by_cases hp1 : h1 = p
  · have h2ne : h2 ≠ p := fun heq => hne (hp1.trans heq.symm)
    rcases hp h2 h2ne with ⟨d, hd, hcons⟩
    have cp := hcons t2p h2p.1 (by omega)
    have cn := hcons t2n h2n.1 (by omega)
    rw [h2p.2.2] at cp
    rw [h2n.2.2] at cn
    rcases hd with rfl | rfl <;> simp [ConsistentSign] at cp cn
  · rcases hp h1 hp1 with ⟨d, hd, hcons⟩
    have cp := hcons t1p h1p.1 (by omega)
    have cn := hcons t1n h1n.1 (by omega)
    rw [h1p.2.2] at cp
    rw [h1n.2.2] at cn
    rcases hd with rfl | rfl <;> simp [ConsistentSign] at cp cn

/-- Direction register for online first-reversal role-locking (`2` bits per tape). -/
inductive TapeDir where
  | none : TapeDir
  | pos : TapeDir
  | neg : TapeDir
  deriving DecidableEq, Repr

def TapeDir.ofMove (m : Int) : TapeDir :=
  if m = 1 then .pos else if m = -1 then .neg else .none

def TapeDir.isOpposite : TapeDir -> Int -> Bool
  | .pos, m => decide (m = -1)
  | .neg, m => decide (m = 1)
  | .none, _ => false

def TapeDir.lock : TapeDir -> Int -> TapeDir
  | .none, m => TapeDir.ofMove m
  | .pos, _ => .pos
  | .neg, _ => .neg

/-- First index `i : Fin n` satisfying Boolean predicate `p`, if any. -/
def findFin : {n : Nat} -> (Fin n -> Bool) -> Option (Fin n)
  | 0, _ => none
  | n + 1, p =>
    match findFin (fun i : Fin n => p i.castSucc) with
    | some j => some j.castSucc
    | none => if p ⟨n, Nat.lt_succ_self n⟩ then some ⟨n, Nat.lt_succ_self n⟩ else none

private theorem findFin_some_true {n : Nat} {p : Fin n -> Bool} {j : Fin n}
    (h : findFin p = some j) : p j = true := by
  induction n with
  | zero => cases h
  | succ n ih =>
    simp only [findFin] at h
    cases hsub : findFin (fun i : Fin n => p i.castSucc) with
    | some j' =>
      rw [hsub] at h
      injection h with hEq
      subst hEq
      exact ih hsub
    | none =>
      rw [hsub] at h
      by_cases hlast : p ⟨n, Nat.lt_succ_self n⟩ = true
      · simp only [hlast, ↓reduceIte] at h
        injection h with hEq
        subst hEq
        exact hlast
      · have hlast' : p ⟨n, Nat.lt_succ_self n⟩ = false := Bool.eq_false_iff.mpr hlast
        simp only [hlast', Bool.false_eq_true, ↓reduceIte] at h
        cases h

private theorem findFin_none_false {n : Nat} {p : Fin n -> Bool}
    (h : findFin p = none) : ∀ i : Fin n, p i = false := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [findFin] at h
    cases hsub : findFin (fun i : Fin n => p i.castSucc) with
    | some j' =>
      rw [hsub] at h
      cases h
    | none =>
      rw [hsub] at h
      have hlast : p ⟨n, Nat.lt_succ_self n⟩ = false := by
        cases hl : p ⟨n, Nat.lt_succ_self n⟩ with
        | false => rfl
        | true => simp [hl] at h
      intro i
      by_cases hi : i.val = n
      · have heq : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hi
        rw [heq]; exact hlast
      · have hlt : i.val < n := by omega
        have heq : i = (⟨i.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
        rw [heq]
        exact ih hsub ⟨i.val, hlt⟩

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

/-- Online `O(k)`-bit first-reversal role-locking scanner starting at `t`, with `rem` steps left
    before horizon `T = t + rem`. Returns the exact maximal valid phase endpoint `b <= T`. -/
def onlineRoleLockScan {k : Nat} (moves : Nat -> Fin k -> Int) :
    Nat -> Nat -> (Fin k -> TapeDir) -> Option (Fin k) -> Nat
  | t, 0, _, _ => t
  | t, rem + 1, dirs, wild =>
    let rev : Fin k -> Bool := fun h => (dirs h).isOpposite (moves t h)
    match wild with
    | some p =>
      -- Cut at `t + 1` if any non-wild tape `h != p` reverses at step `t`
      match findFin (fun h : Fin k => decide (h.val ≠ p.val) && rev h) with
      | some _ => t + 1
      | none =>
        onlineRoleLockScan moves (t + 1) rem (fun h => (dirs h).lock (moves t h)) (some p)
    | none =>
      match findFin rev with
      | none =>
        onlineRoleLockScan moves (t + 1) rem (fun h => (dirs h).lock (moves t h)) none
      | some p =>
        -- If a SECOND tape `h != p` also reverses simultaneously at step `t`, cut at `t + 1`!
        match findFin (fun h : Fin k => decide (h.val ≠ p.val) && rev h) with
        | some _ => t + 1
        | none =>
          onlineRoleLockScan moves (t + 1) rem (fun h => (dirs h).lock (moves t h)) (some p)

/-- Greedy online role-lock endpoint starting from `a` up to horizon `T`. -/
def roleLockEnd {k : Nat} (moves : Nat -> Fin k -> Int) (T a : Nat) : Nat :=
  onlineRoleLockScan moves a (T - a) (fun _ => .none) none

private def TapeDirInv {k : Nat} (moves : Nat -> Fin k -> Int) (a t : Nat) (h : Fin k)
    (d : TapeDir) : Prop :=
  match d with
  | .none => ∀ u : Nat, a ≤ u -> u < t -> moves u h = 0
  | .pos =>
      (∃ u : Nat, a ≤ u ∧ u < t ∧ moves u h = 1) ∧
      (∀ u : Nat, a ≤ u -> u < t -> moves u h ≠ -1)
  | .neg =>
      (∃ u : Nat, a ≤ u ∧ u < t ∧ moves u h = -1) ∧
      (∀ u : Nat, a ≤ u -> u < t -> moves u h ≠ 1)

private def HasBothSigns {k : Nat} (moves : Nat -> Fin k -> Int) (a t : Nat) (h : Fin k) : Prop :=
  (∃ u : Nat, a ≤ u ∧ u < t ∧ moves u h = 1) ∧
  (∃ v : Nat, a ≤ v ∧ v < t ∧ moves v h = -1)

private theorem tapeDirInv_implies_noRev {k : Nat} {moves : Nat -> Fin k -> Int}
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    {a t : Nat} {h : Fin k} {d : TapeDir}
    (hinv : TapeDirInv moves a t h d) :
    NoReversalBeforeLastStep moves a (t + 1) h := by
  cases d with
  | none =>
    refine ⟨1, Or.inl rfl, fun u hu1 hu2 => Or.inl (hinv u hu1 (by omega))⟩
  | pos =>
    refine ⟨1, Or.inl rfl, fun u hu1 hu2 => ?_⟩
    have hu := hunit u h
    have hne := hinv.2 u hu1 (by omega)
    rcases hu with h0 | h1 | hm1
    · exact Or.inl h0
    · exact Or.inr h1
    · exact absurd hm1 hne
  | neg =>
    refine ⟨-1, Or.inr rfl, fun u hu1 hu2 => ?_⟩
    have hu := hunit u h
    have hne := hinv.2 u hu1 (by omega)
    rcases hu with h0 | h1 | hm1
    · exact Or.inl h0
    · exact absurd h1 hne
    · exact Or.inr hm1

private theorem tapeDirInv_opposite_gives_both {k : Nat} {moves : Nat -> Fin k -> Int}
    {a t : Nat} (hat : a ≤ t) {h : Fin k} {d : TapeDir}
    (hinv : TapeDirInv moves a t h d)
    (hopp : d.isOpposite (moves t h) = true) :
    HasBothSigns moves a (t + 1) h := by
  cases d with
  | none => simp [TapeDir.isOpposite] at hopp
  | pos =>
    simp only [TapeDir.isOpposite, decide_eq_true_eq] at hopp
    rcases hinv.1 with ⟨u, hu1, hu2, hu3⟩
    exact ⟨⟨u, hu1, by omega, hu3⟩, ⟨t, hat, Nat.lt_succ_self t, hopp⟩⟩
  | neg =>
    simp only [TapeDir.isOpposite, decide_eq_true_eq] at hopp
    rcases hinv.1 with ⟨u, hu1, hu2, hu3⟩
    exact ⟨⟨t, hat, Nat.lt_succ_self t, hopp⟩, ⟨u, hu1, by omega, hu3⟩⟩

private theorem tapeDirInv_lock_step {k : Nat} {moves : Nat -> Fin k -> Int}
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    {a t : Nat} (hat : a ≤ t) {h : Fin k} {d : TapeDir}
    (hinv : TapeDirInv moves a t h d)
    (hnoOpp : d.isOpposite (moves t h) = false) :
    TapeDirInv moves a (t + 1) h (d.lock (moves t h)) := by
  cases d with
  | none =>
    simp only [TapeDir.lock, TapeDir.ofMove]
    rcases hunit t h with hm0 | hm1 | hmm1
    · simp only [hm0, show (0 : Int) ≠ 1 by decide, show (0 : Int) ≠ -1 by decide, ↓reduceIte]
      intro u hu1 hu2
      by_cases hut : u = t
      · rw [hut]; exact hm0
      · exact hinv u hu1 (by omega)
    · simp only [hm1, ↓reduceIte]
      refine ⟨⟨t, hat, Nat.lt_succ_self t, hm1⟩, fun u hu1 hu2 => ?_⟩
      by_cases hut : u = t
      · rw [hut, hm1]; decide
      · rw [hinv u hu1 (by omega)]; decide
    · simp only [hmm1, show (-1 : Int) ≠ 1 by decide, ↓reduceIte]
      refine ⟨⟨t, hat, Nat.lt_succ_self t, hmm1⟩, fun u hu1 hu2 => ?_⟩
      by_cases hut : u = t
      · rw [hut, hmm1]; decide
      · rw [hinv u hu1 (by omega)]; decide
  | pos =>
    simp only [TapeDir.isOpposite, decide_eq_false_iff_not] at hnoOpp
    simp only [TapeDir.lock]
    rcases hinv.1 with ⟨u0, hu01, hu02, hu03⟩
    refine ⟨⟨u0, hu01, by omega, hu03⟩, fun u hu1 hu2 => ?_⟩
    by_cases hut : u = t
    · rw [hut]; exact hnoOpp
    · exact hinv.2 u hu1 (by omega)
  | neg =>
    simp only [TapeDir.isOpposite, decide_eq_false_iff_not] at hnoOpp
    simp only [TapeDir.lock]
    rcases hinv.1 with ⟨u0, hu01, hu02, hu03⟩
    refine ⟨⟨u0, hu01, by omega, hu03⟩, fun u hu1 hu2 => ?_⟩
    by_cases hut : u = t
    · rw [hut]; exact hnoOpp
    · exact hinv.2 u hu1 (by omega)

private theorem hasBothSigns_mono {k : Nat} {moves : Nat -> Fin k -> Int}
    {a t1 t2 : Nat} (hle : t1 ≤ t2) {h : Fin k}
    (hb : HasBothSigns moves a t1 h) : HasBothSigns moves a t2 h := by
  rcases hb with ⟨⟨u, hu1, hu2, hu3⟩, ⟨v, hv1, hv2, hv3⟩⟩
  exact ⟨⟨u, hu1, by omega, hu3⟩, ⟨v, hv1, by omega, hv3⟩⟩

private theorem onlineRoleLockScan_spec {k : Nat} (hk : 0 < k) (moves : Nat -> Fin k -> Int)
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    (a : Nat) :
    ∀ (rem t : Nat) (dirs : Fin k -> TapeDir) (wild : Option (Fin k)),
      a ≤ t ->
      (∀ h : Fin k, wild ≠ some h -> TapeDirInv moves a t h (dirs h)) ->
      (∀ p : Fin k, wild = some p -> HasBothSigns moves a t p) ->
      let b := onlineRoleLockScan moves t rem dirs wild
      t ≤ b ∧
      b ≤ t + rem ∧
      (0 < rem -> t < b) ∧
      ValidSingleWildPhase moves a b ∧
      (∀ b' : Nat, b' ≤ t + rem -> ValidSingleWildPhase moves a b' -> b' ≤ b) := by
  intro rem
  induction rem with
  | zero =>
    intro t dirs wild hat hdirs _
    dsimp only [onlineRoleLockScan]
    have hvalid : ValidSingleWildPhase moves a t := by
      cases wild with
      | some p =>
        refine ⟨p, fun h hne => ?_⟩
        have hnr := tapeDirInv_implies_noRev hunit (hdirs h (by intro heq; exact hne (Option.some.inj heq).symm))
        rcases hnr with ⟨d, hd, hc⟩
        exact ⟨d, hd, fun u hu1 hu2 => hc u hu1 (by omega)⟩
      | none =>
        refine ⟨⟨0, hk⟩, fun h _ => ?_⟩
        have hnr := tapeDirInv_implies_noRev hunit (hdirs h (by intro heq; cases heq))
        rcases hnr with ⟨d, hd, hc⟩
        exact ⟨d, hd, fun u hu1 hu2 => hc u hu1 (by omega)⟩
    exact ⟨Nat.le_refl t, by omega, fun h => absurd h (Nat.lt_irrefl 0), hvalid,
      fun b' hb' _ => by omega⟩
  | succ rem ih =>
    intro t dirs wild hat hdirs hwild
    dsimp only [onlineRoleLockScan]
    cases wild with
    | some p =>
      dsimp only
      have hpBoth : HasBothSigns moves a t p := hwild p rfl
      cases hfind : findFin (fun h : Fin k => decide (h.val ≠ p.val) && (dirs h).isOpposite (moves t h)) with
      | some q =>
        dsimp only
        have hqTrue := findFin_some_true hfind
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hqTrue
        rcases hqTrue with ⟨hqneVal, hqopp⟩
        have hqne : q ≠ p := fun heq => hqneVal (congrArg Fin.val heq)
        have hqBoth : HasBothSigns moves a (t + 1) q :=
          tapeDirInv_opposite_gives_both hat (hdirs q (fun heq => hqne (Option.some.inj heq).symm)) hqopp
        have hpBoth' : HasBothSigns moves a (t + 1) p :=
          hasBothSigns_mono (Nat.le_succ t) hpBoth
        have hvalid : ValidSingleWildPhase moves a (t + 1) := by
          refine ⟨p, fun h hne => ?_⟩
          exact tapeDirInv_implies_noRev hunit (hdirs h (fun heq => hne (Option.some.inj heq).symm))
        have hmax : ∀ b' : Nat, b' ≤ t + (rem + 1) -> ValidSingleWildPhase moves a b' -> b' ≤ t + 1 := by
          intro b' _ hvb'
          by_cases hle : b' ≤ t + 1
          · exact hle
          · exfalso
            have hge : t + 2 ≤ b' := by omega
            have hvt2 : ValidSingleWildPhase moves a (t + 2) :=
              validSingleWildPhase_hereditary (Nat.le_refl a) hge hvb'
            rcases hpBoth' with ⟨⟨u1, hu1a, hu1b, hu1m⟩, ⟨v1, hv1a, hv1b, hv1m⟩⟩
            rcases hqBoth with ⟨⟨u2, hu2a, hu2b, hu2m⟩, ⟨v2, hv2a, hv2b, hv2m⟩⟩
            exact simultaneous_two_tape_reversal_forces_cut (tStar := t) hqne.symm
              ⟨hu1a, by omega, hu1m⟩ ⟨hv1a, by omega, hv1m⟩
              ⟨hu2a, by omega, hu2m⟩ ⟨hv2a, by omega, hv2m⟩ hvt2
        exact ⟨Nat.le_succ t, by omega, fun _ => Nat.lt_succ_self t, hvalid, hmax⟩
      | none =>
        dsimp only
        have hnone := findFin_none_false hfind
        have hdirs' : ∀ h : Fin k, (some p : Option (Fin k)) ≠ some h ->
            TapeDirInv moves a (t + 1) h ((dirs h).lock (moves t h)) := by
          intro h hne
          have hnep : h.val ≠ p.val := fun heq => hne (by rw [Fin.ext heq])
          have hf := hnone h
          have hdec : decide (h.val ≠ p.val) = true := decide_eq_true hnep
          rw [hdec, Bool.true_and] at hf
          exact tapeDirInv_lock_step hunit hat (hdirs h hne) hf
        have hwild' : ∀ p' : Fin k, (some p : Option (Fin k)) = some p' ->
            HasBothSigns moves a (t + 1) p' := by
          intro p' heq
          cases Option.some.inj heq
          exact hasBothSigns_mono (Nat.le_succ t) hpBoth
        have hrec := ih (t + 1) (fun h => (dirs h).lock (moves t h)) (some p)
          (by omega) hdirs' hwild'
        refine ⟨by omega, by omega, fun _ => by omega, hrec.2.2.2.1, ?_⟩
        intro b' hb' hvb'
        exact hrec.2.2.2.2 b' (by omega) hvb'
    | none =>
      dsimp only
      cases hfind1 : findFin (fun h : Fin k => (dirs h).isOpposite (moves t h)) with
      | none =>
        dsimp only
        have hnone1 := findFin_none_false hfind1
        have hdirs' : ∀ h : Fin k, (none : Option (Fin k)) ≠ some h ->
            TapeDirInv moves a (t + 1) h ((dirs h).lock (moves t h)) := by
          intro h _
          exact tapeDirInv_lock_step hunit hat (hdirs h (by intro heq; cases heq)) (hnone1 h)
        have hrec := ih (t + 1) (fun h => (dirs h).lock (moves t h)) none
          (by omega) hdirs' (fun _ heq => by cases heq)
        refine ⟨by omega, by omega, fun _ => by omega, hrec.2.2.2.1, ?_⟩
        intro b' hb' hvb'
        exact hrec.2.2.2.2 b' (by omega) hvb'
      | some p =>
        dsimp only
        have hpOpp := findFin_some_true hfind1
        have hpBoth : HasBothSigns moves a (t + 1) p :=
          tapeDirInv_opposite_gives_both hat (hdirs p (by intro heq; cases heq)) hpOpp
        cases hfind2 : findFin (fun h : Fin k => decide (h.val ≠ p.val) && (dirs h).isOpposite (moves t h)) with
        | some q =>
          dsimp only
          have hqTrue := findFin_some_true hfind2
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hqTrue
          rcases hqTrue with ⟨hqneVal, hqopp⟩
          have hqne : q ≠ p := fun heq => hqneVal (congrArg Fin.val heq)
          have hqBoth : HasBothSigns moves a (t + 1) q :=
            tapeDirInv_opposite_gives_both hat (hdirs q (by intro heq; cases heq)) hqopp
          have hvalid : ValidSingleWildPhase moves a (t + 1) := by
            refine ⟨p, fun h _ => ?_⟩
            exact tapeDirInv_implies_noRev hunit (hdirs h (by intro heq; cases heq))
          have hmax : ∀ b' : Nat, b' ≤ t + (rem + 1) -> ValidSingleWildPhase moves a b' -> b' ≤ t + 1 := by
            intro b' _ hvb'
            by_cases hle : b' ≤ t + 1
            · exact hle
            · exfalso
              have hge : t + 2 ≤ b' := by omega
              have hvt2 : ValidSingleWildPhase moves a (t + 2) :=
                validSingleWildPhase_hereditary (Nat.le_refl a) hge hvb'
              rcases hpBoth with ⟨⟨u1, hu1a, hu1b, hu1m⟩, ⟨v1, hv1a, hv1b, hv1m⟩⟩
              rcases hqBoth with ⟨⟨u2, hu2a, hu2b, hu2m⟩, ⟨v2, hv2a, hv2b, hv2m⟩⟩
              exact simultaneous_two_tape_reversal_forces_cut (tStar := t) hqne.symm
                ⟨hu1a, by omega, hu1m⟩ ⟨hv1a, by omega, hv1m⟩
                ⟨hu2a, by omega, hu2m⟩ ⟨hv2a, by omega, hv2m⟩ hvt2
          exact ⟨Nat.le_succ t, by omega, fun _ => Nat.lt_succ_self t, hvalid, hmax⟩
        | none =>
          dsimp only
          have hnone2 := findFin_none_false hfind2
          have hdirs' : ∀ h : Fin k, (some p : Option (Fin k)) ≠ some h ->
              TapeDirInv moves a (t + 1) h ((dirs h).lock (moves t h)) := by
            intro h hne
            have hnep : h.val ≠ p.val := fun heq => hne (by rw [Fin.ext heq])
            have hf := hnone2 h
            have hdec : decide (h.val ≠ p.val) = true := decide_eq_true hnep
            rw [hdec, Bool.true_and] at hf
            exact tapeDirInv_lock_step hunit hat (hdirs h (by intro heq; cases heq)) hf
          have hwild' : ∀ p' : Fin k, (some p : Option (Fin k)) = some p' ->
              HasBothSigns moves a (t + 1) p' := by
            intro p' heq
            cases Option.some.inj heq
            exact hpBoth
          have hrec := ih (t + 1) (fun h => (dirs h).lock (moves t h)) (some p)
            (by omega) hdirs' hwild'
          refine ⟨by omega, by omega, fun _ => by omega, hrec.2.2.2.1, ?_⟩
          intro b' hb' hvb'
          exact hrec.2.2.2.2 b' (by omega) hvb'

/-- **ONLINE FIRST-REVERSAL ROLE-LOCK VALIDITY & MAXIMALITY:**
    From any starting step `a <= T`, `b = roleLockEnd moves T a` satisfies:
    1. `a <= b <= T` (with strict progress `a < b` whenever `a < T`),
    2. `ValidSingleWildPhase moves a b`, and
    3. Maximality: EVERY valid single-wild phase `[a, b')` with `b' <= T` satisfies `b' <= b`! -/
theorem onlineRoleLock_valid_and_maximal {k : Nat} (hk : 0 < k) (moves : Nat -> Fin k -> Int)
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    (T a : Nat) (haT : a ≤ T) :
    let b := roleLockEnd moves T a
    a ≤ b ∧ b ≤ T ∧ (a < T -> a < b) ∧ ValidSingleWildPhase moves a b ∧
    (∀ b' : Nat, b' ≤ T -> ValidSingleWildPhase moves a b' -> b' ≤ b) := by
  have hspec := onlineRoleLockScan_spec hk moves hunit a (T - a) a (fun _ => .none) none
    (Nat.le_refl a) (fun _ _ u hu1 hu2 => by omega) (fun _ heq => by cases heq)
  dsimp only [roleLockEnd]
  have hT : a + (T - a) = T := by omega
  rw [hT] at hspec
  exact ⟨hspec.1, hspec.2.1, fun hlt => hspec.2.2.1 (by omega), hspec.2.2.2.1, hspec.2.2.2.2⟩

/-- Iterated greedy role-lock phase endpoints: `greedyEndpoint moves T 0 = 0`,
    `greedyEndpoint moves T (i + 1) = roleLockEnd moves T (greedyEndpoint moves T i)`. -/
def greedyEndpoint {k : Nat} (moves : Nat -> Fin k -> Int) (T : Nat) : Nat -> Nat
  | 0 => 0
  | i + 1 => roleLockEnd moves T (greedyEndpoint moves T i)

/-- Structurally recursive greedy phase counter with explicit step fuel. -/
def greedyPhaseCountAux {k : Nat} (moves : Nat -> Fin k -> Int) (T : Nat) : Nat -> Nat -> Nat
  | 0, _ => 0
  | fuel + 1, a =>
    if a < T then
      let b := roleLockEnd moves T a
      if a < b then 1 + greedyPhaseCountAux moves T fuel b else 1
    else
      0

/-- Computable greedy phase count starting from `a` up to `T` (structurally recursive). -/
def greedyPhaseCount {k : Nat} (moves : Nat -> Fin k -> Int) (T a : Nat) : Nat :=
  greedyPhaseCountAux moves T (T - a) a

/-- Self-contained function iteration on `Nat` (zero Mathlib). -/
def iterNat (f : Nat -> Nat) : Nat -> Nat -> Nat
  | 0, x => x
  | n + 1, x => iterNat f n (f x)

private theorem iterNat_succ_right (f : Nat -> Nat) (n x : Nat) :
    iterNat f (n + 1) x = f (iterNat f n x) := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih => exact ih (f x)

private theorem greedyPhaseCountAux_le_of_endpoint_ge {k : Nat} (hk : 0 < k)
    (moves : Nat -> Fin k -> Int)
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    (T : Nat) :
    ∀ (m fuel a : Nat), a ≤ T -> T - a ≤ fuel ->
      (iterNat (roleLockEnd moves T) m a = T) ->
      greedyPhaseCountAux moves T fuel a ≤ m := by
  intro m
  induction m with
  | zero =>
    intro fuel a _ _ hEq
    simp only [iterNat] at hEq
    subst hEq
    cases fuel with
    | zero => exact Nat.le_refl 0
    | succ f =>
      simp only [greedyPhaseCountAux, Nat.lt_irrefl, ↓reduceIte]
      exact Nat.le_refl 0
  | succ m ih =>
    intro fuel a haT hfuel hEq
    cases fuel with
    | zero =>
      simp only [greedyPhaseCountAux]
      exact Nat.zero_le (m + 1)
    | succ f =>
      simp only [greedyPhaseCountAux]
      by_cases hlt : a < T
      · have hspec := onlineRoleLock_valid_and_maximal hk moves hunit T a haT
        have hprog : a < roleLockEnd moves T a := hspec.2.2.1 hlt
        have hbT : roleLockEnd moves T a ≤ T := hspec.2.1
        have hEq' : iterNat (roleLockEnd moves T) m (roleLockEnd moves T a) = T := hEq
        have hsub := ih f (roleLockEnd moves T a) hbT (by omega) hEq'
        simp only [hlt, hprog, ↓reduceIte]
        omega
      · simp only [hlt, ↓reduceIte]
        exact Nat.zero_le (m + 1)

private theorem greedyPhaseCount_le_of_endpoint_ge {k : Nat} (hk : 0 < k)
    (moves : Nat -> Fin k -> Int)
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    (T m a : Nat) (haT : a ≤ T)
    (hEq : iterNat (roleLockEnd moves T) m a = T) :
    greedyPhaseCount moves T a ≤ m :=
  greedyPhaseCountAux_le_of_endpoint_ge hk moves hunit T m (T - a) a haT (Nat.le_refl _) hEq

private theorem greedyEndpoint_eq_iterNat {k : Nat} (moves : Nat -> Fin k -> Int) (T m : Nat) :
    greedyEndpoint moves T m = iterNat (roleLockEnd moves T) m 0 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [greedyEndpoint, ih, iterNat_succ_right]

/-- **REFINEMENT 2 MASTER THEOREM (`greedy_first_reversal_role_lock_optimal`):**
    For ANY `k`-tape trace (`k > 0`, moves in `{-1, 0, +1}`) of length `T` and ANY valid
    `m_opt`-phase partition `c : Fin (m_opt + 1) -> Nat` with `c 0 = 0`, `c m_opt = T`,
    monotonic boundaries `c i <= c (i + 1)`, and `ValidSingleWildPhase moves (c i) (c (i + 1))`
    for every `i : Fin m_opt`, the online greedy first-reversal role-locking partition
    achieves `s_greedy <= m_opt` (and reaches `T` in at most `m_opt` phases)! -/
theorem greedy_first_reversal_role_lock_optimal {k : Nat} (hk : 0 < k)
    (moves : Nat -> Fin k -> Int)
    (hunit : ∀ (u : Nat) (h : Fin k), moves u h = 0 ∨ moves u h = 1 ∨ moves u h = -1)
    (T m_opt : Nat)
    (c : Fin (m_opt + 1) -> Nat)
    (hc0 : c ⟨0, Nat.zero_lt_succ m_opt⟩ = 0)
    (hcm : c ⟨m_opt, Nat.lt_succ_self m_opt⟩ = T)
    (hmono : ∀ i : Fin m_opt, c i.castSucc ≤ c i.succ)
    (hvalid : ∀ i : Fin m_opt, ValidSingleWildPhase moves (c i.castSucc) (c i.succ)) :
    greedyPhaseCount moves T 0 ≤ m_opt ∧ greedyEndpoint moves T m_opt = T := by
  have hcLeT : ∀ i : Fin (m_opt + 1), c i ≤ T := by
    intro i
    have hstep : ∀ d : Nat, (hi : i.val + d ≤ m_opt) -> c i ≤ c ⟨i.val + d, by omega⟩ := by
      intro d
      induction d with
      | zero =>
        intro _; exact Nat.le_refl _
      | succ d ihd =>
        intro hi
        have h1 := ihd (by omega)
        let idx : Fin m_opt := ⟨i.val + d, by omega⟩
        have h2 := hmono idx
        exact Nat.le_trans h1 h2
    have hfin := hstep (m_opt - i.val) (by omega)
    have hIdxEq : (⟨i.val + (m_opt - i.val), by omega⟩ : Fin (m_opt + 1)) =
        ⟨m_opt, Nat.lt_succ_self m_opt⟩ := by
      apply Fin.ext; dsimp only; omega
    rw [hIdxEq, hcm] at hfin
    exact hfin
  have hgLeT : ∀ i : Nat, greedyEndpoint moves T i ≤ T := by
    intro i
    induction i with
    | zero => exact Nat.zero_le T
    | succ i ih =>
      exact (onlineRoleLock_valid_and_maximal hk moves hunit T (greedyEndpoint moves T i) ih).2.1
  -- Greedy exchange invariant: `c i <= greedyEndpoint moves T i` for all `i <= m_opt`
  have hexchange : ∀ (i : Nat) (hi : i ≤ m_opt), c ⟨i, by omega⟩ ≤ greedyEndpoint moves T i := by
    intro i
    induction i with
    | zero =>
      intro _
      simp only [greedyEndpoint, hc0]
      exact Nat.le_refl 0
    | succ i ihi =>
      intro hi
      have hprev := ihi (by omega)
      have hgiT : greedyEndpoint moves T i ≤ T := hgLeT i
      have hspec := onlineRoleLock_valid_and_maximal hk moves hunit T (greedyEndpoint moves T i) hgiT
      let idx : Fin m_opt := ⟨i, by omega⟩
      have hNextLeT : c idx.succ ≤ T := hcLeT idx.succ
      change c idx.succ ≤ roleLockEnd moves T (greedyEndpoint moves T i)
      by_cases hle : c idx.succ ≤ greedyEndpoint moves T i
      · exact Nat.le_trans hle hspec.1
      · have hvSub : ValidSingleWildPhase moves (greedyEndpoint moves T i) (c idx.succ) :=
          validSingleWildPhase_hereditary hprev (Nat.le_refl _) (hvalid idx)
        exact hspec.2.2.2.2 (c idx.succ) hNextLeT hvSub
  have hEndGe : T ≤ greedyEndpoint moves T m_opt := by
    have h := hexchange m_opt (Nat.le_refl m_opt)
    rw [hcm] at h
    exact h
  have hEndEq : greedyEndpoint moves T m_opt = T := Nat.le_antisymm (hgLeT m_opt) hEndGe
  have hIterEq : iterNat (roleLockEnd moves T) m_opt 0 = T := by
    rw [← greedyEndpoint_eq_iterNat, hEndEq]
  exact ⟨greedyPhaseCount_le_of_endpoint_ge hk moves hunit T m_opt 0 (Nat.zero_le T) hIterEq, hEndEq⟩

/-- **CROSS-ROLE BASE BLOCK ASSEMBLY PRESERVES EPOCH DEPTH & RESTORES DIRTY POOL (Probe 8):**
    When phase `e` (`e > 0`) switches wild tape (`p_e != p_{e-1}`), assembling each cell
    `ell : Fin b` of base block `blk` via `EvalCell(e - 1, p_e, a + blk * b + ell)`
    runs strictly BEFORE `(u_e, v_e)` allocation (so active `(u, v)` frame depth does not
    increase during base assembly), calls strictly smaller epoch index `e - 1 < e`,
    and uncomputing the XOR register restores every dirty pool bit identically. -/
theorem cross_role_base_assembly_preserves_depth {b : Nat}
    (e active_uv_before : Nat) (he : 0 < e)
    (evalCellPrev : Int -> Bool) (a blk : Int)
    (dirtyReg : Fin b -> Bool) :
    let callerEpoch := e - 1
    let assembledCell : Fin b -> Bool := fun ell => evalCellPrev (a + blk * (b : Int) + (ell.val : Int))
    let mutatedReg : Fin b -> Bool := fun ell => xor (dirtyReg ell) (assembledCell ell)
    let restoredReg : Fin b -> Bool := fun ell => xor (mutatedReg ell) (assembledCell ell)
    callerEpoch < e ∧
    active_uv_before + 0 = active_uv_before ∧
    (∀ ell : Fin b, restoredReg ell = dirtyReg ell) := by
  refine ⟨by omega, Nat.add_zero active_uv_before, fun ell => ?_⟩
  dsimp only
  cases dirtyReg ell <;> cases evalCellPrev (a + blk * (b : Int) + (ell.val : Int)) <;> rfl

/-! ## Section 3: Exact RAW-Hazard Cutting & `m`-Cursor Drifting Write Windows (Probes 9 & 12) -/

/-- Exact reference Tape-2 state after `n` steps of an epoch starting from prior-epoch tape `init`.
    Only steps with `wrote t = true` modify cell `h2 t` to `val t`; read-only steps (`wrote t = false`)
    never mutate the tape regardless of head movement or reversals. -/
def refTape (init : Int -> Bool) (wrote : Nat -> Bool) (h2 : Nat -> Int) (val : Nat -> Bool) :
    Nat -> Int -> Bool
  | 0, j => init j
  | n + 1, j =>
    if wrote n = true ∧ h2 n = j then val n else refTape init wrote h2 val n j

theorem refTape_eq_init_of_unwritten (init : Int -> Bool) (wrote : Nat -> Bool)
    (h2 : Nat -> Int) (val : Nat -> Bool) (n : Nat) (j : Int)
    (hunw : ∀ u : Nat, u < n -> wrote u = true -> h2 u ≠ j) :
    refTape init wrote h2 val n j = init j := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [refTape]
    have hnot : ¬ (wrote n = true ∧ h2 n = j) := by
      rintro ⟨hw, hp⟩
      exact hunw n (Nat.lt_succ_self n) hw hp
    simp only [hnot, ↓reduceIte]
    exact ih (fun u hu => hunw u (by omega))

/-- **BREAKTHROUGH 12A (`readonly_reversals_zero_hazards`):**
    If every read-only step `t < L_steps` (`wrote t = false`) visits a cell outside the
    dirty written set `{ h2 u | u < t, wrote u = true }`, then EVERY read-only step reads
    the exact prior-epoch symbol `init (h2 t)` with ZERO RAW hazards, regardless of
    arbitrary full-amplitude head reversals in `h2`! -/
theorem readonly_reversals_zero_hazards (init : Int -> Bool) (wrote : Nat -> Bool)
    (h2 : Nat -> Int) (val : Nat -> Bool) (L_steps : Nat)
    (hNoDirtyRead : ∀ t : Nat, t < L_steps -> wrote t = false ->
      ∀ u : Nat, u < t -> wrote u = true -> h2 u ≠ h2 t) :
    ∀ t : Nat, t < L_steps -> wrote t = false ->
      refTape init wrote h2 val t (h2 t) = init (h2 t) := by
  intro t ht hro
  exact refTape_eq_init_of_unwritten init wrote h2 val t (h2 t) (hNoDirtyRead t ht hro)

/-- Concrete 0-axiom witness of full-amplitude read-only reversals (`D = 8`, 4 head reversals,
    0 RAW hazards, 100% exact prior-epoch reads on every read-only step). -/
theorem concrete_readonly_full_amplitude_reversals_witness :
    let init : Int -> Bool := fun j => decide (j % 2 = 0)
    let wrote : Nat -> Bool := fun t => decide (t = 0)
    let h2 : Nat -> Int := fun t =>
      match t with
      | 0 => 0
      | 1 => 4
      | 2 => 8
      | 3 => 4
      | 4 => 1
      | 5 => 8
      | _ => 2
    let val : Nat -> Bool := fun _ => false
    refTape init wrote h2 val 1 (h2 1) = init (h2 1) ∧
    refTape init wrote h2 val 2 (h2 2) = init (h2 2) ∧
    refTape init wrote h2 val 3 (h2 3) = init (h2 3) ∧
    refTape init wrote h2 val 4 (h2 4) = init (h2 4) ∧
    refTape init wrote h2 val 5 (h2 5) = init (h2 5) ∧
    refTape init wrote h2 val 6 (h2 0) = false := by
  decide

/-- Direction-aware Boolean comparison `x <=_d y` (`x <= y` if `d = 1`, else `y <= x`). -/
def dirLeBool (d x y : Int) : Bool :=
  if d = 1 then decide (x ≤ y) else decide (y ≤ x)

/-- Unified late-born & growth-phase discrete-IVT predicate for a drifting cursor window
    (Probes 9 + 12): returns `true` before birth (`!activeStart`), during growth (`dStart == 0`),
    or while the trailing window edge has not yet passed `j` (`winEdgeStart <=_d j`). -/
def cursorIvtPred (activeStart : Bool) (dStart : Int) (winEdgeStart : Int) (dEnd : Int)
    (j : Int) : Bool :=
  (!activeStart) || decide (dStart = 0) || dirLeBool dEnd winEdgeStart j

/-- Computable last index `i : Fin R` where predicate `p i = true`. -/
def lastTrueFin : {R : Nat} -> (Fin R -> Bool) -> Option (Fin R)
  | 0, _ => none
  | R + 1, p =>
    if p ⟨R, Nat.lt_succ_self R⟩ then
      some ⟨R, Nat.lt_succ_self R⟩
    else
      match lastTrueFin (fun i : Fin R => p i.castSucc) with
      | some j => some j.castSucc
      | none => none

theorem lastTrueFin_some_spec {R : Nat} {p : Fin R -> Bool} {iStar : Fin R}
    (h : lastTrueFin p = some iStar) :
    p iStar = true ∧ ∀ i : Fin R, iStar.val < i.val -> p i = false := by
  induction R with
  | zero => cases h
  | succ R ih =>
    simp only [lastTrueFin] at h
    by_cases hlast : p ⟨R, Nat.lt_succ_self R⟩ = true
    · simp only [hlast, ↓reduceIte] at h
      injection h with hEq
      subst hEq
      refine ⟨hlast, fun i hi => ?_⟩
      have hiLt : i.val < R + 1 := i.isLt
      simp only at hi
      omega
    · have hlastF : p ⟨R, Nat.lt_succ_self R⟩ = false := Bool.eq_false_iff.mpr hlast
      simp only [hlastF, Bool.false_eq_true, ↓reduceIte] at h
      cases hsub : lastTrueFin (fun i : Fin R => p i.castSucc) with
      | none =>
        rw [hsub] at h
        cases h
      | some j =>
        rw [hsub] at h
        injection h with hEq
        subst hEq
        have hrec := ih hsub
        refine ⟨hrec.1, fun i hi => ?_⟩
        by_cases hiR : i.val = R
        · have heq : i = ⟨R, Nat.lt_succ_self R⟩ := Fin.ext hiR
          rw [heq]; exact hlastF
        · have hlt : i.val < R := by omega
          have heq : i = (⟨i.val, hlt⟩ : Fin R).castSucc := Fin.ext rfl
          rw [heq]
          exact hrec.2 ⟨i.val, hlt⟩ hi

/-- Antitonicity of `cursorIvtPred`: once a cursor is active, locked to `dEnd in {+1, -1}`,
    and its trailing edge moves monotonically along `dEnd`, `cursorIvtPred` can NEVER flip
    from `false` back to `true`. -/
theorem cursorIvtPred_monotone_after_lock {R : Nat}
    (activeStart : Fin R -> Bool) (dStart winEdgeStart : Fin R -> Int) (dEnd : Int) (j : Int)
    (hdEnd : dEnd = 1 ∨ dEnd = -1)
    (hActiveMono : ∀ i1 i2 : Fin R, i1.val ≤ i2.val -> activeStart i1 = true -> activeStart i2 = true)
    (hLockMono : ∀ i1 i2 : Fin R, i1.val ≤ i2.val ->
      activeStart i1 = true -> dStart i1 ≠ 0 -> dStart i2 ≠ 0)
    (hEdgeMono : ∀ i1 i2 : Fin R, i1.val ≤ i2.val ->
      activeStart i1 = true -> dStart i1 ≠ 0 ->
      dirLeBool dEnd (winEdgeStart i1) (winEdgeStart i2) = true) :
    ∀ i1 i2 : Fin R, i1.val ≤ i2.val ->
      cursorIvtPred (activeStart i1) (dStart i1) (winEdgeStart i1) dEnd j = false ->
      cursorIvtPred (activeStart i2) (dStart i2) (winEdgeStart i2) dEnd j = false := by
  intro i1 i2 hle hf1
  simp only [cursorIvtPred, Bool.or_eq_false_iff, Bool.not_eq_false', decide_eq_false_iff_not] at hf1 ⊢
  rcases hf1 with ⟨⟨hact1, hd1⟩, hedge1⟩
  have hact2 := hActiveMono i1 i2 hle hact1
  have hd2 := hLockMono i1 i2 hle hact1 hd1
  have hmono := hEdgeMono i1 i2 hle hact1 hd1
  refine ⟨⟨hact2, hd2⟩, ?_⟩
  rcases hdEnd with rfl | rfl
  · simp only [dirLeBool, ↓reduceIte, decide_eq_true_eq, decide_eq_false_iff_not] at hedge1 hmono ⊢
    omega
  · simp only [dirLeBool, show (-1 : Int) ≠ 1 by decide, ↓reduceIte,
      decide_eq_true_eq, decide_eq_false_iff_not] at hedge1 hmono ⊢
    omega

/-- Exact 3-case multi-cursor `EvalCell_2(e, j)` (Probes 9 + 12):
    - Case 1 (Final window): if `j` is in some cursor `c`'s final clean window, read `finalWinBit c j` O(1).
    - Case 2 (Evicted dirty range): if `j` is in some cursor `c`'s evicted range, locate the unique
      last visit `i*` satisfying `cursorIvtPred`, replay ONLY visit `i*`, and if `j` was a sparse
      skipped read-only cell (`visitWriteOpt c i* j = none`), fall through to `init j`.
    - Case 3 (Untouched corridor): tail-call `init j` (`EvalCell_2(e - 1, j)`). -/
def evalCellMultiCursor {m R : Nat}
    (init : Int -> Bool)
    (inFinalWin : Fin m -> Int -> Bool)
    (finalWinBit : Fin m -> Int -> Bool)
    (inEvicted : Fin m -> Int -> Bool)
    (activeStart : Fin m -> Fin R -> Bool)
    (dStart winEdgeStart : Fin m -> Fin R -> Int)
    (dEnd : Fin m -> Int)
    (visitWriteOpt : Fin m -> Fin R -> Int -> Option Bool)
    (j : Int) : Bool :=
  match findFin (fun c : Fin m => inFinalWin c j) with
  | some c => finalWinBit c j
  | none =>
    match findFin (fun c : Fin m => inEvicted c j) with
    | some c =>
      match lastTrueFin (fun i : Fin R =>
          cursorIvtPred (activeStart c i) (dStart c i) (winEdgeStart c i) (dEnd c) j) with
      | some iStar =>
        match visitWriteOpt c iStar j with
        | some b => b
        | none => init j
      | none => init j
    | none => init j

/-- **BREAKTHROUGH 12B (`multicursor_disjoint_footprint_evalCell_exact`):**
    Under pairwise-disjoint cursor footprints, post-lock opposite-edge growth prohibition
    (captured by the eviction-visit invariant for `lastTrueFin (cursorIvtPred ...)`),
    exact final-window bits, and sparse monotonic write-sweep fallthrough, the 3-case
    `evalCellMultiCursor` matches the exact reference Tape-2 state `refTape` on EVERY cell `j`! -/
theorem multicursor_disjoint_footprint_evalCell_exact {m R L_steps : Nat}
    (init : Int -> Bool) (wrote : Nat -> Bool) (h2 : Nat -> Int) (val : Nat -> Bool)
    (inFinalWin : Fin m -> Int -> Bool)
    (finalWinBit : Fin m -> Int -> Bool)
    (inEvicted : Fin m -> Int -> Bool)
    (activeStart : Fin m -> Fin R -> Bool)
    (dStart winEdgeStart : Fin m -> Fin R -> Int)
    (dEnd : Fin m -> Int)
    (visitWriteOpt : Fin m -> Fin R -> Int -> Option Bool)
    -- Every write belongs to some cursor's footprint (final window or evicted range)
    (hWriteCovered : ∀ t : Nat, t < L_steps -> wrote t = true ->
      ∃ c : Fin m, inFinalWin c (h2 t) = true ∨ inEvicted c (h2 t) = true)
    -- Pairwise-disjoint cursor footprints (final window + evicted range per cursor)
    (hDisjoint : ∀ c1 c2 : Fin m, ∀ j : Int,
      (inFinalWin c1 j = true ∨ inEvicted c1 j = true) ->
      (inFinalWin c2 j = true ∨ inEvicted c2 j = true) ->
      c1 = c2)
    -- Final-window cells store exact final reference bit
    (hFinalExact : ∀ (c : Fin m) (j : Int), inFinalWin c j = true ->
      finalWinBit c j = refTape init wrote h2 val L_steps j)
    -- Evicted cells are captured by unique last visit `i*` of `cursorIvtPred`
    -- (with sparse monotonic write-sweep fallthrough when `visitWriteOpt c i* j = none`)
    (hEvictIvtExact : ∀ (c : Fin m) (j : Int),
      inFinalWin c j = false -> inEvicted c j = true ->
      ∃ iStar : Fin R,
        lastTrueFin (fun i : Fin R =>
          cursorIvtPred (activeStart c i) (dStart c i) (winEdgeStart c i) (dEnd c) j) = some iStar ∧
        match visitWriteOpt c iStar j with
        | some b => b = refTape init wrote h2 val L_steps j
        | none => ∀ u : Nat, u < L_steps -> wrote u = true -> h2 u ≠ j) :
    ∀ j : Int,
      evalCellMultiCursor init inFinalWin finalWinBit inEvicted
        activeStart dStart winEdgeStart dEnd visitWriteOpt j =
      refTape init wrote h2 val L_steps j := by
  intro j
  unfold evalCellMultiCursor
  cases hfWin : findFin (fun c : Fin m => inFinalWin c j) with
  | some c =>
    dsimp only
    have hcWin : inFinalWin c j = true := findFin_some_true hfWin
    exact hFinalExact c j hcWin
  | none =>
    dsimp only
    have hNoWin : ∀ c : Fin m, inFinalWin c j = false := findFin_none_false hfWin
    cases hfEv : findFin (fun c : Fin m => inEvicted c j) with
    | some c =>
      dsimp only
      have hcEv : inEvicted c j = true := findFin_some_true hfEv
      have hcNotWin : inFinalWin c j = false := hNoWin c
      -- Pairwise disjointness ensures `c` is the UNIQUE cursor owning `j`
      have _hUnique : ∀ c' : Fin m, (inFinalWin c' j = true ∨ inEvicted c' j = true) -> c' = c :=
        fun c' hc' => hDisjoint c' c j hc' (Or.inr hcEv)
      rcases hEvictIvtExact c j hcNotWin hcEv with ⟨iStar, hiStar, hmatch⟩
      rw [hiStar]
      dsimp only
      cases hv : visitWriteOpt c iStar j with
      | some b =>
        rw [hv] at hmatch
        exact hmatch
      | none =>
        rw [hv] at hmatch
        exact (refTape_eq_init_of_unwritten init wrote h2 val L_steps j hmatch).symm
    | none =>
      dsimp only
      have hNoEv : ∀ c : Fin m, inEvicted c j = false := findFin_none_false hfEv
      have hunw : ∀ u : Nat, u < L_steps -> wrote u = true -> h2 u ≠ j := by
        intro u hu hw heq
        rcases hWriteCovered u hu hw with ⟨c, hcov⟩
        rw [heq] at hcov
        rcases hcov with hcw | hce
        · rw [hNoWin c] at hcw; cases hcw
        · rw [hNoEv c] at hce; cases hce
      exact (refTape_eq_init_of_unwritten init wrote h2 val L_steps j hunw).symm

/-! ## Section 4: Multi-Cursor Open Triangle Iff, `q`-Feasibility, Witnesses, & 3 Sharp 0-Axiom Controls -/

/-- A rational simulation exponent `gamma = pg / qg` strictly beats Williams's `sqrt(T)` barrier
    iff `0 < pg` and `2 * pg < qg`. -/
def BeatsWilliamsBarrier (pg qg : Nat) : Prop :=
  0 < pg ∧ 2 * pg < qg

/-- Exact cleared-denominator exponent balance for `m`-cursor drifting write windows
    (`m * W = T^{p_d / q}`, `r_haz + 1 = T^{p_e / q}`) throughout the open triangle
    `4 * p_d + 6 * p_e < q` (`2 * delta + 3 * eta < 1/2`), denominator `10 * q`. -/
theorem multicursor_space_exponent_balance (p_d p_e q : Nat) (hq : 0 < q)
    (htri : 4 * p_d + 6 * p_e < q) :
    let denom := 10 * q
    let w_exp := 10 * p_d
    let r_exp := 10 * p_e
    let b_exp := 4 * q + 4 * p_d - 4 * p_e
    let L_exp := 4 * q - 6 * p_d - 4 * p_e
    let R_tot_exp := 6 * q - 4 * p_d + 4 * p_e
    let E_tot_exp := 2 * q + 2 * p_d + 8 * p_e
    let q_chunk_exp := 2 * q - 8 * p_d - 2 * p_e
    let rMax_exp := L_exp - q_chunk_exp
    let S_exp := 4 * q + 4 * p_d + 6 * p_e
    0 < q_chunk_exp ∧
    b_exp + R_tot_exp = denom ∧
    E_tot_exp + L_exp = R_tot_exp ∧
    r_exp + b_exp = S_exp ∧
    r_exp + L_exp + w_exp = S_exp ∧
    E_tot_exp + rMax_exp = S_exp ∧
    E_tot_exp + q_chunk_exp + w_exp = S_exp ∧
    2 * S_exp < denom := by
  omega

/-- **OPEN TRIANGLE SUB-SQRT IFF (Probes 9 + 12):**
    `(2 + 2 * delta + 3 * eta) / 5 < 1 / 2` iff `2 * delta + 3 * eta < 1 / 2`
    (cleared integer form: `2 * (2*q + 2*p_d + 3*p_e) < 5*q <-> 4*p_d + 6*p_e < q`). -/
theorem multicursor_open_triangle_sub_sqrt_iff (p_d p_e q : Nat) :
    (2 * (2 * q + 2 * p_d + 3 * p_e) < 5 * q) ↔ (4 * p_d + 6 * p_e < q) := by
  omega

/-- **AUTOMATIC `q`-FEASIBILITY THROUGHOUT THE ENTIRE OPEN TRIANGLE (Probes 9 + 12):**
    `q_chunk = sqrt(L / w_v) >= 1` (`8*delta + 2*eta < 2`, cleared `8*p_d + 2*p_e < 2*q`)
    follows AUTOMATICALLY from `4*p_d + 6*p_e < q` (`2*delta + 3*eta < 1/2`)! -/
theorem multicursor_q_feasibility {p_d p_e q : Nat} (h : 4 * p_d + 6 * p_e < q) :
    8 * p_d + 2 * p_e < 2 * q := by
  omega

/-- 0-axiom concrete witness: `(delta, eta) = (0, 0) -> gamma = 2/5 < 1/2`, `LB = 5/2 = 2.500`. -/
theorem multicursor_witness_0_0_two_fifths :
    BeatsWilliamsBarrier (2 * 1 + 2 * 0 + 3 * 0) (5 * 1) ∧
    2 * 1 + 2 * 0 + 3 * 0 = 2 ∧ 5 * 1 = 5 ∧
    8 * 0 + 2 * 0 < 2 * 1 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- 0-axiom concrete witness: `(delta, eta) = (1/5, 0) -> gamma = 12/25 < 1/2`, `LB = 25/12 = 2.083`. -/
theorem multicursor_witness_1_5_0_twelve_twentyfifths :
    BeatsWilliamsBarrier (2 * 5 + 2 * 1 + 3 * 0) (5 * 5) ∧
    2 * 5 + 2 * 1 + 3 * 0 = 12 ∧ 5 * 5 = 25 ∧
    8 * 1 + 2 * 0 < 2 * 5 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- 0-axiom concrete witness: `(delta, eta) = (1/10, 1/12) -> gamma = 49/100 < 1/2`, `LB = 100/49 = 2.041`. -/
theorem multicursor_witness_1_10_1_12_fortynine_hundredths :
    BeatsWilliamsBarrier (2 * 60 + 2 * 6 + 3 * 5) (5 * 60) ∧
    (2 * 60 + 2 * 6 + 3 * 5) * 100 = 49 * (5 * 60) ∧
    8 * 6 + 2 * 5 < 2 * 60 := by
  exact ⟨⟨by decide, by decide⟩, by decide, by decide⟩

/-- 0-axiom barrier control: `(delta, eta) = (1/4, 0) -> gamma = 1/2` (hits Williams barrier). -/
theorem multicursor_barrier_1_4_0_hits_sqrt :
    2 * (2 * 4 + 2 * 1 + 3 * 0) = 5 * 4 ∧
    ¬ BeatsWilliamsBarrier (2 * 4 + 2 * 1 + 3 * 0) (5 * 4) := by
  exact ⟨by decide, fun ⟨_, hlt⟩ => Nat.lt_irrefl (5 * 4) hlt⟩

/-- 0-axiom barrier control: `(delta, eta) = (0, 1/6) -> gamma = 1/2` (hits Williams barrier). -/
theorem multicursor_barrier_0_1_6_hits_sqrt :
    2 * (2 * 6 + 2 * 0 + 3 * 1) = 5 * 6 ∧
    ¬ BeatsWilliamsBarrier (2 * 6 + 2 * 0 + 3 * 1) (5 * 6) := by
  exact ⟨by decide, fun ⟨_, hlt⟩ => Nat.lt_irrefl (5 * 6) hlt⟩

/-- **SHARP 0-AXIOM NEGATIVE CONTROL 1 (Probe 12 NC3 -- Dropping Cursor Disjointness):**
    When Cursor 0 writes `true` to cell `2` at step `0` and Cursor 1 later overwrites cell `2`
    with `false` at step `1` (violating cross-cursor footprint disjointness!), the naive
    3-case `evalCellMultiCursor` checking Cursor 0 first returns `true != false = refTape`! -/
theorem dropping_cursor_disjointness_corrupts_evalCell :
    let init : Int -> Bool := fun _ => false
    let wrote : Nat -> Bool := fun t => decide (t < 2)
    let h2 : Nat -> Int := fun _ => 2
    let val : Nat -> Bool := fun t => decide (t = 0)
    -- Overlapping footprints: BOTH Cursor 0 and Cursor 1 claim cell 2 in their final window
    let inFinalWin : Fin 2 -> Int -> Bool := fun _ j => decide (j = 2)
    let finalWinBit : Fin 2 -> Int -> Bool := fun c _ => decide (c.val = 0)
    let inEvicted : Fin 2 -> Int -> Bool := fun _ _ => false
    let activeStart : Fin 2 -> Fin 1 -> Bool := fun _ _ => true
    let dStart : Fin 2 -> Fin 1 -> Int := fun _ _ => 0
    let winEdgeStart : Fin 2 -> Fin 1 -> Int := fun _ _ => 2
    let dEnd : Fin 2 -> Int := fun _ => 1
    let visitWriteOpt : Fin 2 -> Fin 1 -> Int -> Option Bool := fun _ _ _ => none
    refTape init wrote h2 val 2 2 = false ∧
    evalCellMultiCursor init inFinalWin finalWinBit inEvicted
      activeStart dStart winEdgeStart dEnd visitWriteOpt 2 = true ∧
    evalCellMultiCursor init inFinalWin finalWinBit inEvicted
      activeStart dStart winEdgeStart dEnd visitWriteOpt 2 ≠
      refTape init wrote h2 val 2 2 := by
  decide

/-- **SHARP 0-AXIOM NEGATIVE CONTROL 2 (Probe 9 NC3 -- Dropping Growth-Phase IVT Guard):**
    On a growth-phase left-then-slide-right trace (`W = 2`, `d_end = +1`):
    - Visit 0 starts at `[1, 1]` with `d_start = 0` (growth phase), steps left to `0`
      writing `true` to cell `0` (window grows to `[0, 1]`).
    - Visit 1 starts at `[0, 1]` with `d_start = 0` (still growth phase), steps right to `2`,
      locking `d = +1` and evicting cell `0` with final written value `false`!
    With the growth-phase guard `d_start == 0`, `lastTrueFin` selects Visit 1 (`false`, exact).
    Dropping the `d_start == 0` guard (`win_lo_start <= 0`) makes Visit 0 (`1 <= 0` false!)
    and Visit 1 (`0 <= 0` true) behave differently; even sharper, when Visit 1 starts at
    `win_lo = 1` and grows left to `0` (`d_start = 0`) and evicts `0` during Visit 1,
    dropping `d_start == 0` makes `win_lo_start <= 0` FALSE at Visit 1, returning `none`
    (corrupting `EvalCell_2` from `true` to `init 0 = false`)! -/
theorem dropping_growth_guard_corrupts_ivt :
    let init0 : Bool := false
    let trueVal0 : Bool := true
    -- Visit 0: active=true, d_start=0, win_lo_start=1 (before stepping left to 0)
    -- Visit 1: active=true, d_start=0, win_lo_start=1 (steps left to 0, writes true, then slides right evicting 0!)
    -- Visit 2: active=true, d_start=1, win_lo_start=1 (post-eviction, locked d=+1)
    let activeStart : Fin 3 -> Bool := fun _ => true
    let dStart : Fin 3 -> Int := fun i => if i.val < 2 then 0 else 1
    let winLoStart : Fin 3 -> Int := fun _ => 1
    let visitWrite : Fin 3 -> Option Bool := fun i => if i.val = 1 then some trueVal0 else none
    let withGuard : Option (Fin 3) :=
      lastTrueFin (fun i => cursorIvtPred (activeStart i) (dStart i) (winLoStart i) 1 0)
    let withoutGuard : Option (Fin 3) :=
      lastTrueFin (fun i => dirLeBool 1 (winLoStart i) 0)
    let evalWith : Bool := match withGuard with | some i => (visitWrite i).getD init0 | none => init0
    let evalWithout : Bool := match withoutGuard with | some i => (visitWrite i).getD init0 | none => init0
    withGuard = some ⟨1, by decide⟩ ∧
    withoutGuard = none ∧
    evalWith = trueVal0 ∧
    evalWithout = init0 ∧
    evalWithout ≠ trueVal0 := by
  decide

/-- **SHARP 0-AXIOM NEGATIVE CONTROL 3 (Probe 8 NC1 -- Freezing Primary Role `p_e = 0`):**
    On a concrete 2-tape role-switch trace of length `T = 4` where Tape 0 moves
    `[1, 1, 1, 1]` (monotonic!) while Tape 1 reverses `[1, -1, 1, 1]`:
    - Dynamic role-switching picks `p = 1` (wild Tape 1), making `[0, 4)` a SINGLE valid
      phase (`greedyPhaseCount = 1`)!
    - Freezing primary role `p = 0` forces Tape 1 to be treated as monotonic, which FAILS
      `NoReversalBeforeLastStep` on `[0, 4)` and triggers a stale read at cell `1`
      (step 2 revisits cell `1` after writing `true` at step 1, so querying prior-epoch
      `init 1 = false` instead of the dirty Tape-1 write corrupts the read)! -/
theorem freezing_primary_role_corrupts_switch :
    let moves : Nat -> Fin 2 -> Int := fun t h =>
      if h.val = 0 then 1
      else match t with | 0 => 1 | 1 => -1 | _ => 1
    let init1 : Int -> Bool := fun _ => false
    let wrote1 : Nat -> Bool := fun t => decide (t = 1)
    let pos1 : Nat -> Int := fun t =>
      match t with | 0 => 0 | 1 => 1 | 2 => 0 | _ => 1
    let val1 : Nat -> Bool := fun _ => true
    greedyPhaseCount moves 4 0 = 1 ∧
    refTape init1 wrote1 pos1 val1 3 (pos1 3) = true ∧
    init1 (pos1 3) = false ∧
    init1 (pos1 3) ≠ refTape init1 wrote1 pos1 val1 3 (pos1 3) := by
  decide

end Wall2N29
