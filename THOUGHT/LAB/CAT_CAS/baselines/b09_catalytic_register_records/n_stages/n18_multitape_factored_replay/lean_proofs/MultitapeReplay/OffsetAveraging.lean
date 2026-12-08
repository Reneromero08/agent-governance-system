/-!
  MultitapeReplay/OffsetAveraging.lean

  Zero-Mathlib Lean 4.35.0 formalization of multi-tape shifted block-partition
  crossing counts and constructive offset-averaging pigeonhole for Stage N18
  Asymmetric Multi-Tape Weighted-Path Factored Replay.
-/

namespace MultitapeReplay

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

/-- Exact finite averaging pigeonhole: if `sum f <= M` on `Fin b` (`b > 0`),
    some offset `a` satisfies `b * f a <= M`. -/
theorem exists_fin_le_avg {b : Nat} (hb : 0 < b) (f : Fin b -> Nat) (M : Nat)
    (hsum : finSum f ≤ M) : ∃ a : Fin b, b * f a ≤ M := by
  cases b with
  | zero => exact absurd hb (Nat.lt_irrefl 0)
  | succ n =>
    refine ⟨argminFin f, ?_⟩
    exact Nat.le_trans (argminFin_le_avg f) hsum

/-- Shifted block index of integer tape coordinate `x` under width `b` and offset `a`
    (using Euclidean/floor division `/` on `Int` with positive divisor `b`). -/
def blockIdx (b : Nat) (a : Fin b) (x : Int) : Int :=
  (x - (a.val : Int)) / (b : Int)

/-- Indicator (0 or 1) that a head move `p -> q` crosses a block boundary for offset `a`. -/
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
  let r : Nat := ((p + 1) % (b : Int)).toNat
  have hr : r < b := by omega
  let j : Fin b := ⟨r, hr⟩
  have heq := finSum_eq_single (fun a : Fin b => stepCrosses b a p (p + 1)) j (by
    intro a hne
    have hne_val : a.val ≠ r := by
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

/-- Total crossings along a trajectory starting at `p0` with step deltas `steps`. -/
def trajCrossings (b : Nat) (a : Fin b) : Int -> List Int -> Nat
  | _, [] => 0
  | p, d :: ds => stepCrosses b a p (p + d) + trajCrossings b a (p + d) ds

/-- Count of non-stationary head moves (`d != 0`) in a step-delta list. -/
def nonStationaryCount : List Int -> Nat
  | [] => 0
  | d :: ds => (if d = 0 then 0 else 1) + nonStationaryCount ds

/-- Every unit-step trajectory crosses at most `nonStationaryCount steps` boundaries
    summed over all `b` offsets. -/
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

/-- Exact 2-tape offset-averaging pigeonhole (cleared integer denominator form):
    for any crossing-count functions `c1` (sum `<= T1`) and `c2` (sum `<= T2`),
    some pair `(a1, a2)` satisfies `b1 * b2 * (1 + c1 a1 + c2 a2) <= b1 * b2 + T1 * b2 + T2 * b1`. -/
theorem two_tape_offset_averaging {b1 b2 T1 T2 : Nat} (hb1 : 0 < b1) (hb2 : 0 < b2)
    (c1 : Fin b1 -> Nat) (c2 : Fin b2 -> Nat)
    (h1 : finSum c1 ≤ T1) (h2 : finSum c2 ≤ T2) :
    ∃ (a1 : Fin b1) (a2 : Fin b2),
      b1 * b2 * (1 + c1 a1 + c2 a2) ≤ b1 * b2 + T1 * b2 + T2 * b1 := by
  obtain ⟨a1, ha1⟩ := exists_fin_le_avg hb1 c1 T1 h1
  obtain ⟨a2, ha2⟩ := exists_fin_le_avg hb2 c2 T2 h2
  refine ⟨a1, a2, ?_⟩
  have h1' : b1 * c1 a1 * b2 ≤ T1 * b2 := Nat.mul_le_mul_right b2 ha1
  have h2' : b1 * (b2 * c2 a2) ≤ b1 * T2 := Nat.mul_le_mul_left b1 ha2
  have hexpand : b1 * b2 * (1 + c1 a1 + c2 a2) =
      b1 * b2 + b1 * c1 a1 * b2 + b1 * (b2 * c2 a2) := by
    rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]
    have hmid : b1 * b2 * c1 a1 = b1 * c1 a1 * b2 := by
      rw [Nat.mul_assoc, Nat.mul_comm b2 (c1 a1), ← Nat.mul_assoc]
    have hrhs : b1 * b2 * c2 a2 = b1 * (b2 * c2 a2) := Nat.mul_assoc b1 b2 (c2 a2)
    rw [hmid, hrhs]
  have hcomm : b1 * T2 = T2 * b1 := Nat.mul_comm b1 T2
  rw [hexpand]
  omega

/-- Exact `k`-tape (`1` primary + `s` secondary tapes) offset-averaging pigeonhole:
    given `sum c1 <= T1` and total crossings summed over all `s` secondary tapes and offsets
    `<= T2`, there exists `(a1, a_sec)` achieving
    `b1 * b2 * (1 + c1 a1 + sum_h c_sec h (a_sec h)) <= b1 * b2 + T1 * b2 + T2 * b1`. -/
theorem k_tape_offset_averaging {s b1 b2 T1 T2 : Nat} (hb1 : 0 < b1) (hb2 : 0 < b2)
    (c1 : Fin b1 -> Nat) (c_sec : Fin s -> Fin b2 -> Nat)
    (h1 : finSum c1 ≤ T1)
    (hsec : finSum (fun h : Fin s => finSum (c_sec h)) ≤ T2) :
    ∃ (a1 : Fin b1) (a_sec : Fin s -> Fin b2),
      b1 * b2 * (1 + c1 a1 + finSum (fun h : Fin s => c_sec h (a_sec h))) ≤
        b1 * b2 + T1 * b2 + T2 * b1 := by
  obtain ⟨a1, ha1⟩ := exists_fin_le_avg hb1 c1 T1 h1
  cases b2 with
  | zero => exact absurd hb2 (Nat.lt_irrefl 0)
  | succ m =>
    let a_sec : Fin s -> Fin (m + 1) := fun h => argminFin (c_sec h)
    have hsec_bound : (m + 1) * finSum (fun h : Fin s => c_sec h (a_sec h)) ≤ T2 := by
      rw [← finSum_mul_left]
      have hpoint : finSum (fun h : Fin s => (m + 1) * c_sec h (a_sec h)) ≤
          finSum (fun h : Fin s => finSum (c_sec h)) := by
        apply finSum_le_finSum
        intro h
        exact argminFin_le_avg (c_sec h)
      exact Nat.le_trans hpoint hsec
    refine ⟨a1, a_sec, ?_⟩
    let totalSec := finSum (fun h : Fin s => c_sec h (a_sec h))
    have h1' : b1 * c1 a1 * (m + 1) ≤ T1 * (m + 1) := Nat.mul_le_mul_right (m + 1) ha1
    have h2' : b1 * ((m + 1) * totalSec) ≤ b1 * T2 := Nat.mul_le_mul_left b1 hsec_bound
    have hexpand : b1 * (m + 1) * (1 + c1 a1 + totalSec) =
        b1 * (m + 1) + b1 * c1 a1 * (m + 1) + b1 * ((m + 1) * totalSec) := by
      rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]
      have hmid : b1 * (m + 1) * c1 a1 = b1 * c1 a1 * (m + 1) := by
        rw [Nat.mul_assoc, Nat.mul_comm (m + 1) (c1 a1), ← Nat.mul_assoc]
      have hrhs : b1 * (m + 1) * totalSec = b1 * ((m + 1) * totalSec) :=
        Nat.mul_assoc b1 (m + 1) totalSec
      rw [hmid, hrhs]
    have hcomm : b1 * T2 = T2 * b1 := Nat.mul_comm b1 T2
    change b1 * (m + 1) * (1 + c1 a1 + totalSec) ≤ b1 * (m + 1) + T1 * (m + 1) + T2 * b1
    rw [hexpand]
    omega

/-- End-to-end `k`-tape trajectory offset-averaging theorem: directly from unit-move
    head trajectories with `<= T1` primary moves and `<= T2` total secondary moves,
    some shifted partition tuple `(a1, a_sec)` satisfies the exact visit bound. -/
theorem k_tape_trajectory_offset_averaging {s b1 b2 T1 T2 : Nat}
    (hb1 : 0 < b1) (hb2 : 0 < b2)
    (p1 : Int) (steps1 : List Int)
    (p_sec : Fin s -> Int) (steps_sec : Fin s -> List Int)
    (hunit1 : ∀ d, d ∈ steps1 -> d = 0 ∨ d = 1 ∨ d = -1)
    (hunit_sec : ∀ h d, d ∈ steps_sec h -> d = 0 ∨ d = 1 ∨ d = -1)
    (hT1 : nonStationaryCount steps1 ≤ T1)
    (hT2 : finSum (fun h : Fin s => nonStationaryCount (steps_sec h)) ≤ T2) :
    ∃ (a1 : Fin b1) (a_sec : Fin s -> Fin b2),
      b1 * b2 * (1 + trajCrossings b1 a1 p1 steps1 +
          finSum (fun h : Fin s => trajCrossings b2 (a_sec h) (p_sec h) (steps_sec h))) ≤
        b1 * b2 + T1 * b2 + T2 * b1 := by
  exact k_tape_offset_averaging hb1 hb2
    (fun a1 => trajCrossings b1 a1 p1 steps1)
    (fun h a2 => trajCrossings b2 a2 (p_sec h) (steps_sec h))
    (Nat.le_trans (finSum_trajCrossings_le_moves hb1 p1 steps1 hunit1) hT1)
    (Nat.le_trans
      (finSum_le_finSum _ _ (fun h =>
        finSum_trajCrossings_le_moves hb2 (p_sec h) (steps_sec h) (hunit_sec h)))
      hT2)

/-- Concrete non-vacuous 2-tape witness (`b1 = 4`, `b2 = 3`, `T1 = 10`, `T2 = 4`):
    explicit trajectory and offset pair `(a1 = 3, a2 = 0)` achieving `R = 2`
    (`4 * 3 * 2 = 24 <= 4 * 3 + 10 * 3 + 4 * 4 = 58`). -/
theorem concrete_2tape_offset_witness :
    let steps1 : List Int := [1, 1, 1, 1, 1, 1, -1, -1, 1, 1]
    let steps2 : List Int := [1, 0, 0, 1, 0, -1, 0, 0, 1, 0]
    let a1 : Fin 4 := ⟨3, by decide⟩
    let a2 : Fin 3 := ⟨0, by decide⟩
    nonStationaryCount steps1 = 10 ∧
    nonStationaryCount steps2 = 4 ∧
    trajCrossings 4 a1 0 steps1 = 1 ∧
    trajCrossings 3 a2 0 steps2 = 0 ∧
    4 * 3 * (1 + trajCrossings 4 a1 0 steps1 + trajCrossings 3 a2 0 steps2) ≤
      4 * 3 + 10 * 3 + 4 * 4 := by
  decide

end MultitapeReplay
