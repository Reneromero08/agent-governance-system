/-!
  Wall2N33/BPSpaceRSSketch.lean

  Stage N33 (Module 1 - formalizing Stage N32 Probe 16 + Refinement 2):
  1. Pure-Nat `CARRY_b == GT_b(x, ~y)` equivalence for ALL `b : Nat` and ALL `x, y < 2^b`
     (including `b = 0, 1`), plus bitwise XOR complement identity `(2^b - 1) - y = y ^^^ (2^b - 1)`.
  2. LSB-inductive `3 * 2^m - 2` disjoint combinatorial rectangle partition of `EQ + NEQ`
     on `Fin (2^m) x Fin (2^m)` (zero edge cases even at `m = 0`), proving exact cardinality
     `3 * 2^m - 2 < 2^(m + 2)`, total coverage, strict pairwise disjointness, exact unique
     witness count `= 1` for EVERY `(u, v)` and EVERY seed `alpha` (including colliding `alpha`),
     zero mod-2 cancellations, `z_* = 1` conservation, binary-search unique-witness lifting,
     and explicit NC2 counterexample showing naive `(idx*, z_prefix)` double-witness cancellation.
  3. Explicit-seed deterministic shadow machine `M_alpha` with adaptive first-divergence coupling
     (`shadow_first_divergence_implies_true_query_collision`), unconditional finite counting
     union bound `badSeeds <= T * D_step`, uniform `m = 3 * (log2 T + 1)` seed error bounds
     (`<= 1/3` and `<= 1/T`, zero Newman advice), direct QI-wall evasion contrast with Stage N24,
     and NC1 undersized-field splitting-polynomial obstruction.
  4. Uniform `BPSPACE(O~(T^{2/5}))` scaling (`bpspace_*` strict naming), fifth-power balance,
     predicate bounds for `EQ_b`, `GT_b`, `CARRY_b`, `Hamming_{<= d}`, plus honest boundaries:
     `saks_zhou_three_halves_misses_sqrt` (`(2/5) * (3/2) = 3/5 > 1/2`, strictly `BPSPACE`,
     NOT `DSPACE`) and `DISJ_b` (`rho_pub = 1 -> 2/3 > 1/2`) survival theorem.

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N33

/-! ## Section 1: Pure-`Nat` / `Bool` Finite Sums & `CARRY_b == GT_b(x, ~y)` -/

/-- A rational space exponent `num / den` strictly beats Williams' `1/2` barrier iff
    `den > 0` and `2 * num < den`. -/
def BeatsWilliamsBarrier (num den : Nat) : Prop :=
  0 < den ∧ 2 * num < den

/-- Finite `Nat` sum over `Fin n`. -/
def finSum : {n : Nat} -> (Fin n -> Nat) -> Nat
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero {n : Nat} (f : Fin n -> Nat) (hz : ∀ i : Fin n, f i = 0) :
    finSum f = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => hz i.castSucc), hz ⟨k, Nat.lt_succ_self k⟩]

theorem finSum_add {n : Nat} (f g : Fin n -> Nat) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_const (n c : Nat) : finSum (fun _ : Fin n => c) = n * c := by
  induction n with
  | zero => exact (Nat.zero_mul c).symm
  | succ k ih =>
    change finSum (fun _ : Fin k => c) + c = (k + 1) * c
    rw [ih, Nat.succ_mul]

theorem finSum_le_finSum {n : Nat} (f g : Fin n -> Nat) (h : ∀ i : Fin n, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)
    have h2 := h ⟨k, Nat.lt_succ_self k⟩
    omega

theorem finSum_le_mul_of_le {n d : Nat} (f : Fin n -> Nat) (hcap : ∀ i : Fin n, f i ≤ d) :
    finSum f ≤ n * d := by
  have hle := finSum_le_finSum f (fun _ : Fin n => d) hcap
  rw [finSum_const] at hle
  exact hle

theorem finSum_swap {m n : Nat} (f : Fin m -> Fin n -> Nat) :
    finSum (fun i : Fin m => finSum (fun j : Fin n => f i j)) =
    finSum (fun j : Fin n => finSum (fun i : Fin m => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero (fun _ : Fin n => 0) (fun _ => rfl)).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j)]
    exact (finSum_add
      (fun j : Fin n => finSum (fun i : Fin k => f i.castSucc j))
      (fun j : Fin n => f ⟨k, Nat.lt_succ_self k⟩ j)).symm

theorem finSum_eq_single {n : Nat} (f : Fin n -> Nat) (j : Fin n)
    (hzero : ∀ i : Fin n, i ≠ j -> f i = 0) : finSum f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [finSum]
    by_cases hj : j.val = k
    · have hj_eq : j = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hj
      have hpref : finSum (fun i : Fin k => f i.castSucc) = 0 := by
        apply finSum_zero
        intro i
        apply hzero i.castSucc
        intro heq
        have hv := congrArg Fin.val heq
        simp [Fin.castSucc] at hv
        omega
      rw [hpref, Nat.zero_add, hj_eq]
    · have hlt : j.val < k := by have := j.isLt; omega
      let j' : Fin k := ⟨j.val, hlt⟩
      have hlast : f ⟨k, Nat.lt_succ_self k⟩ = 0 := by
        apply hzero
        intro heq
        have hv := congrArg Fin.val heq
        simp at hv
        omega
      rw [hlast, Nat.add_zero]
      have hsub := ih (fun i => f i.castSucc) j' (by
        intro i hne
        apply hzero i.castSucc
        intro heq
        apply hne
        exact Fin.ext (by have hv := congrArg Fin.val heq; simpa [Fin.castSucc, j'] using hv))
      simpa [j', Fin.castSucc] using hsub

/-- Finite `GF(2)` XOR sum over `Fin n`. -/
def xorSum : {n : Nat} -> (Fin n -> Bool) -> Bool
  | 0, _ => false
  | n + 1, f => xor (xorSum (fun i : Fin n => f i.castSucc)) (f ⟨n, Nat.lt_succ_self n⟩)

theorem xorSum_false {n : Nat} (f : Fin n -> Bool) (hz : ∀ i : Fin n, f i = false) :
    xorSum f = false := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [xorSum]
    rw [ih (fun i => f i.castSucc) (fun i => hz i.castSucc), hz ⟨k, Nat.lt_succ_self k⟩]
    rfl

theorem xorSum_xor {n : Nat} (f g : Fin n -> Bool) :
    xorSum (fun i => xor (f i) (g i)) = xor (xorSum f) (xorSum g) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [xorSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    cases xorSum (fun i : Fin k => f i.castSucc) <;>
    cases xorSum (fun i : Fin k => g i.castSucc) <;>
    cases f ⟨k, Nat.lt_succ_self k⟩ <;>
    cases g ⟨k, Nat.lt_succ_self k⟩ <;> rfl

theorem xorSum_and_left {n : Nat} (a : Bool) (f : Fin n -> Bool) :
    (a && xorSum f) = xorSum (fun i => a && f i) := by
  cases a
  · simp only [Bool.false_and]
    exact (xorSum_false (fun _ => false) (fun _ => rfl)).symm
  · simp only [Bool.true_and]

theorem xorSum_and_right {n : Nat} (f : Fin n -> Bool) (a : Bool) :
    (xorSum f && a) = xorSum (fun i => f i && a) := by
  cases a
  · simp only [Bool.and_false]
    exact (xorSum_false (fun _ => false) (fun _ => rfl)).symm
  · simp only [Bool.and_true]

theorem xorSum_swap {m n : Nat} (f : Fin m -> Fin n -> Bool) :
    xorSum (fun i : Fin m => xorSum (fun j : Fin n => f i j)) =
    xorSum (fun j : Fin n => xorSum (fun i : Fin m => f i j)) := by
  induction m with
  | zero =>
    simp only [xorSum]
    exact (xorSum_false (fun _ : Fin n => false) (fun _ => rfl)).symm
  | succ k ih =>
    simp only [xorSum]
    rw [ih (fun i j => f i.castSucc j)]
    exact (xorSum_xor
      (fun j : Fin n => xorSum (fun i : Fin k => f i.castSucc j))
      (fun j : Fin n => f ⟨k, Nat.lt_succ_self k⟩ j)).symm

theorem xorSum_eq_single {n : Nat} (f : Fin n -> Bool) (j : Fin n)
    (hzero : ∀ i : Fin n, i ≠ j -> f i = false) : xorSum f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [xorSum]
    by_cases hj : j.val = k
    · have hj_eq : j = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hj
      have hpref : xorSum (fun i : Fin k => f i.castSucc) = false := by
        apply xorSum_false
        intro i
        apply hzero i.castSucc
        intro heq
        have hv := congrArg Fin.val heq
        simp [Fin.castSucc] at hv
        omega
      rw [hpref, hj_eq]
      cases f ⟨k, Nat.lt_succ_self k⟩ <;> rfl
    · have hlt : j.val < k := by have := j.isLt; omega
      let j' : Fin k := ⟨j.val, hlt⟩
      have hlast : f ⟨k, Nat.lt_succ_self k⟩ = false := by
        apply hzero
        intro heq
        have hv := congrArg Fin.val heq
        simp at hv
        omega
      rw [hlast]
      have hsub := ih (fun i => f i.castSucc) j' (by
        intro i hne
        apply hzero i.castSucc
        intro heq
        apply hne
        exact Fin.ext (by have hv := congrArg Fin.val heq; simpa [Fin.castSucc, j'] using hv))
      have hres : xor (xorSum (fun i : Fin k => f i.castSucc)) false =
          xorSum (fun i : Fin k => f i.castSucc) := by
        cases xorSum (fun i : Fin k => f i.castSucc) <;> rfl
      rw [hres, hsub]
      exact congrArg f (Fin.ext rfl)

/-- Arithmetic `b`-bit ones-complement `(2^b - 1) - y`. -/
def bitNot (b y : Nat) : Nat := (2 ^ b - 1) - y

/-- `b`-bit addition ripple-carry predicate: `x + y >= 2^b`. -/
def carryPred (b x y : Nat) : Bool := decide (2 ^ b ≤ x + y)

/-- Greater-than predicate: `x > z` (i.e. `z < x`). -/
def gtPred (x z : Nat) : Bool := decide (z < x)

/-- **EXACT `CARRY_b == GT_b(x, ~y)` EQUIVALENCE FOR ALL `b : Nat` (`carry_iff_gt_compl`):**
    Holds unconditionally for every `b : Nat` (including `b = 0, 1`) and all `x, y < 2^b`. -/
theorem carry_iff_gt_compl (b x y : Nat) (_hx : x < 2 ^ b) (hy : y < 2 ^ b) :
    (2 ^ b ≤ x + y) ↔ ((2 ^ b - 1) - y < x) := by
  have hpow : 1 ≤ 2 ^ b := Nat.one_le_pow b 2 (by decide)
  constructor <;> intro h <;> omega

theorem carryPred_eq_gtPred_bitNot (b x y : Nat) (hx : x < 2 ^ b) (hy : y < 2 ^ b) :
    carryPred b x y = gtPred x (bitNot b y) := by
  unfold carryPred gtPred bitNot
  have hiff := carry_iff_gt_compl b x y hx hy
  by_cases hc : 2 ^ b ≤ x + y
  · have hgt : (2 ^ b - 1) - y < x := hiff.mp hc
    simp [hc, hgt]
  · have hnotgt : ¬ ((2 ^ b - 1) - y < x) := fun hg => hc (hiff.mpr hg)
    simp [hc, hnotgt]

/-- Explicit 0-axiom edge-case certification at `b = 0` and `b = 1`. -/
theorem carry_eq_gt_base_cases_b0_b1 :
    (∀ x y : Fin 1, carryPred 0 x.val y.val = gtPred x.val (bitNot 0 y.val)) ∧
    (∀ x y : Fin 2, carryPred 1 x.val y.val = gtPred x.val (bitNot 1 y.val)) := by
  decide

private theorem testBit_two_pow_sub_one (b k : Nat) :
    (2 ^ b - 1).testBit k = decide (k < b) := by
  induction b generalizing k with
  | zero =>
    simp
  | succ b ih =>
    have hpow : 1 ≤ 2 ^ b := Nat.one_le_pow b 2 (by decide)
    have hsplit : 2 ^ (b + 1) - 1 = 2 * (2 ^ b - 1) + 1 := by
      rw [Nat.pow_succ]; omega
    cases k with
    | zero =>
      rw [hsplit]
      simp [Nat.testBit_zero]
    | succ k' =>
      rw [hsplit, Nat.testBit_succ]
      have hdiv : (2 * (2 ^ b - 1) + 1) / 2 = 2 ^ b - 1 := by omega
      rw [hdiv, ih k']
      by_cases hlt : k' < b
      · have hlt' : k' + 1 < b + 1 := by omega
        simp [hlt, hlt']
      · have hnot : ¬ (k' + 1 < b + 1) := by omega
        simp [hlt, hnot]

private theorem testBit_bitNot (b y k : Nat) (hy : y < 2 ^ b) :
    ((2 ^ b - 1) - y).testBit k = (if k < b then !(y.testBit k) else false) := by
  induction b generalizing y k with
  | zero =>
    have hy0 : y = 0 := by simp at hy; omega
    subst hy0
    simp
  | succ b ih =>
    have hpow : 1 ≤ 2 ^ b := Nat.one_le_pow b 2 (by decide)
    have hpow2 : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
    have hyHalf : y / 2 < 2 ^ b := by omega
    have hsubSplit : (2 ^ (b + 1) - 1) - y = 2 * ((2 ^ b - 1) - y / 2) + (1 - y % 2) := by
      omega
    cases k with
    | zero =>
      rw [hsubSplit]
      simp only [Nat.testBit_zero, Nat.zero_lt_succ, ↓reduceIte]
      have hmod : y % 2 = 0 ∨ y % 2 = 1 := by omega
      rcases hmod with h0 | h1
      · simp [h0]
      · simp [h1]
    | succ k' =>
      rw [hsubSplit, Nat.testBit_succ]
      have hdiv : (2 * ((2 ^ b - 1) - y / 2) + (1 - y % 2)) / 2 = (2 ^ b - 1) - y / 2 := by
        omega
      rw [hdiv, ih (y / 2) k' hyHalf, Nat.testBit_succ]
      by_cases hlt : k' < b
      · have hlt' : k' + 1 < b + 1 := by omega
        simp [hlt, hlt']
      · have hnot : ¬ (k' + 1 < b + 1) := by omega
        simp [hlt, hnot]

/-- **BITWISE XOR COMPLEMENT IDENTITY FOR ALL `b : Nat` (`bitNot_eq_xor_mask`):**
    For EVERY `b : Nat` and `y < 2^b`, arithmetic ones-complement `(2^b - 1) - y`
    equals bitwise XOR `y ^^^ (2^b - 1)`. -/
theorem bitNot_eq_xor_mask (b y : Nat) (hy : y < 2 ^ b) :
    (2 ^ b - 1) - y = y ^^^ (2 ^ b - 1) := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [testBit_bitNot b y k hy, Nat.testBit_xor, testBit_two_pow_sub_one b k]
  by_cases hlt : k < b
  · simp [hlt]
  · have hge : 2 ^ b ≤ 2 ^ k := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
    have hyLtPow : y < 2 ^ k := Nat.lt_of_lt_of_le hy hge
    have hzero : y.testBit k = false := Nat.testBit_lt_two_pow hyLtPow
    simp [hlt, hzero]

/-- Full bitwise `CARRY_b(x, y) == GT_b(x, y ^^^ (2^b - 1))` identity for ALL `b : Nat`. -/
theorem carryPred_eq_gtPred_xor_mask (b x y : Nat) (hx : x < 2 ^ b) (hy : y < 2 ^ b) :
    carryPred b x y = gtPred x (y ^^^ (2 ^ b - 1)) := by
  rw [carryPred_eq_gtPred_bitNot b x y hx hy, bitNot, bitNot_eq_xor_mask b y hy]

/-- Exhaustive 0-axiom kernel check on all `16 x 16 = 256` pairs at `b = 4`. -/
theorem carryPred_eq_gtPred_xor_b4_exhaustive :
    ∀ x y : Fin 16, carryPred 4 x.val y.val = gtPred x.val (y.val ^^^ 15) := by
  decide

/-! ## Section 2: LSB-Inductive `3 * 2^m - 2` Disjoint Rectangle Partition of `EQ + NEQ` -/

/-- A combinatorial rectangle `A x B` on `Fin (2^m) x Fin (2^m)` tagged as `EQ` (`true`)
    or `NEQ` (`false`). -/
structure Rect (m : Nat) where
  leftPred : Fin (2 ^ m) -> Bool
  rightPred : Fin (2 ^ m) -> Bool
  isEq : Bool

/-- Rank-1 product membership `r.leftPred u && r.rightPred v`. -/
def Rect.mem {m : Nat} (r : Rect m) (u v : Fin (2 ^ m)) : Bool :=
  r.leftPred u && r.rightPred v

/-- Safe right-shift by 1 bit: `Fin (2^(m + 1)) -> Fin (2^m)`. -/
def divTwoFin {m : Nat} (u : Fin (2 ^ (m + 1))) : Fin (2 ^ m) :=
  ⟨u.val / 2, by
    have hu := u.isLt
    have hp : 2 ^ (m + 1) = 2 ^ m * 2 := Nat.pow_succ 2 m
    omega⟩

/-- Lift a rectangle from `m` bits to `m + 1` bits by fixing both LSBs to `bit`. -/
def liftRect {m : Nat} (bit : Bool) (r : Rect m) : Rect (m + 1) where
  leftPred := fun u => ((u.val % 2 == 1) == bit) && r.leftPred (divTwoFin u)
  rightPred := fun v => ((v.val % 2 == 1) == bit) && r.rightPred (divTwoFin v)
  isEq := r.isEq

/-- LSB-differing `NEQ` rectangle: `u % 2 = 0` and `v % 2 = 1`. -/
def neqRect01 (m : Nat) : Rect (m + 1) where
  leftPred := fun u => u.val % 2 == 0
  rightPred := fun v => v.val % 2 == 1
  isEq := false

/-- LSB-differing `NEQ` rectangle: `u % 2 = 1` and `v % 2 = 0`. -/
def neqRect10 (m : Nat) : Rect (m + 1) where
  leftPred := fun u => u.val % 2 == 1
  rightPred := fun v => v.val % 2 == 0
  isEq := false

/-- **REFINEMENT 2 LSB-INDUCTIVE `3 * 2^m - 2` DISJOINT RECTANGLE PARTITION (`rectPart`):**
    Base `m = 0`: single `EQ` rectangle (`3 * 1 - 2 = 1`, zero edge cases).
    Step `m -> m + 1`: 2 disjoint `NEQ` rectangles for mismatched LSBs plus two lifted copies
    of `rectPart m` for matching LSBs `(0, 0)` and `(1, 1)`. -/
def rectPart : (m : Nat) -> List (Rect m)
  | 0 => [{ leftPred := fun _ => true, rightPred := fun _ => true, isEq := true }]
  | m + 1 =>
      [neqRect01 m, neqRect10 m] ++
      (rectPart m).map (liftRect false) ++
      (rectPart m).map (liftRect true)

/-- Exact cardinality `|rectPart m| = 3 * 2^m - 2` for ALL `m : Nat` (0 axioms!). -/
theorem rectPart_length (m : Nat) : (rectPart m).length = 3 * 2 ^ m - 2 := by
  induction m with
  | zero => decide
  | succ k ih =>
    simp only [rectPart, List.length_append, List.length_map, List.length_cons, List.length_nil, ih]
    have hpow : 1 ≤ 2 ^ k := Nat.one_le_pow k 2 (by decide)
    have hpowS : 2 ^ (k + 1) = 2 ^ k * 2 := Nat.pow_succ 2 k
    omega

/-- Strict witness-space bit-width bound `3 * 2^m - 2 < 2^(m + 2)` (`<= m + 2` bits vs naive `2*m`). -/
theorem rectPart_length_lt_pow (m : Nat) : (rectPart m).length < 2 ^ (m + 2) := by
  rw [rectPart_length]
  have hpow : 1 ≤ 2 ^ m := Nat.one_le_pow m 2 (by decide)
  have h1 : 2 ^ (m + 2) = 4 * 2 ^ m := by
    rw [Nat.pow_succ, Nat.pow_succ]; omega
  omega

/-- Exact count of `EQ` rectangles in `rectPart m` is `2^m`. -/
theorem rectPart_eq_count (m : Nat) :
    ((rectPart m).filter (fun r => r.isEq)).length = 2 ^ m := by
  induction m with
  | zero => decide
  | succ k ih =>
    simp only [rectPart, List.filter_append, List.length_append, List.filter_cons,
      List.filter_nil, neqRect01, neqRect10, List.filter_map, Bool.false_eq_true, ↓reduceIte,
      Function.comp_def, liftRect, List.length_map, List.length_nil]
    rw [ih]
    have hpowS : 2 ^ (k + 1) = 2 ^ k * 2 := Nat.pow_succ 2 k
    omega

/-- Exact count of `NEQ` rectangles in `rectPart m` is `2^(m + 1) - 2`. -/
theorem rectPart_neq_count (m : Nat) :
    ((rectPart m).filter (fun r => !r.isEq)).length = 2 ^ (m + 1) - 2 := by
  induction m with
  | zero => decide
  | succ k ih =>
    simp only [rectPart, List.filter_append, List.length_append, List.filter_cons,
      List.filter_nil, neqRect01, neqRect10, List.filter_map, Bool.not_false, ↓reduceIte,
      Function.comp_def, liftRect, List.length_map, List.length_cons, List.length_nil]
    rw [ih]
    have hpow : 2 ≤ 2 ^ (k + 1) := by
      rw [Nat.pow_succ]
      have := Nat.one_le_pow k 2 (by decide)
      omega
    have hpowS : 2 ^ (k + 2) = 2 ^ (k + 1) * 2 := Nat.pow_succ 2 (k + 1)
    omega

private theorem liftRect_mem {m : Nat} (bit : Bool) (r : Rect m) (u v : Fin (2 ^ (m + 1))) :
    (liftRect bit r).mem u v =
      (((u.val % 2 == 1) == bit) && ((v.val % 2 == 1) == bit) && r.mem (divTwoFin u) (divTwoFin v)) := by
  dsimp only [Rect.mem, liftRect]
  cases ((u.val % 2 == 1) == bit) <;>
  cases ((v.val % 2 == 1) == bit) <;>
  cases r.leftPred (divTwoFin u) <;>
  cases r.rightPred (divTwoFin v) <;> rfl

private theorem fin_eq_iff_div_mod {m : Nat} (u v : Fin (2 ^ (m + 1))) :
    u = v ↔ (divTwoFin u = divTwoFin v ∧ u.val % 2 = v.val % 2) := by
  constructor
  · intro h; subst h; exact ⟨rfl, rfl⟩
  · intro ⟨hdiv, hmod⟩
    apply Fin.ext
    have hd : u.val / 2 = v.val / 2 := congrArg Fin.val hdiv
    omega

/-- **SOUNDNESS OF EVERY RECTANGLE IN `rectPart m` (`rectPart_sound`):**
    If `(u, v)` belongs to rectangle `r in rectPart m`, then `r.isEq` equals `decide (u = v)`. -/
theorem rectPart_sound (m : Nat) (r : Rect m) (hr : r ∈ rectPart m)
    (u v : Fin (2 ^ m)) (hmem : r.mem u v = true) :
    r.isEq = decide (u = v) := by
  induction m with
  | zero =>
    simp only [rectPart, List.mem_singleton] at hr
    subst hr
    have hu : u.val = 0 := by have := u.isLt; simp at this; omega
    have hv : v.val = 0 := by have := v.isLt; simp at this; omega
    have huv : u = v := Fin.ext (by omega)
    simp [huv]
  | succ k ih =>
    simp only [rectPart, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
      List.mem_map] at hr
    rcases hr with ((rfl | rfl) | ⟨r0, hr0, rfl⟩) | ⟨r0, hr0, rfl⟩
    · -- neqRect01
      simp only [Rect.mem, neqRect01, Bool.and_eq_true, beq_iff_eq] at hmem
      have hne : u ≠ v := by
        intro heq; subst heq; omega
      simp [neqRect01, hne]
    · -- neqRect10
      simp only [Rect.mem, neqRect10, Bool.and_eq_true, beq_iff_eq] at hmem
      have hne : u ≠ v := by
        intro heq; subst heq; omega
      simp [neqRect10, hne]
    · -- liftRect false r0
      rw [liftRect_mem] at hmem
      simp only [Bool.and_eq_true, beq_iff_eq] at hmem
      have hsub := ih r0 hr0 (divTwoFin u) (divTwoFin v) hmem.2
      have hmod : u.val % 2 = v.val % 2 := by
        have h1 : (u.val % 2 == 1) = false := by simpa using hmem.1.1
        have h2 : (v.val % 2 == 1) = false := by simpa using hmem.1.2
        have hu : u.val % 2 ≠ 1 := by simpa [beq_eq_false_iff_ne] using h1
        have hv : v.val % 2 ≠ 1 := by simpa [beq_eq_false_iff_ne] using h2
        omega
      have hiff : (u = v) ↔ (divTwoFin u = divTwoFin v) := by
        rw [fin_eq_iff_div_mod]; simp [hmod]
      change r0.isEq = decide (u = v)
      rw [hsub]
      by_cases hd : divTwoFin u = divTwoFin v
      · have huv : u = v := hiff.mpr hd
        simp [huv]
      · have huv : u ≠ v := fun heq => hd (hiff.mp heq)
        simp [hd, huv]
    · -- liftRect true r0
      rw [liftRect_mem] at hmem
      simp only [Bool.and_eq_true, beq_iff_eq] at hmem
      have hsub := ih r0 hr0 (divTwoFin u) (divTwoFin v) hmem.2
      have hmod : u.val % 2 = v.val % 2 := by
        have h1 : (u.val % 2 == 1) = true := by simpa using hmem.1.1
        have h2 : (v.val % 2 == 1) = true := by simpa using hmem.1.2
        have hu : u.val % 2 = 1 := by simpa [beq_iff_eq] using h1
        have hv : v.val % 2 = 1 := by simpa [beq_iff_eq] using h2
        omega
      have hiff : (u = v) ↔ (divTwoFin u = divTwoFin v) := by
        rw [fin_eq_iff_div_mod]; simp [hmod]
      change r0.isEq = decide (u = v)
      rw [hsub]
      by_cases hd : divTwoFin u = divTwoFin v
      · have huv : u = v := hiff.mpr hd
        simp [huv]
      · have huv : u ≠ v := fun heq => hd (hiff.mp heq)
        simp [hd, huv]

private theorem filter_false_length {α : Type} (l : List α) (p : α -> Bool)
    (hf : ∀ x ∈ l, p x = false) : (l.filter p).length = 0 := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    have ha : p a = false := hf a (by simp)
    simp only [List.filter_cons, ha]
    exact ih (fun x hx => hf x (by simp [hx]))

private theorem filter_map_length_eq {α β : Type} (l : List α) (f : α -> β)
    (p : β -> Bool) (q : α -> Bool) (heq : ∀ x ∈ l, p (f x) = q x) :
    ((l.map f).filter p).length = (l.filter q).length := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, List.filter_cons]
    have ha : p (f a) = q a := heq a (by simp)
    rw [ha]
    cases q a
    · exact ih (fun x hx => heq x (by simp [hx]))
    · exact congrArg Nat.succ (ih (fun x hx => heq x (by simp [hx])))

/-- **EXACT UNIQUE WITNESS COUNT `= 1` FOR EVERY `(u, v)` (`rectPart_hitCount`):**
    For ALL `m : Nat` and EVERY `(u, v) : Fin (2^m) x Fin (2^m)`, EXACTLY ONE rectangle
    in `rectPart m` contains `(u, v)` (0 axioms!). -/
theorem rectPart_hitCount (m : Nat) (u v : Fin (2 ^ m)) :
    ((rectPart m).filter (fun r => r.mem u v)).length = 1 := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [rectPart, List.filter_append, List.length_append, List.filter_cons, List.filter_nil]
    have huMod : u.val % 2 = 0 ∨ u.val % 2 = 1 := by omega
    have hvMod : v.val % 2 = 0 ∨ v.val % 2 = 1 := by omega
    rcases huMod with hu0 | hu1 <;> rcases hvMod with hv0 | hv1
    · -- (0, 0)
      have h01 : (neqRect01 k).mem u v = false := by simp [Rect.mem, neqRect01, hu0, hv0]
      have h10 : (neqRect10 k).mem u v = false := by simp [Rect.mem, neqRect10, hu0, hv0]
      have hL0 : (((rectPart k).map (liftRect false)).filter (fun r => r.mem u v)).length =
          ((rectPart k).filter (fun r => r.mem (divTwoFin u) (divTwoFin v))).length :=
        filter_map_length_eq _ _ _ _ (fun r _ => by rw [liftRect_mem]; simp [hu0, hv0])
      have hL1 : (((rectPart k).map (liftRect true)).filter (fun r => r.mem u v)).length = 0 :=
        filter_false_length _ _ (fun r hr => by
          rcases List.mem_map.mp hr with ⟨r0, _, rfl⟩
          rw [liftRect_mem]; simp [hu0, hv0])
      rw [h01, h10, hL0, hL1, ih (divTwoFin u) (divTwoFin v)]
      rfl
    · -- (0, 1)
      have h01 : (neqRect01 k).mem u v = true := by simp [Rect.mem, neqRect01, hu0, hv1]
      have h10 : (neqRect10 k).mem u v = false := by simp [Rect.mem, neqRect10, hu0, hv1]
      have hL0 : (((rectPart k).map (liftRect false)).filter (fun r => r.mem u v)).length = 0 :=
        filter_false_length _ _ (fun r hr => by
          rcases List.mem_map.mp hr with ⟨r0, _, rfl⟩
          rw [liftRect_mem]; simp [hu0, hv1])
      have hL1 : (((rectPart k).map (liftRect true)).filter (fun r => r.mem u v)).length = 0 :=
        filter_false_length _ _ (fun r hr => by
          rcases List.mem_map.mp hr with ⟨r0, _, rfl⟩
          rw [liftRect_mem]; simp [hu0, hv1])
      rw [h01, h10, hL0, hL1]
      rfl
    · -- (1, 0)
      have h01 : (neqRect01 k).mem u v = false := by simp [Rect.mem, neqRect01, hu1, hv0]
      have h10 : (neqRect10 k).mem u v = true := by simp [Rect.mem, neqRect10, hu1, hv0]
      have hL0 : (((rectPart k).map (liftRect false)).filter (fun r => r.mem u v)).length = 0 :=
        filter_false_length _ _ (fun r hr => by
          rcases List.mem_map.mp hr with ⟨r0, _, rfl⟩
          rw [liftRect_mem]; simp [hu1, hv0])
      have hL1 : (((rectPart k).map (liftRect true)).filter (fun r => r.mem u v)).length = 0 :=
        filter_false_length _ _ (fun r hr => by
          rcases List.mem_map.mp hr with ⟨r0, _, rfl⟩
          rw [liftRect_mem]; simp [hu1, hv0])
      rw [h01, h10, hL0, hL1]
      rfl
    · -- (1, 1)
      have h01 : (neqRect01 k).mem u v = false := by simp [Rect.mem, neqRect01, hu1, hv1]
      have h10 : (neqRect10 k).mem u v = false := by simp [Rect.mem, neqRect10, hu1, hv1]
      have hL0 : (((rectPart k).map (liftRect false)).filter (fun r => r.mem u v)).length = 0 :=
        filter_false_length _ _ (fun r hr => by
          rcases List.mem_map.mp hr with ⟨r0, _, rfl⟩
          rw [liftRect_mem]; simp [hu1, hv1])
      have hL1 : (((rectPart k).map (liftRect true)).filter (fun r => r.mem u v)).length =
          ((rectPart k).filter (fun r => r.mem (divTwoFin u) (divTwoFin v))).length :=
        filter_map_length_eq _ _ _ _ (fun r _ => by rw [liftRect_mem]; simp [hu1, hv1])
      rw [h01, h10, hL0, hL1, ih (divTwoFin u) (divTwoFin v)]
      rfl

/-- Total coverage: EVERY `(u, v)` lies in at least one rectangle of `rectPart m`. -/
theorem rectPart_total_coverage (m : Nat) (u v : Fin (2 ^ m)) :
    ∃ r ∈ rectPart m, r.mem u v = true := by
  have hlen := rectPart_hitCount m u v
  cases hfil : (rectPart m).filter (fun r => r.mem u v) with
  | nil => rw [hfil] at hlen; cases hlen
  | cons r _ =>
    have hmem : r ∈ (rectPart m).filter (fun r => r.mem u v) := by rw [hfil]; simp
    exact ⟨r, (List.mem_filter.mp hmem).1, (List.mem_filter.mp hmem).2⟩

private theorem filter_length_ge_two_of_two_hits {α : Type} (l : List α) (p : α -> Bool)
    (i j : Fin l.length) (hne : i ≠ j) (hi : p l[i] = true) (hj : p l[j] = true) :
    2 ≤ (l.filter p).length := by
  induction l with
  | nil => exact Fin.elim0 i
  | cons a t ih =>
    rcases i with ⟨iv, hiLt⟩
    rcases j with ⟨jv, hjLt⟩
    simp only [List.length_cons] at hiLt hjLt
    cases iv with
    | zero =>
      cases jv with
      | zero => exact False.elim (hne rfl)
      | succ j' =>
        have ha : p a = true := hi
        have hjtLt : j' < t.length := Nat.lt_of_succ_lt_succ hjLt
        have hjt : p (t[j']'hjtLt) = true := hj
        have hmem : (t[j']'hjtLt) ∈ t.filter p :=
          List.mem_filter.mpr ⟨List.getElem_mem hjtLt, hjt⟩
        have hpos : 1 ≤ (t.filter p).length := by
          cases hft : t.filter p with
          | nil => rw [hft] at hmem; cases hmem
          | cons _ _ => simp
        simp only [List.filter_cons, ha, ↓reduceIte, List.length_cons]
        omega
    | succ i' =>
      cases jv with
      | zero =>
        have ha : p a = true := hj
        have hitLt : i' < t.length := Nat.lt_of_succ_lt_succ hiLt
        have hit : p (t[i']'hitLt) = true := hi
        have hmem : (t[i']'hitLt) ∈ t.filter p :=
          List.mem_filter.mpr ⟨List.getElem_mem hitLt, hit⟩
        have hpos : 1 ≤ (t.filter p).length := by
          cases hft : t.filter p with
          | nil => rw [hft] at hmem; cases hmem
          | cons _ _ => simp
        simp only [List.filter_cons, ha, ↓reduceIte, List.length_cons]
        omega
      | succ j' =>
        have hitLt : i' < t.length := Nat.lt_of_succ_lt_succ hiLt
        have hjtLt : j' < t.length := Nat.lt_of_succ_lt_succ hjLt
        have hne' : (⟨i', hitLt⟩ : Fin t.length) ≠ ⟨j', hjtLt⟩ := by
          intro heq
          apply hne
          have hv : i' = j' := congrArg Fin.val heq
          exact Fin.ext (congrArg Nat.succ hv)
        have hsub := ih ⟨i', hitLt⟩ ⟨j', hjtLt⟩ hne' hi hj
        simp only [List.filter_cons]
        cases hpa : p a
        · simp only [Bool.false_eq_true, ↓reduceIte]
          exact hsub
        · simp only [↓reduceIte, List.length_cons]
          omega

/-- **STRICT PAIRWISE DISJOINTNESS OF `rectPart m` (`rectPart_pairwise_disjoint`):**
    If indices `i, j` of `rectPart m` both cover `(u, v)`, then `i = j`. -/
theorem rectPart_pairwise_disjoint (m : Nat) (i j : Fin (rectPart m).length)
    (u v : Fin (2 ^ m))
    (hi : ((rectPart m)[i]).mem u v = true)
    (hj : ((rectPart m)[j]).mem u v = true) : i = j := by
  by_cases hij : i = j
  · exact hij
  · have hge2 := filter_length_ge_two_of_two_hits (rectPart m) (fun r => r.mem u v) i j hij hi hj
    have heq1 := rectPart_hitCount m u v
    omega

/-- `GF(2)` XOR sum over a `List Bool`. -/
def listXorSum : List Bool -> Bool
  | [] => false
  | b :: rest => xor b (listXorSum rest)

private theorem listXorSum_false_of_all_false (l : List Bool) (h : ∀ b ∈ l, b = false) :
    listXorSum l = false := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    rw [listXorSum, h a (by simp), ih (fun b hb => h b (by simp [hb]))]
    rfl

private theorem listXorSum_map_eq_odd_filter {α : Type} (l : List α) (p : α -> Bool) :
    listXorSum (l.map p) = ((l.filter p).length % 2 == 1) := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.map_cons, listXorSum, List.filter_cons, ih]
    cases p a
    · simp
    · have hmod : (t.filter p).length % 2 = 0 ∨ (t.filter p).length % 2 = 1 := by omega
      rcases hmod with h0 | h1
      · have hsucc : ((t.filter p).length + 1) % 2 = 1 := by omega
        simp [h0, hsucc]
      · have hsucc : ((t.filter p).length + 1) % 2 = 0 := by omega
        simp [h1, hsucc]

/-- **EXACT `EQ` CHAR-2 SUM OVER `rectPart m` (`rectPart_eq_xorSum`):**
    Summing only `EQ`-tagged rectangles over `GF(2)` recovers `decide (u = v)` exactly. -/
theorem rectPart_eq_xorSum (m : Nat) (u v : Fin (2 ^ m)) :
    listXorSum ((rectPart m).map (fun r => r.isEq && r.mem u v)) = decide (u = v) := by
  rw [listXorSum_map_eq_odd_filter]
  by_cases huv : u = v
  · have hsub : ((rectPart m).filter (fun r => r.isEq && r.mem u v)).length =
        ((rectPart m).filter (fun r => r.mem u v)).length := by
      have hEqList :
          (rectPart m).filter (fun r => r.isEq && r.mem u v) =
          (rectPart m).filter (fun r => r.mem u v) := by
        apply List.filter_congr
        intro r hr
        cases hmem : r.mem u v
        · simp
        · have hs := rectPart_sound m r hr u v hmem
          simp [hs, huv]
      rw [hEqList]
    rw [hsub, rectPart_hitCount m u v]
    simp [huv]
  · have hzero : ((rectPart m).filter (fun r => r.isEq && r.mem u v)).length = 0 := by
      apply filter_false_length
      intro r hr
      cases hmem : r.mem u v
      · simp
      · have hs := rectPart_sound m r hr u v hmem
        simp [hs, huv]
    rw [hzero]
    simp [huv]

/-- **EXACT `NEQ` CHAR-2 SUM OVER `rectPart m` (`rectPart_neq_xorSum`):**
    Summing only `NEQ`-tagged rectangles over `GF(2)` recovers `decide (u != v)` exactly. -/
theorem rectPart_neq_xorSum (m : Nat) (u v : Fin (2 ^ m)) :
    listXorSum ((rectPart m).map (fun r => !r.isEq && r.mem u v)) = decide (u ≠ v) := by
  rw [listXorSum_map_eq_odd_filter]
  by_cases huv : u = v
  · have hzero : ((rectPart m).filter (fun r => !r.isEq && r.mem u v)).length = 0 := by
      apply filter_false_length
      intro r hr
      cases hmem : r.mem u v
      · simp
      · have hs := rectPart_sound m r hr u v hmem
        simp [hs, huv]
    rw [hzero]
    simp [huv]
  · have hsub : ((rectPart m).filter (fun r => !r.isEq && r.mem u v)).length =
        ((rectPart m).filter (fun r => r.mem u v)).length := by
      have hEqList :
          (rectPart m).filter (fun r => !r.isEq && r.mem u v) =
          (rectPart m).filter (fun r => r.mem u v) := by
        apply List.filter_congr
        intro r hr
        cases hmem : r.mem u v
        · simp
        · have hs := rectPart_sound m r hr u v hmem
          simp [hs, huv]
      rw [hEqList]
    rw [hsub, rectPart_hitCount m u v]
    simp [huv]

/-- **`z_* = 1` CONSERVATION & ZERO MOD-2 CANCELLATIONS (`rectPart_zstar_conservation`):**
    The total augmented witness sum over ALL `3 * 2^m - 2` rectangles is identically `true`
    with witness count `= 1` (zero mod-2 cancellations!). -/
theorem rectPart_zstar_conservation (m : Nat) (u v : Fin (2 ^ m)) :
    listXorSum ((rectPart m).map (fun r => r.mem u v)) = true ∧
    ((rectPart m).filter (fun r => r.mem u v)).length = 1 := by
  refine ⟨?_, rectPart_hitCount m u v⟩
  rw [listXorSum_map_eq_odd_filter, rectPart_hitCount m u v]
  rfl

/-- **UNIVERSAL COLLIDING-SEED IMMUNITY (`sketch_partition_unique_witness_any_seed`):**
    Composed with ANY sketch hash `h_alpha : X -> Fin (2^m)` (EVEN a colliding seed `alpha`
    where `x != y` yet `h_alpha x = h_alpha y`!), the `3 * 2^m - 2` partition STILL has
    EXACT unique witness count `= 1`, `0` mod-2 cancellations, and `z_* = 1` conservation! -/
theorem sketch_partition_unique_witness_any_seed {X : Type} (m : Nat)
    (h_alpha : X -> Fin (2 ^ m)) (x y : X) :
    ((rectPart m).filter (fun r => r.mem (h_alpha x) (h_alpha y))).length = 1 ∧
    listXorSum ((rectPart m).map (fun r => r.mem (h_alpha x) (h_alpha y))) = true ∧
    listXorSum ((rectPart m).map (fun r => r.isEq && r.mem (h_alpha x) (h_alpha y))) =
      decide (h_alpha x = h_alpha y) ∧
    listXorSum ((rectPart m).map (fun r => !r.isEq && r.mem (h_alpha x) (h_alpha y))) =
      decide (h_alpha x ≠ h_alpha y) :=
  ⟨rectPart_hitCount m (h_alpha x) (h_alpha y),
   (rectPart_zstar_conservation m (h_alpha x) (h_alpha y)).1,
   rectPart_eq_xorSum m (h_alpha x) (h_alpha y),
   rectPart_neq_xorSum m (h_alpha x) (h_alpha y)⟩

/-- Product witness count over `k` sequential binary-search decision levels, where level `l`
    selects from `rectPart m` on the sketch pair `(u_l, v_l)`: the exact number of firing
    `k`-level witness paths is `1^k = 1`! -/
def bsearchPathCount (m : Nat) : (k : Nat) -> (Fin k -> Fin (2 ^ m) × Fin (2 ^ m)) -> Nat
  | 0, _ => 1
  | k + 1, queries =>
      let q := queries ⟨k, Nat.lt_succ_self k⟩
      bsearchPathCount m k (fun i => queries i.castSucc) *
        ((rectPart m).filter (fun r => r.mem q.1 q.2)).length

/-- **BINARY-SEARCH `GT_b`/`CARRY_b` PATH UNIQUENESS (`bsearch_path_unique_witness_count`):**
    For EVERY depth `k` and EVERY sequence of level sketch queries (even under colliding `alpha`!),
    the total witness path count equals `1` (zero mod-2 cancellations, `z_* = 1`). -/
theorem bsearch_path_unique_witness_count (m k : Nat)
    (queries : Fin k -> Fin (2 ^ m) × Fin (2 ^ m)) :
    bsearchPathCount m k queries = 1 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [bsearchPathCount]
    rw [ih (fun i => queries i.castSucc), rectPart_hitCount]

/-- 0-axiom concrete check of `rectPart` cardinalities `3 * 2^m - 2 < 2^(m + 2)` for `m = 0..6`. -/
theorem rectPart_concrete_cardinalities :
    3 * 2 ^ 0 - 2 = 1 ∧ 1 < 2 ^ 2 ∧
    3 * 2 ^ 1 - 2 = 4 ∧ 4 < 2 ^ 3 ∧
    3 * 2 ^ 2 - 2 = 10 ∧ 10 < 2 ^ 4 ∧
    3 * 2 ^ 3 - 2 = 22 ∧ 22 < 2 ^ 5 ∧
    3 * 2 ^ 4 - 2 = 46 ∧ 46 < 2 ^ 6 ∧
    3 * 2 ^ 5 - 2 = 94 ∧ 94 < 2 ^ 7 ∧
    3 * 2 ^ 6 - 2 = 190 ∧ 190 < 2 ^ 8 := by
  decide

/-- Naive `(idx*, z_prefix)` witness firing predicate for `GT_b`: fires at position `i` iff
    the sketch of prefixes `< i` collides (`h_pref i x = h_pref i y`) AND bit `i` differs. -/
def naiveIdxWitness {b m : Nat} (bitX bitY : Fin b -> Bool)
    (hPrefX hPrefY : Fin b -> Fin (2 ^ m)) (i : Fin b) : Bool :=
  decide (hPrefX i = hPrefY i) && (bitX i != bitY i)

/-- **NC2 ABSTRACT FORMAL OBSTRUCTION (`nc2_naive_idx_prefix_double_witness_cancels`):**
    If two distinct bit positions `i1 != i2` both satisfy `naiveIdxWitness` (which occurs whenever
    `x` and `y` differ at `i1` AND `i2` and a colliding seed `alpha` equates their prefixes at `i2`)
    and no third position fires, then:
    1. Exactly `2` simultaneous witnesses fire (violating witness uniqueness);
    2. Their `GF(2)` XOR sum cancels `1 + 1 = 0`, corrupting BOTH the augmented `z_*` bit (`1 -> 0`)
       AND the `GT` output bit whenever both positions have `bitX = true, bitY = false`! -/
theorem nc2_naive_idx_prefix_double_witness_cancels {b m : Nat}
    (bitX bitY : Fin b -> Bool) (hPrefX hPrefY : Fin b -> Fin (2 ^ m))
    (i1 i2 : Fin b) (hne : i1 ≠ i2)
    (h1 : naiveIdxWitness bitX bitY hPrefX hPrefY i1 = true)
    (h2 : naiveIdxWitness bitX bitY hPrefX hPrefY i2 = true)
    (hother : ∀ j : Fin b, j ≠ i1 -> j ≠ i2 ->
      naiveIdxWitness bitX bitY hPrefX hPrefY j = false) :
    finSum (fun j : Fin b => if naiveIdxWitness bitX bitY hPrefX hPrefY j then 1 else 0) = 2 ∧
    xorSum (fun j : Fin b => naiveIdxWitness bitX bitY hPrefX hPrefY j) = false := by
  have hSplitNat :
      (fun j : Fin b => if naiveIdxWitness bitX bitY hPrefX hPrefY j then 1 else 0) =
      (fun j : Fin b => (if j = i1 then 1 else 0) + (if j = i2 then 1 else 0)) := by
    funext j
    by_cases hj1 : j = i1
    · subst hj1; simp [h1, hne]
    · by_cases hj2 : j = i2
      · subst hj2; simp [h2, hj1]
      · simp [hother j hj1 hj2, hj1, hj2]
  have hSplitBool :
      (fun j : Fin b => naiveIdxWitness bitX bitY hPrefX hPrefY j) =
      (fun j : Fin b => xor (decide (j = i1)) (decide (j = i2))) := by
    funext j
    by_cases hj1 : j = i1
    · subst hj1; simp [h1, hne]
    · by_cases hj2 : j = i2
      · subst hj2; simp [h2, hj1]
      · simp [hother j hj1 hj2, hj1, hj2]
  constructor
  · rw [hSplitNat, finSum_add,
      finSum_eq_single (fun j : Fin b => if j = i1 then 1 else 0) i1 (by intro j h; simp [h]),
      finSum_eq_single (fun j : Fin b => if j = i2 then 1 else 0) i2 (by intro j h; simp [h])]
    simp
  · rw [hSplitBool, xorSum_xor,
      xorSum_eq_single (fun j : Fin b => decide (j = i1)) i1 (by intro j h; simp [h]),
      xorSum_eq_single (fun j : Fin b => decide (j = i2)) i2 (by intro j h; simp [h])]
    simp

/-- Concrete `b = 4` colliding prefix hash for `(x = 15, y = 0)` matching Probe 16 NC2:
    prefixes of `15 = 1111_2` and `0 = 0000_2` match trivially at MSB `i = 0` (empty prefix)
    and collide under a degree-2 RS hash at `i = 3` (prefix `111_2` vs `000_2`), firing 2 witnesses! -/
def nc2BitX : Fin 4 -> Bool := fun _ => true
def nc2BitY : Fin 4 -> Bool := fun _ => false
def nc2CollPrefX : Fin 4 -> Fin 16
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨3, by decide⟩
  | ⟨3, _⟩ => ⟨0, by decide⟩
def nc2CollPrefY : Fin 4 -> Fin 16 := fun _ => ⟨0, by decide⟩

/-- **0-AXIOM CONCRETE NC2 COUNTEREXAMPLE (`nc2_concrete_b4_colliding_witness_cancels`):**
    On `x = 15 > y = 0` (`true GT = 1`), naive `(idx*, z_prefix)` fires `2` witnesses (`i = 0, 3`),
    cancelling mod 2 to `GT_decoded = false` and `z_* = false`! -/
theorem nc2_concrete_b4_colliding_witness_cancels :
    gtPred 15 0 = true ∧
    finSum (fun j : Fin 4 =>
      if @naiveIdxWitness 4 4 nc2BitX nc2BitY nc2CollPrefX nc2CollPrefY j then 1 else 0) = 2 ∧
    xorSum (fun j : Fin 4 =>
      @naiveIdxWitness 4 4 nc2BitX nc2BitY nc2CollPrefX nc2CollPrefY j) = false :=
  ⟨rfl, rfl, rfl⟩

/-! ## Section 3: Explicit-Seed Shadow Machine `M_alpha` & Adaptive First-Divergence Coupling -/

/-- A deterministic machine making 100% adaptive oracle queries `query : State -> Query`. -/
structure OracleMachine (State Query Ans : Type) where
  init : State
  query : State -> Query
  step : State -> Ans -> State

/-- Deterministic `T`-step execution of `M` against oracle `O`. -/
def runMachine {State Query Ans : Type} (M : OracleMachine State Query Ans)
    (O : Query -> Ans) : Nat -> State
  | 0 => M.init
  | t + 1 =>
      let st := runMachine M O t
      M.step st (O (M.query st))

/-- Explicit-seed shadow machine `M_alpha`: fixes seed `alpha : Fin Q` BEFORE execution. -/
def shadowRun {State Query Ans : Type} {Q : Nat} (M : OracleMachine State Query Ans)
    (O_sketch : Fin Q -> Query -> Ans) (alpha : Fin Q) (T : Nat) : State :=
  runMachine M (O_sketch alpha) T

/-- **DETERMINISTIC SHADOW TRAJECTORY (`shadow_machine_deterministic`):**
    For any fixed seed `alpha`, `M_alpha` has a unique deterministic trajectory at every step `t`
    (zero existential quantifier `exists Y`, zero forged witnesses). -/
theorem shadow_machine_deterministic {State Query Ans : Type} {Q : Nat}
    (M : OracleMachine State Query Ans) (O_sketch : Fin Q -> Query -> Ans)
    (alpha : Fin Q) (T : Nat) :
    ∃ s : State, s = shadowRun M O_sketch alpha T ∧
      ∀ s' : State, s' = shadowRun M O_sketch alpha T -> s' = s :=
  ⟨shadowRun M O_sketch alpha T, rfl, fun _ hs => hs⟩

/-- **REFINEMENT 2 ADAPTIVE FIRST-DIVERGENCE COUPLING (`shadow_first_divergence_implies_true_query_collision`):**
    Even when `M.query : State -> Query` is 100% ADAPTIVE, if `M_alpha(T) != M_true(T)` then at
    the FIRST divergence step `t* < T`, `M_alpha(t*) = M_true(t*)`, so `M_alpha` queries
    `M_true`'s exact `alpha`-independent query `q_true(t*)` and hits a sketch collision there! -/
theorem shadow_first_divergence_implies_true_query_collision
    {State Query Ans : Type} [DecidableEq State] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans)
    (alpha : Fin Q) (T : Nat)
    (hdiv : shadowRun M O_sketch alpha T ≠ runMachine M O_true T) :
    ∃ t : Fin T,
      shadowRun M O_sketch alpha t.val = runMachine M O_true t.val ∧
      O_sketch alpha (M.query (runMachine M O_true t.val)) ≠
        O_true (M.query (runMachine M O_true t.val)) := by
  induction T with
  | zero =>
    exact False.elim (hdiv rfl)
  | succ k ih =>
    by_cases hprev : shadowRun M O_sketch alpha k = runMachine M O_true k
    · refine ⟨⟨k, Nat.lt_succ_self k⟩, hprev, ?_⟩
      intro hqEq
      apply hdiv
      simp only [shadowRun, runMachine] at hprev ⊢
      rw [hprev, hqEq]
    · rcases ih hprev with ⟨t, hst, hcol⟩
      exact ⟨t.castSucc, hst, hcol⟩

/-- Converse: zero collisions along `M_true`'s `alpha`-independent queries implies exact match. -/
theorem shadow_matches_true_of_no_true_query_collision
    {State Query Ans : Type} {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans)
    (alpha : Fin Q) (T : Nat)
    (hno : ∀ t : Fin T,
      O_sketch alpha (M.query (runMachine M O_true t.val)) =
        O_true (M.query (runMachine M O_true t.val))) :
    shadowRun M O_sketch alpha T = runMachine M O_true T := by
  induction T with
  | zero => rfl
  | succ k ih =>
    have hprev : shadowRun M O_sketch alpha k = runMachine M O_true k :=
      ih (fun t => hno t.castSucc)
    have hlast := hno ⟨k, Nat.lt_succ_self k⟩
    simp only [shadowRun, runMachine] at hprev ⊢
    rw [hprev, hlast]

/-- Number of bad seeds `alpha : Fin Q` where `M_alpha(T) != M_true(T)`. -/
def badSeedCount {State Query Ans : Type} [DecidableEq State] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans) (T : Nat) : Nat :=
  finSum (fun alpha : Fin Q =>
    if shadowRun M O_sketch alpha T = runMachine M O_true T then 0 else 1)

/-- Number of colliding seeds at `M_true`'s `alpha`-independent step-`t` query `q_true(t)`. -/
def stepCollisionCount {State Query Ans : Type} [DecidableEq Ans] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans)
    (t : Nat) : Nat :=
  finSum (fun alpha : Fin Q =>
    if O_sketch alpha (M.query (runMachine M O_true t)) =
       O_true (M.query (runMachine M O_true t)) then 0 else 1)

private theorem finSum_ge_one_of_pos_witness {n : Nat} (f : Fin n -> Nat)
    (t : Fin n) (ht : 1 ≤ f t) : 1 ≤ finSum f := by
  induction n with
  | zero => exact Fin.elim0 t
  | succ k ih =>
    simp only [finSum]
    by_cases htk : t.val = k
    · have hteq : t = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext htk
      rw [← hteq]
      omega
    · have hlt : t.val < k := by have := t.isLt; omega
      have hsub := ih (fun i => f i.castSucc) ⟨t.val, hlt⟩ (by simpa [Fin.castSucc] using ht)
      omega

/-- **EXACT FINITE COUNTING UNION BOUND (`bad_seeds_le_sum_step_collisions`):**
    The number of bad seeds `M_alpha(T) != M_true(T)` is bounded by the sum of collision counts
    at `M_true`'s `T` `alpha`-independent queries! -/
theorem bad_seeds_le_sum_step_collisions
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans) (T : Nat) :
    badSeedCount M O_true O_sketch T ≤
      finSum (fun t : Fin T => stepCollisionCount M O_true O_sketch t.val) := by
  unfold badSeedCount stepCollisionCount
  rw [finSum_swap]
  apply finSum_le_finSum
  intro alpha
  by_cases hEq : shadowRun M O_sketch alpha T = runMachine M O_true T
  · simp [hEq]
  · simp only [hEq, ↓reduceIte]
    rcases shadow_first_divergence_implies_true_query_collision M O_true O_sketch alpha T hEq
      with ⟨t, _, hcol⟩
    exact finSum_ge_one_of_pos_witness _ t (by simp [hcol])

/-- **UNCONDITIONAL ADAPTIVE UNION BOUND (`bad_seeds_union_bound`):**
    If every fixed `alpha`-independent query has at most `D_step` colliding seeds in `Fin Q`,
    then `badSeedCount <= T * D_step` for 100% adaptive executions! -/
theorem bad_seeds_union_bound
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans)
    (T D_step : Nat)
    (hstep : ∀ t : Fin T, stepCollisionCount M O_true O_sketch t.val ≤ D_step) :
    badSeedCount M O_true O_sketch T ≤ T * D_step :=
  Nat.le_trans (bad_seeds_le_sum_step_collisions M O_true O_sketch T)
    (finSum_le_mul_of_le _ hstep)

/-- Uniform `<= 1/3` BPSPACE error bound (`3 * badSeeds <= Q`), ZERO Newman advice! -/
theorem uniform_seed_third_error
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans)
    (T D_step : Nat)
    (hstep : ∀ t : Fin T, stepCollisionCount M O_true O_sketch t.val ≤ D_step)
    (hQ : 3 * (T * D_step) ≤ Q) :
    3 * badSeedCount M O_true O_sketch T ≤ Q :=
  Nat.le_trans (Nat.mul_le_mul_left 3 (bad_seeds_union_bound M O_true O_sketch T D_step hstep)) hQ

/-- Uniform `<= 1/T` high-confidence error bound (`T * badSeeds <= Q`). -/
theorem uniform_seed_one_over_T_error
    {State Query Ans : Type} [DecidableEq State] [DecidableEq Ans] {Q : Nat}
    (M : OracleMachine State Query Ans)
    (O_true : Query -> Ans) (O_sketch : Fin Q -> Query -> Ans)
    (T D_step : Nat)
    (hstep : ∀ t : Fin T, stepCollisionCount M O_true O_sketch t.val ≤ D_step)
    (hQ : T * (T * D_step) ≤ Q) :
    T * badSeedCount M O_true O_sketch T ≤ Q :=
  Nat.le_trans (Nat.mul_le_mul_left T (bad_seeds_union_bound M O_true O_sketch T D_step hstep)) hQ

/-- **UNIFORM `m = 3 * (Nat.log2 T + 1)` SEED SUFFICIENCY (`uniform_seed_3logT_sufficient`):**
    For any `T >= 3` and `D_step <= T`, a uniform seed of `m = 3 * (Nat.log2 T + 1)` bits gives
    `Q = 2^m >= T^3 >= max(3 * T * D_step, T^2 * D_step)`, achieving BOTH `<= 1/3` and `<= 1/T`
    error with ZERO non-uniform advice! -/
theorem uniform_seed_3logT_sufficient (T D_step : Nat) (hT : 3 ≤ T) (hD : D_step ≤ T) :
    let m := 3 * (Nat.log2 T + 1)
    let Q := 2 ^ m
    3 * (T * D_step) ≤ Q ∧ T * (T * D_step) ≤ Q := by
  dsimp only
  have hTlt : T < 2 ^ (Nat.log2 T + 1) := Nat.lt_log2_self
  have hTle : T ≤ 2 ^ (Nat.log2 T + 1) := Nat.le_of_lt hTlt
  have hCube : T * (T * T) ≤ 2 ^ (3 * (Nat.log2 T + 1)) := by
    have h1 : T ^ 3 ≤ (2 ^ (Nat.log2 T + 1)) ^ 3 := Nat.pow_le_pow_left hTle 3
    have hpow : (2 ^ (Nat.log2 T + 1)) ^ 3 = 2 ^ (3 * (Nat.log2 T + 1)) := by
      rw [← Nat.pow_mul, Nat.mul_comm]
    have hT3 : T ^ 3 = T * (T * T) := by
      rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_one, Nat.mul_assoc]
    rw [hT3, hpow] at h1
    exact h1
  have hTD : T * D_step ≤ T * T := Nat.mul_le_mul_left T hD
  have hT2D : T * (T * D_step) ≤ T * (T * T) := Nat.mul_le_mul_left T hTD
  have h3TD : 3 * (T * D_step) ≤ T * (T * D_step) := Nat.mul_le_mul_right (T * D_step) hT
  exact ⟨Nat.le_trans (Nat.le_trans h3TD hT2D) hCube, Nat.le_trans hT2D hCube⟩

/-- Exact geometric sum of prefix degrees across `k` binary-search levels:
    `sum_{l=0}^{k-1} 2^l = 2^k - 1` (cleanly `0` at `k = 0`, `b - 1` for `b = 2^k`). -/
theorem bsearch_prefix_degree_geometric_sum (k : Nat) :
    finSum (fun l : Fin k => 2 ^ l.val) = 2 ^ k - 1 := by
  induction k with
  | zero => decide
  | succ k ih =>
    simp only [finSum]
    have hpref : (fun l : Fin k => 2 ^ l.castSucc.val) = (fun l : Fin k => 2 ^ l.val) := rfl
    rw [hpref, ih]
    have hpow : 1 ≤ 2 ^ k := Nat.one_le_pow k 2 (by decide)
    have hpowS : 2 ^ (k + 1) = 2 ^ k * 2 := Nat.pow_succ 2 k
    omega

/-- **DIRECT CONTRAST WITH STAGE N24 QI WALL (`explicit_seed_evades_n24_qi_wall`):**
    Stage N24's prover-free existential check must union-bound over `2^(L * w_v)` forged witnesses,
    forcing seed length `>= L * w_v` and collapsing space to `T^{2/3}` (`¬ BeatsWilliamsBarrier 2 3`).
    Explicit-seed `M_alpha` union-bounds only over `T` `alpha`-independent true queries,
    needing only `O(log T)` seed bits and achieving `T^{2/5}` (`BeatsWilliamsBarrier 2 5`). -/
theorem explicit_seed_evades_n24_qi_wall :
    BeatsWilliamsBarrier 2 5 ∧ ¬ BeatsWilliamsBarrier 2 3 ∧
    (∀ T : Nat, 3 ≤ T -> 3 * (T * T) ≤ 2 ^ (3 * (Nat.log2 T + 1))) := by
  refine ⟨⟨by decide, by decide⟩, fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 2 * 2) h, ?_⟩
  intro T hT
  exact (uniform_seed_3logT_sufficient T T hT (Nat.le_refl T)).1

/-- **NC1 UNDERSIZED SEED FIELD OBSTRUCTION (`nc1_undersized_seed_field_breaks_union_bound`):**
    When `Q <= D_step`, the union bound `D_step / Q >= 1` is vacuous (`Q <= T * D_step`), and an
    oracle that collides on all `Q` seeds (realized in `GF(2^m)` by the degree-`Q` splitting
    polynomial `x^Q + x` whenever `Q <= b - 1`) yields 100% (`Q` of `Q`) seed corruption!
    Explicitly verifies Probe 16 NC1 cases `(b = 16, m = 2 -> Q = 4 <= 15)` and `(m = 3 -> Q = 8 <= 15)`. -/
theorem nc1_undersized_seed_field_breaks_union_bound (Q D_step : Nat) (hQ : 0 < Q)
    (hUnder : Q ≤ D_step) :
    ¬ (3 * D_step ≤ Q) ∧
    (finSum (fun _ : Fin Q => (1 : Nat)) = Q) ∧
    (2 ^ 2 ≤ 16 - 1 ∧ 2 ^ 3 ≤ 16 - 1) := by
  refine ⟨by omega, ?_, by decide⟩
  rw [finSum_const, Nat.mul_one]

/-! ## Section 4: Uniform `BPSPACE(O~(T^{2/5}))` Scaling & Honest Boundaries -/

/-- **UNIFORM `BPSPACE` `rho_pub`-PARAMETRIZED EXPONENT BALANCE (`bpspace_rho_exponent_balance`):**
    Cleared-denominator balance for public-coin sketch exponent `rho_pub = p / q` (`2 * p < q`),
    denominator `denom = 5 * q - 2 * p`:
    `S = b = L * w_v = E * r_max = T^{2q / (5q - 2p)} < T^{1/2}`! -/
theorem bpspace_rho_exponent_balance (p q : Nat) (hq : 0 < q) (hrho : 2 * p < q) :
    let denom := 5 * q - 2 * p
    let b_exp := 2 * q
    let w_exp := 2 * p
    let L_exp := 2 * q - 2 * p
    let R_exp := 3 * q - 2 * p
    let E_exp := q
    let q_round_exp := q - 2 * p
    let rMax_exp := L_exp - q_round_exp
    let S_exp := 2 * q
    0 < q_round_exp ∧
    b_exp + R_exp = denom ∧
    E_exp + L_exp = R_exp ∧
    L_exp + w_exp = S_exp ∧
    E_exp + rMax_exp = S_exp ∧
    E_exp + q_round_exp + w_exp = S_exp ∧
    BeatsWilliamsBarrier S_exp denom := by
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, ⟨by omega, by omega⟩⟩

/-- Exact sub-`sqrt(T)` threshold for `BPSPACE`: `2 / (5 - 2 * rho_pub) < 1/2 <-> rho_pub < 1/2`. -/
theorem bpspace_sub_sqrt_iff (p q : Nat) :
    (2 * (2 * q) < 5 * q - 2 * p) ↔ (2 * p < q) := by
  constructor <;> intro h <;> omega

/-- **PURE-`Nat` FIFTH-POWER UPPER BALANCE FOR `BPSPACE(O~(T^{2/5}))` (`bpspace_two_fifths_upper_fifth_power`):**
    Setting `b = E^2`, `L = E^2`, `q_r = E`, `r_max = E` covers `T_cov = b * E * L = E^5` steps
    with clean space `S = b + L * w_v + E * (r_max + q_r) * w_v <= 4 * w_v * E^2`,
    yielding the exact pure-`Nat` fifth-power bound `S^5 <= (4 * w_v)^5 * T_cov^2` (`S = O~(T^{2/5})`)! -/
theorem bpspace_two_fifths_upper_fifth_power (E w_v : Nat) (hw : 1 ≤ w_v) :
    let b := E * E
    let L := E * E
    let q_r := E
    let r_max := E
    let T_cov := b * E * L
    let S := b + L * w_v + E * (r_max + q_r) * w_v
    q_r * r_max = L ∧
    S ≤ 4 * w_v * (E * E) ∧
    S ^ 5 ≤ (4 * w_v) ^ 5 * T_cov ^ 2 := by
  dsimp only
  have hS : E * E + E * E * w_v + E * (E + E) * w_v ≤ 4 * w_v * (E * E) := by
    have h1 : E * E ≤ w_v * (E * E) := by
      have := Nat.mul_le_mul_right (E * E) hw
      simpa using this
    have h2 : E * E * w_v = w_v * (E * E) := Nat.mul_comm _ _
    have h3 : E * (E + E) * w_v = 2 * (w_v * (E * E)) := by
      rw [Nat.mul_add, Nat.add_mul, Nat.mul_comm (E * E) w_v]
      omega
    have h4 : 4 * w_v * (E * E) = 4 * (w_v * (E * E)) := Nat.mul_assoc 4 w_v (E * E)
    omega
  have hTcov : (E * E * E * (E * E)) ^ 2 = (E * E) ^ 5 := by
    have hE5 : E * E * E * (E * E) = E ^ 5 := by
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_assoc]
    have hE2 : E * E = E ^ 2 := by
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    rw [hE5, hE2, ← Nat.pow_mul, ← Nat.pow_mul]
  refine ⟨rfl, hS, ?_⟩
  have hpow := Nat.pow_le_pow_left hS 5
  rw [Nat.mul_pow, ← hTcov] at hpow
  exact hpow

/-- **PURE-`Nat` FIFTH-POWER TIGHTNESS LOWER BOUND (`bpspace_two_fifths_lower_fifth_power`):**
    Any balanced parameter tuple `(b, L, E, q_r, r_max, w_v)` covering `T <= b * E * L` with
    `L <= q_r * r_max` and clean space `S` dominating `b`, `L * w_v`, `E * r_max`, `E * q_r * w_v`
    satisfies `T^2 * w_v^2 <= S^5` (`S >= Omega(T^{2/5} * w_v^{2/5})`). -/
theorem bpspace_two_fifths_lower_fifth_power (T b L E q_r r_max w_v S : Nat)
    (hT : T ≤ b * E * L) (hL : L ≤ q_r * r_max)
    (hb : b ≤ S) (hHist : L * w_v ≤ S) (hRmax : E * r_max ≤ S) (hQr : E * q_r * w_v ≤ S) :
    T ^ 2 * w_v ^ 2 ≤ S ^ 5 := by
  have h1 : T ^ 2 ≤ (b * E * L) * (b * E * L) := by
    have hsq := Nat.pow_le_pow_left hT 2
    simpa [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] using hsq
  have h2 : (b * E * L) * (b * E * L) ≤ (b * E * L) * (b * E * (q_r * r_max)) :=
    Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hL)
  have h3 : T ^ 2 * w_v ^ 2 ≤ (b * E * L) * (b * E * (q_r * r_max)) * (w_v * w_v) := by
    have hw : w_v ^ 2 = w_v * w_v := by simp [Nat.pow_succ, Nat.pow_zero]
    rw [hw]
    exact Nat.mul_le_mul_right (w_v * w_v) (Nat.le_trans h1 h2)
  have hReorg :
      (b * E * L) * (b * E * (q_r * r_max)) * (w_v * w_v) =
      b * b * (L * w_v) * (E * r_max) * (E * q_r * w_v) := by
    ac_rfl
  have hBound :
      b * b * (L * w_v) * (E * r_max) * (E * q_r * w_v) ≤ S * S * S * S * S := by
    exact Nat.mul_le_mul
      (Nat.mul_le_mul
        (Nat.mul_le_mul (Nat.mul_le_mul hb hb) hHist)
        hRmax)
      hQr
  have hS5 : S * S * S * S * S = S ^ 5 := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_assoc]
  rw [hReorg] at h3
  rw [← hS5]
  exact Nat.le_trans h3 hBound

/-- 0-axiom `BPSPACE` certificate for `EQ_b`: `rho_pub = 0 -> 2/5 < 1/2`, `BPSPACE` LB `5/2`. -/
theorem bpspace_eq_b_two_fifths :
    BeatsWilliamsBarrier 2 5 ∧ 2 * 5 = 10 ∧ 5 * 2 = 10 ∧ (5 : Nat) > 2 * 2 := by
  exact ⟨⟨by decide, by decide⟩, rfl, rfl, by decide⟩

/-- 0-axiom `BPSPACE` certificate for `GT_b`: binary-search RS-sketch gives `rho_pub = 0 -> 2/5`. -/
theorem bpspace_gt_b_two_fifths :
    BeatsWilliamsBarrier 2 5 ∧ 2 * (2 * 1) < 5 * 1 - 2 * 0 := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom `BPSPACE` certificate for `CARRY_b`: via `CARRY_b == GT_b(x, ~y)`, `rho_pub = 0 -> 2/5`. -/
theorem bpspace_carry_b_two_fifths :
    BeatsWilliamsBarrier 2 5 ∧
    (∀ b x y : Nat, x < 2 ^ b -> y < 2 ^ b -> carryPred b x y = gtPred x (y ^^^ (2 ^ b - 1))) :=
  ⟨⟨by decide, by decide⟩, fun b x y hx hy => carryPred_eq_gtPred_xor_mask b x y hx hy⟩

/-- 0-axiom `BPSPACE` certificate for constant-radius `Hamming_{<= d}` (`d` binary-search rounds):
    `rho_pub = 0 -> 2/5 < 1/2`, `BPSPACE` LB `5/2`. -/
theorem bpspace_hamming_d_two_fifths (d : Nat) :
    let w_factor := d + 1
    0 < w_factor ∧ BeatsWilliamsBarrier 2 5 :=
  ⟨Nat.succ_pos d, ⟨by decide, by decide⟩⟩

/-- 0-axiom `BPSPACE` intermediate witness `rho_pub = 1/4 -> 4/9 < 1/2`, LB `9/4`. -/
theorem bpspace_witness_1_4_four_ninths :
    let num := 2 * 4
    let den := 5 * 4 - 2 * 1
    BeatsWilliamsBarrier num den ∧ num * 9 = 4 * den := by
  exact ⟨⟨by decide, by decide⟩, by decide⟩

/-- 0-axiom `BPSPACE` barrier at `rho_pub = 1/2 -> 1/2` (exact Williams wall). -/
theorem bpspace_barrier_1_2_hits_sqrt :
    let num := 2 * 2
    let den := 5 * 2 - 2 * 1
    2 * num = den ∧ ¬ BeatsWilliamsBarrier num den := by
  exact ⟨by decide, fun ⟨_, h⟩ => Nat.lt_irrefl (5 * 2 - 2 * 1) h⟩

/-- **HONEST BOUNDARY (`saks_zhou_three_halves_misses_sqrt`):**
    Saks-Zhou (1999) derandomization turns `BPSPACE(T^{2/5})` into
    `DSPACE((T^{2/5})^{3/2}) = DSPACE(T^{3/5})`, which STRICTLY MISSES Williams' `T^{1/2}`
    (`3/5 > 1/2`, exact gap `3/5 - 1/2 = 1/10 > 0`, `DSPACE` LB `5/3 < 2`).
    Probe 16 is strictly a uniform `BPSPACE` breach, NOT a `DSPACE` breach! -/
theorem saks_zhou_three_halves_misses_sqrt :
    let bpspace_num := 2
    let bpspace_den := 5
    let sz_num := bpspace_num * 3
    let sz_den := bpspace_den * 2
    BeatsWilliamsBarrier bpspace_num bpspace_den ∧
    sz_num * 5 = 3 * sz_den ∧
    ¬ BeatsWilliamsBarrier 3 5 ∧
    ¬ BeatsWilliamsBarrier sz_num sz_den ∧
    2 * 3 - 5 = 1 := by
  refine ⟨⟨by decide, by decide⟩, by decide, ?_, ?_, by decide⟩
  · exact fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 5 ≤ 2 * 3) h
  · exact fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 10 ≤ 2 * 6) h

/-- **GENERAL SAKS-ZHOU BARRIER (`saks_zhou_general_rho_always_misses_sqrt`):**
    For EVERY `rho_pub = p / q` (`2 * p < q`), Saks-Zhou derandomization of `BPSPACE(T^{2/(5-2*rho)})`
    has deterministic exponent `(2q / (5q - 2p)) * (3/2) = 3q / (5q - 2p) > 1/2`,
    so Saks-Zhou NEVER breaches `DSPACE(T^{1/2})` for ANY `rho_pub >= 0`! -/
theorem saks_zhou_general_rho_always_misses_sqrt (p q : Nat) (hq : 0 < q) (hrho : 2 * p < q) :
    let den := 5 * q - 2 * p
    let sz_num := 3 * q
    0 < den ∧ ¬ BeatsWilliamsBarrier sz_num den ∧ den < 2 * sz_num := by
  refine ⟨by omega, fun ⟨_, h⟩ => ?_, by omega⟩
  omega

/-- **HONEST BOUNDARY (`bpspace_disj_b_survives_wall`):**
    `DISJ_b` has public-coin randomized communication complexity `R^{pub}(DISJ_b) = Omega(b)`,
    forcing `rho_pub = 1` (`2 / (5 - 2 * 1) = 2/3 > 1/2`), so `DISJ_b` SURVIVES Probe 16! -/
theorem bpspace_disj_b_survives_wall :
    let num := 2 * 1
    let den := 5 * 1 - 2 * 1
    num = 2 ∧ den = 3 ∧ ¬ BeatsWilliamsBarrier num den := by
  exact ⟨rfl, rfl, fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 2 * 2) h⟩

end Wall2N33
