/-!
  Wall2Part2/Part1CollapseAndA5Sponge.lean

  Zero-Mathlib Lean 4.35.0 formalization for Stage N16 (Wall 2 Part 2):
  1. Part 1 M_adv TC^0 Associative Prefix-Sum Collapse (arbitrary W, S_0, Xs).
  2. Part 2 M_adv^{*(c)} A_5 2-Pass Butterfly Sponge:
     - Perm5, generators g_0 = (0 1 2 3 4) (order 5) and g_1 = (0 1 2) (order 3),
     - Kernel-certified generation of all 60 elements of A_5 (zero native_decide),
     - Strict 30/30 balance of pi(p) = decide (p 2 > p 4) via fixed-point-free
       involution p -> p * (2 4)(0 1) inside A_5,
     - Arbitrary-W bijectivity of Pass 1, Pass 2, Phi_{S_5}, rotl, and coupled (S, X) step.
  3. Exact 3-Way Cube-Balance Theorem (Line 139 Audit + uniqueness & sharpness).
-/

namespace Wall2Part2

/-! ==========================================================================
    SECTION 1: PART 1 M_adv TC^0 ASSOCIATIVE PREFIX-SUM COLLAPSE
    ========================================================================== -/

/-- Sum of a list of natural numbers. -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- Part 1 M_adv Pass-1 sequential sponge recurrence:
    `S_{t+1} = (S_t + X_t) mod 2^W`, returning final state `S_M`. -/
def pass1Seq (W S0 : Nat) : List Nat → Nat
  | [] => S0 % (2 ^ W)
  | x :: xs => pass1Seq W ((S0 + x) % (2 ^ W)) xs

/-- Full trace of sequential Pass-1 states `[S_1, S_2, ..., S_M]`. -/
def pass1SeqTrace (W S0 : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs =>
    let s1 := (S0 + x) % (2 ^ W)
    s1 :: pass1SeqTrace W s1 xs

/-- Unreduced running prefix sums `[acc + X_0, acc + X_0 + X_1, ...]`. -/
def prefixSumsAux (acc : Nat) : List Nat → List Nat
  | [] => []
  | x :: xs => (acc + x) :: prefixSumsAux (acc + x) xs

/-- O(1)-depth TC^0 parallel-prefix evaluation of Pass-1 states:
    each position `t` is computed directly as `(S_0 + sum_{j <= t} X_j) mod 2^W`. -/
def pass1ParallelTrace (W S0 : Nat) (xs : List Nat) : List Nat :=
  (prefixSumsAux S0 xs).map (fun s => s % (2 ^ W))

/-- Final-state Pass-1 TC^0 associative collapse for all `W, S0` and block lists `xs`. -/
theorem pass1Seq_eq_mod_sum (W : Nat) :
    ∀ (S0 : Nat) (xs : List Nat),
      pass1Seq W S0 xs = (S0 + listSum xs) % (2 ^ W)
  | S0, [] => by simp [pass1Seq, listSum]
  | S0, x :: xs => by
    simp only [pass1Seq, listSum]
    rw [pass1Seq_eq_mod_sum W ((S0 + x) % (2 ^ W)) xs]
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]

private theorem pass1SeqTrace_mod_equiv (W : Nat) :
    ∀ (acc : Nat) (xs : List Nat),
      pass1SeqTrace W (acc % (2 ^ W)) xs = (prefixSumsAux acc xs).map (fun s => s % (2 ^ W))
  | _, [] => rfl
  | acc, x :: xs => by
    simp only [pass1SeqTrace, prefixSumsAux, List.map]
    have h_step : (acc % (2 ^ W) + x) % (2 ^ W) = (acc + x) % (2 ^ W) := by
      rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    rw [h_step]
    exact congrArg (List.cons ((acc + x) % (2 ^ W))) (pass1SeqTrace_mod_equiv W (acc + x) xs)

/-- Full-trace Pass-1 TC^0 parallel-prefix equivalence for all `W, S0, xs`. -/
theorem pass1SeqTrace_eq_parallel (W S0 : Nat) :
    ∀ (xs : List Nat), pass1SeqTrace W S0 xs = pass1ParallelTrace W S0 xs
  | [] => rfl
  | x :: xs => by
    simp only [pass1SeqTrace, pass1ParallelTrace, prefixSumsAux, List.map]
    exact congrArg (List.cons ((S0 + x) % (2 ^ W))) (pass1SeqTrace_mod_equiv W (S0 + x) xs)

theorem prefixSumsAux_length (acc : Nat) :
    ∀ (xs : List Nat), (prefixSumsAux acc xs).length = xs.length
  | [] => rfl
  | _ :: xs => by
    simp only [prefixSumsAux, List.length]
    rw [prefixSumsAux_length _ xs]

theorem pass1SeqTrace_length (W S0 : Nat) (xs : List Nat) :
    (pass1SeqTrace W S0 xs).length = xs.length := by
  rw [pass1SeqTrace_eq_parallel, pass1ParallelTrace, List.length_map, prefixSumsAux_length]

private theorem prefixSumsAux_getElem :
    ∀ (acc : Nat) (xs : List Nat) (t : Nat) (ht : t < xs.length),
      (prefixSumsAux acc xs)[t]'(by rw [prefixSumsAux_length]; exact ht) =
        acc + listSum (xs.take (t + 1))
  | _, [], t, ht => by simp at ht
  | acc, x :: _, 0, _ => by
    simp [prefixSumsAux, listSum]
  | acc, x :: xs, t + 1, ht => by
    have ht' : t < xs.length := by simp at ht; omega
    simp only [prefixSumsAux, List.getElem_cons_succ, List.take_succ_cons, listSum]
    rw [prefixSumsAux_getElem (acc + x) xs t ht', Nat.add_assoc]

/-- Pointwise Pass-1 recurrence theorem: for every step `t < xs.length`,
    `S_{t+1} = (S_0 + sum_{j <= t} X_j) mod 2^W`. -/
theorem pass1SeqTrace_getElem_eq (W S0 : Nat) (xs : List Nat) (t : Nat) (ht : t < xs.length) :
    (pass1SeqTrace W S0 xs)[t]'(by rw [pass1SeqTrace_length]; exact ht) =
      (S0 + listSum (xs.take (t + 1))) % (2 ^ W) := by
  have h1 : (pass1SeqTrace W S0 xs)[t]'(by rw [pass1SeqTrace_length]; exact ht) =
      (pass1ParallelTrace W S0 xs)[t]'(by
        rw [pass1ParallelTrace, List.length_map, prefixSumsAux_length]; exact ht) := by
    simp [pass1SeqTrace_eq_parallel]
  rw [h1]
  simp only [pass1ParallelTrace, List.getElem_map]
  rw [prefixSumsAux_getElem S0 xs t ht]


/-! ==========================================================================
    SECTION 2: PART 2 M_adv^{*(c)} A_5 2-PASS BUTTERFLY SPONGE
    ========================================================================== -/

/-- Explicit representation of endomorphisms of `Fin 5` (used for permutations in `S_5`/`A_5`). -/
structure Perm5 where
  p0 : Fin 5
  p1 : Fin 5
  p2 : Fin 5
  p3 : Fin 5
  p4 : Fin 5
  deriving DecidableEq, Repr

/-- Function application `p(i)` for `i : Fin 5`. -/
def Perm5.apply (p : Perm5) : Fin 5 → Fin 5
  | ⟨0, _⟩ => p.p0
  | ⟨1, _⟩ => p.p1
  | ⟨2, _⟩ => p.p2
  | ⟨3, _⟩ => p.p3
  | ⟨4, _⟩ => p.p4

/-- Identity permutation on `Fin 5`. -/
def Perm5.id : Perm5 :=
  ⟨⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩⟩

/-- Composition `(p * q)(i) = p(q(i))`. -/
def Perm5.mul (p q : Perm5) : Perm5 :=
  ⟨p.apply q.p0, p.apply q.p1, p.apply q.p2, p.apply q.p3, p.apply q.p4⟩

theorem Perm5.mul_apply (p q : Perm5) (i : Fin 5) :
    (Perm5.mul p q).apply i = p.apply (q.apply i) := by
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl
  | ⟨3, _⟩ => rfl
  | ⟨4, _⟩ => rfl

theorem Perm5.mul_assoc (p q r : Perm5) :
    Perm5.mul (Perm5.mul p q) r = Perm5.mul p (Perm5.mul q r) := by
  change Perm5.mk
      ((Perm5.mul p q).apply r.p0) ((Perm5.mul p q).apply r.p1)
      ((Perm5.mul p q).apply r.p2) ((Perm5.mul p q).apply r.p3)
      ((Perm5.mul p q).apply r.p4) = _
  rw [Perm5.mul_apply, Perm5.mul_apply, Perm5.mul_apply, Perm5.mul_apply, Perm5.mul_apply]
  rfl

/-- Iterated power `p^k`. -/
def Perm5.pow (p : Perm5) : Nat → Perm5
  | 0 => Perm5.id
  | k + 1 => Perm5.mul (Perm5.pow p k) p

/-- Decidable bijection check: all 5 images are pairwise distinct. -/
def isBijection (p : Perm5) : Bool :=
  (p.p0 != p.p1) && (p.p0 != p.p2) && (p.p0 != p.p3) && (p.p0 != p.p4) &&
  (p.p1 != p.p2) && (p.p1 != p.p3) && (p.p1 != p.p4) &&
  (p.p2 != p.p3) && (p.p2 != p.p4) &&
  (p.p3 != p.p4)

/-- Inversion count of `p` across all 10 index pairs `0 <= i < j < 5`. -/
def invCount (p : Perm5) : Nat :=
  (if p.p0.val > p.p1.val then 1 else 0) +
  (if p.p0.val > p.p2.val then 1 else 0) +
  (if p.p0.val > p.p3.val then 1 else 0) +
  (if p.p0.val > p.p4.val then 1 else 0) +
  (if p.p1.val > p.p2.val then 1 else 0) +
  (if p.p1.val > p.p3.val then 1 else 0) +
  (if p.p1.val > p.p4.val then 1 else 0) +
  (if p.p2.val > p.p3.val then 1 else 0) +
  (if p.p2.val > p.p4.val then 1 else 0) +
  (if p.p3.val > p.p4.val then 1 else 0)

/-- Even-parity predicate on `Perm5`. -/
def isEven (p : Perm5) : Bool :=
  invCount p % 2 == 0

/-- Membership predicate for the alternating group `A_5`. -/
def isA5 (p : Perm5) : Bool :=
  isBijection p && isEven p

/-- Generator `g_0 = (0 1 2 3 4)` (5-cycle). -/
def g0 : Perm5 :=
  ⟨⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩, ⟨0, by decide⟩⟩

/-- Generator `g_1 = (0 1 2)` (3-cycle). -/
def g1 : Perm5 :=
  ⟨⟨1, by decide⟩, ⟨2, by decide⟩, ⟨0, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩⟩

/-- Even involution `tau = (2 4)(0 1)` inside `A_5`. -/
def tauA5 : Perm5 :=
  ⟨⟨1, by decide⟩, ⟨0, by decide⟩, ⟨4, by decide⟩, ⟨3, by decide⟩, ⟨2, by decide⟩⟩

theorem g0_isA5_and_order_5 :
    isA5 g0 = true ∧
    Perm5.pow g0 5 = Perm5.id ∧
    Perm5.pow g0 1 ≠ Perm5.id ∧
    Perm5.pow g0 2 ≠ Perm5.id ∧
    Perm5.pow g0 3 ≠ Perm5.id ∧
    Perm5.pow g0 4 ≠ Perm5.id := by
  decide

theorem g1_isA5_and_order_3 :
    isA5 g1 = true ∧
    Perm5.pow g1 3 = Perm5.id ∧
    Perm5.pow g1 1 ≠ Perm5.id ∧
    Perm5.pow g1 2 ≠ Perm5.id := by
  decide

theorem tauA5_isA5_and_order_2 :
    isA5 tauA5 = true ∧ Perm5.mul tauA5 tauA5 = Perm5.id ∧ tauA5 ≠ Perm5.id := by
  decide

/-- Select generator `g_0` (`false`) or `g_1` (`true`). -/
def stepGen (b : Bool) : Perm5 :=
  if b then g1 else g0

/-- Evaluate a word over `{g_0, g_1}` as a product in `A_5`. -/
def genWord (w : List Bool) : Perm5 :=
  w.foldl (fun acc b => Perm5.mul acc (stepGen b)) Perm5.id

/-- Explicit BFS certificate of 60 short words (max length 8) over `{g_0, g_1}`. -/
def a5Words : List (List Bool) := [
  [],
  [false],
  [true],
  [false, false],
  [false, true],
  [true, false],
  [true, true],
  [false, false, false],
  [false, false, true],
  [false, true, false],
  [false, true, true],
  [true, false, false],
  [true, false, true],
  [true, true, false],
  [false, false, false, false],
  [false, false, false, true],
  [false, false, true, false],
  [false, false, true, true],
  [false, true, false, false],
  [false, true, false, true],
  [false, true, true, false],
  [true, false, false, false],
  [true, false, true, false],
  [true, false, true, true],
  [true, true, false, false],
  [true, true, false, true],
  [false, false, false, false, true],
  [false, false, false, true, false],
  [false, false, true, false, true],
  [false, false, true, true, false],
  [false, true, false, false, false],
  [false, true, false, true, false],
  [false, true, false, true, true],
  [false, true, true, false, false],
  [false, true, true, false, true],
  [true, false, false, false, false],
  [true, false, false, false, true],
  [true, false, true, false, true],
  [true, true, false, true, false],
  [true, true, false, true, true],
  [false, false, false, false, true, false],
  [false, false, false, true, false, true],
  [false, false, true, false, true, false],
  [false, false, true, false, true, true],
  [false, false, true, true, false, true],
  [false, true, false, false, false, false],
  [false, true, false, false, false, true],
  [false, true, true, false, true, false],
  [true, false, false, false, true, false],
  [true, false, true, false, true, true],
  [true, true, false, true, false, true],
  [false, false, false, false, true, false, true],
  [false, false, false, true, false, true, false],
  [false, false, false, true, false, true, true],
  [false, false, true, true, false, true, false],
  [false, true, true, false, true, false, true],
  [true, false, false, false, true, false, true],
  [false, false, false, false, true, false, true, false],
  [false, false, false, false, true, false, true, true],
  [false, false, true, true, false, true, false, true]
]

/-- The 60 elements of `A_5` generated by `a5Words`. -/
def a5List : List Perm5 := a5Words.map genWord

/-- Pure core-Lean bijectivity predicate (zero Mathlib). -/
def IsBijective {α β : Type} (f : α → β) : Prop :=
  (∀ a b, f a = f b → a = b) ∧ (∀ y, ∃ x, f x = y)

/-- Boolean membership checker with zero stdlib-version dependence. -/
def listMemBool {α : Type} [DecidableEq α] (x : α) : List α → Bool
  | [] => false
  | y :: ys => decide (x = y) || listMemBool x ys

theorem listMemBool_iff_mem {α : Type} [DecidableEq α] (x : α) :
    ∀ (xs : List α), listMemBool x xs = true ↔ x ∈ xs
  | [] => by simp [listMemBool]
  | y :: ys => by
    simp only [listMemBool, Bool.or_eq_true, decide_eq_true_eq, List.mem_cons]
    rw [listMemBool_iff_mem x ys]

/-- Boolean `Nodup` checker for fast kernel reduction. -/
def listNodupBool {α : Type} [DecidableEq α] : List α → Bool
  | [] => true
  | x :: xs => !(listMemBool x xs) && listNodupBool xs

theorem listNodupBool_implies_nodup {α : Type} [DecidableEq α] :
    ∀ (xs : List α), listNodupBool xs = true → xs.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
    simp only [listNodupBool, Bool.and_eq_true, Bool.not_eq_true'] at h
    rcases h with ⟨hnot, hrest⟩
    refine List.nodup_cons.mpr ⟨?_, listNodupBool_implies_nodup xs hrest⟩
    intro hmem
    have hcont : listMemBool x xs = true := (listMemBool_iff_mem x xs).mpr hmem
    rw [hcont] at hnot
    exact Bool.false_ne_true hnot.symm

theorem a5List_length : a5List.length = 60 := by decide

theorem a5List_nodup : a5List.Nodup :=
  listNodupBool_implies_nodup a5List (by decide)

theorem a5List_all_isA5 : ∀ p ∈ a5List, isA5 p = true := by
  have h : a5List.all isA5 = true := by decide
  intro p hp
  exact List.all_eq_true.mp h p hp

/-- Exhaustive enumeration of `Fin 5`. -/
def allFin5 : List (Fin 5) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩]

theorem mem_allFin5 (x : Fin 5) : x ∈ allFin5 := by
  match x with
  | ⟨0, _⟩ => simp [allFin5]
  | ⟨1, _⟩ => simp [allFin5]
  | ⟨2, _⟩ => simp [allFin5]
  | ⟨3, _⟩ => simp [allFin5]
  | ⟨4, _⟩ => simp [allFin5]

/-- Exhaustive enumeration of all `5! = 120` bijections in `S_5`. -/
def allS5 : List Perm5 :=
  allFin5.flatMap fun a =>
    (allFin5.filter (fun x => x != a)).flatMap fun b =>
      (allFin5.filter (fun x => x != a && x != b)).flatMap fun c =>
        (allFin5.filter (fun x => x != a && x != b && x != c)).flatMap fun d =>
          (allFin5.filter (fun x => x != a && x != b && x != c && x != d)).map fun e =>
            ⟨a, b, c, d, e⟩

private theorem bne_symm_fin5 {x y : Fin 5} (h : (x != y) = true) : (y != x) = true := by
  simp only [bne_iff_ne] at h ⊢
  exact h.symm

theorem isBijection_mem_allS5 (p : Perm5) (h : isBijection p = true) : p ∈ allS5 := by
  rcases p with ⟨a, b, c, d, e⟩
  simp only [isBijection, Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hab, hac⟩, had⟩, hae⟩, hbc⟩, hbd⟩, hbe⟩, hcd⟩, hce⟩, hde⟩
  unfold allS5
  refine List.mem_flatMap.mpr ⟨a, mem_allFin5 a, ?_⟩
  refine List.mem_flatMap.mpr ⟨b, List.mem_filter.mpr ⟨mem_allFin5 b, bne_symm_fin5 hab⟩, ?_⟩
  refine List.mem_flatMap.mpr ⟨c, List.mem_filter.mpr ⟨mem_allFin5 c, ?_⟩, ?_⟩
  · simp [bne_symm_fin5 hac, bne_symm_fin5 hbc]
  refine List.mem_flatMap.mpr ⟨d, List.mem_filter.mpr ⟨mem_allFin5 d, ?_⟩, ?_⟩
  · simp [bne_symm_fin5 had, bne_symm_fin5 hbd, bne_symm_fin5 hcd]
  refine List.mem_map.mpr ⟨e, List.mem_filter.mpr ⟨mem_allFin5 e, ?_⟩, rfl⟩
  simp [bne_symm_fin5 hae, bne_symm_fin5 hbe, bne_symm_fin5 hce, bne_symm_fin5 hde]

/-- Completeness of `<g_0, g_1>`: EVERY even permutation in `A_5` lies in `a5List`
    and is therefore generated as a word in `{g_0, g_1}` (exact order 60). -/
theorem every_A5_in_a5List (p : Perm5) (h : isA5 p = true) : p ∈ a5List := by
  have hcheck : (allS5.filter isEven).all (fun q => listMemBool q a5List) = true := by decide
  simp only [isA5, Bool.and_eq_true] at h
  have hmemS5 : p ∈ allS5 := isBijection_mem_allS5 p h.1
  have hmemEv : p ∈ allS5.filter isEven := List.mem_filter.mpr ⟨hmemS5, h.2⟩
  have hcont : listMemBool p a5List = true := List.all_eq_true.mp hcheck p hmemEv
  exact (listMemBool_iff_mem p a5List).mp hcont

/-- Exact `<g_0, g_1> = A_5` generation theorem (all 60 elements, zero `native_decide`). -/
theorem a5_generated_by_g0_g1 :
    a5List.length = 60 ∧ a5List.Nodup ∧
    (∀ p : Perm5, isA5 p = true ↔ ∃ w ∈ a5Words, genWord w = p) := by
  refine ⟨a5List_length, a5List_nodup, fun p => ?_⟩
  constructor
  · intro hp
    have hmem : p ∈ a5List := every_A5_in_a5List p hp
    exact List.mem_map.mp hmem
  · rintro ⟨w, hw, rfl⟩
    exact a5List_all_isA5 (genWord w) (List.mem_map.mpr ⟨w, hw, rfl⟩)

/-- Balanced output predicate `pi(p) := decide (p(2) > p(4))`. -/
def pi (p : Perm5) : Bool :=
  decide (p.p2.val > p.p4.val)

/-- Right-multiplication involution `p ↦ p * (2 4)(0 1)` inside `A_5`. -/
def invTau (p : Perm5) : Perm5 :=
  Perm5.mul p tauA5

theorem invTau_involutive (p : Perm5) : invTau (invTau p) = p := by
  rcases p with ⟨a, b, c, d, e⟩
  rfl

theorem invTau_fixed_point_free (p : Perm5) (hbij : isBijection p = true) : invTau p ≠ p := by
  rcases p with ⟨a, b, c, d, e⟩
  simp only [isBijection, Bool.and_eq_true, bne_iff_ne] at hbij
  have hce : c ≠ e := hbij.1.2
  intro heq
  have h2 : e = c := congrArg Perm5.p2 heq
  exact hce h2.symm

theorem pi_invTau (p : Perm5) (hbij : isBijection p = true) : pi (invTau p) = !(pi p) := by
  rcases p with ⟨a, b, c, d, e⟩
  simp only [isBijection, Bool.and_eq_true, bne_iff_ne] at hbij
  have hce : c ≠ e := hbij.1.2
  have hne : c.val ≠ e.val := fun hv => hce (Fin.ext hv)
  simp only [pi, invTau, Perm5.mul, tauA5, Perm5.apply]
  by_cases hgt : c.val > e.val
  · have hng : ¬ (e.val > c.val) := by omega
    simp [hgt, hng]
  · have hgt' : e.val > c.val := by omega
    simp [hgt, hgt']

theorem invTau_mem_a5List (p : Perm5) (hp : p ∈ a5List) : invTau p ∈ a5List := by
  have hcheck : a5List.all (fun q => listMemBool (invTau q) a5List) = true := by decide
  exact (listMemBool_iff_mem (invTau p) a5List).mp (List.all_eq_true.mp hcheck p hp)

/-! General Involution-Balance Lemma on Nodup Lists -/

private theorem nodup_sublist_length_le {α : Type} [DecidableEq α] :
    ∀ (A B : List α), A.Nodup → (∀ x ∈ A, x ∈ B) → A.length ≤ B.length
  | [], _, _, _ => Nat.zero_le _
  | a :: as, B, hnd, hsub => by
    rcases List.nodup_cons.mp hnd with ⟨ha_not, has_nd⟩
    have haB : a ∈ B := hsub a (List.mem_cons_self ..)
    have hsub' : ∀ x ∈ as, x ∈ B.erase a := by
      intro x hx
      have hxa : x ≠ a := fun h => ha_not (h ▸ hx)
      exact List.mem_erase_of_ne hxa |>.mpr (hsub x (List.mem_cons_of_mem a hx))
    have ih := nodup_sublist_length_le as (B.erase a) has_nd hsub'
    have hlen : (B.erase a).length + 1 = B.length := by
      have h1 := List.length_erase_of_mem haB
      have hpos : 0 < B.length := List.length_pos_of_mem haB
      omega
    simp only [List.length_cons]
    omega

private theorem filter_compl_length {α : Type} (P : α → Bool) :
    ∀ (L : List α), (L.filter P).length + (L.filter (fun x => !(P x))).length = L.length
  | [] => rfl
  | x :: xs => by
    have ih := filter_compl_length P xs
    cases h : P x <;> simp [List.filter, h] <;> omega

private theorem nodup_map_of_inj {α β : Type} {f : α → β} (hinj : ∀ x y, f x = f y → x = y) :
    ∀ (L : List α), L.Nodup → (L.map f).Nodup
  | [], _ => List.nodup_nil
  | x :: xs, hnd => by
    rcases List.nodup_cons.mp hnd with ⟨hnot, hxs⟩
    refine List.nodup_cons.mpr ⟨?_, nodup_map_of_inj hinj xs hxs⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨y, hy, hfy⟩
    exact hnot (hinj y x hfy ▸ hy)

theorem involution_exact_balance {α : Type} [DecidableEq α]
    (L : List α) (hnd : L.Nodup)
    (f : α → α) (hinv : ∀ x, f (f x) = x)
    (hclosed : ∀ x ∈ L, f x ∈ L)
    (P : α → Bool) (hflip : ∀ x ∈ L, P (f x) = !(P x)) :
    (L.filter P).length = (L.filter (fun x => !(P x))).length ∧
    2 * (L.filter P).length = L.length := by
  have hinj : ∀ x y, f x = f y → x = y := fun x y h => by
    have := congrArg f h
    rwa [hinv x, hinv y] at this
  have hle1 : (L.filter P).length ≤ (L.filter (fun x => !(P x))).length := by
    have hnd1 : ((L.filter P).map f).Nodup :=
      nodup_map_of_inj hinj (L.filter P) (hnd.filter P)
    have hsub1 : ∀ y ∈ (L.filter P).map f, y ∈ L.filter (fun x => !(P x)) := by
      intro y hy
      rcases List.mem_map.mp hy with ⟨x, hx, rfl⟩
      rcases List.mem_filter.mp hx with ⟨hxL, hxP⟩
      exact List.mem_filter.mpr ⟨hclosed x hxL, by rw [hflip x hxL, hxP]; rfl⟩
    have := nodup_sublist_length_le ((L.filter P).map f) (L.filter (fun x => !(P x))) hnd1 hsub1
    simpa [List.length_map] using this
  have hle2 : (L.filter (fun x => !(P x))).length ≤ (L.filter P).length := by
    have hnd2 : ((L.filter (fun x => !(P x))).map f).Nodup :=
      nodup_map_of_inj hinj _ (hnd.filter _)
    have hsub2 : ∀ y ∈ (L.filter (fun x => !(P x))).map f, y ∈ L.filter P := by
      intro y hy
      rcases List.mem_map.mp hy with ⟨x, hx, rfl⟩
      rcases List.mem_filter.mp hx with ⟨hxL, hxP⟩
      have hxPf : P x = false := by cases h : P x <;> simp [h] at hxP ⊢
      exact List.mem_filter.mpr ⟨hclosed x hxL, by rw [hflip x hxL, hxPf]; rfl⟩
    have := nodup_sublist_length_le ((L.filter (fun x => !(P x))).map f) (L.filter P) hnd2 hsub2
    simpa [List.length_map] using this
  have heq : (L.filter P).length = (L.filter (fun x => !(P x))).length := Nat.le_antisymm hle1 hle2
  have hsum := filter_compl_length P L
  exact ⟨heq, by omega⟩

/-- Strict 30/30 Balance of `pi` on `A_5`, derived via the explicit fixed-point-free
    involution `p ↦ p * (2 4)(0 1)` inside `A_5`. -/
theorem pi_balanced_30_30_via_involution :
    (a5List.filter pi).length = 30 ∧
    (a5List.filter (fun p => !(pi p))).length = 30 := by
  have hbal := involution_exact_balance a5List a5List_nodup invTau invTau_involutive
    invTau_mem_a5List pi (fun p hp => pi_invTau p ((Bool.and_eq_true _ _).mp (a5List_all_isA5 p hp)).1)
  have hlen : a5List.length = 60 := a5List_length
  omega

/-! Arbitrary-W 2-Pass Butterfly Sponge `Phi_{S_5}` and Bijectivity -/

/-- Pass 1 (L -> R): `u_j = z_j ^^ pi(acc)`, `acc <- acc * g_{u_j}`. -/
def spongePass1Aux (acc : Perm5) : List Bool → List Bool
  | [] => []
  | z :: zs =>
    let u := xor z (pi acc)
    u :: spongePass1Aux (Perm5.mul acc (stepGen u)) zs

/-- Inverse of Pass 1 (L -> R): recovers `z_j = u_j ^^ pi(acc)` using identical accumulator trace. -/
def spongePass1InvAux (acc : Perm5) : List Bool → List Bool
  | [] => []
  | u :: us =>
    let z := xor u (pi acc)
    z :: spongePass1InvAux (Perm5.mul acc (stepGen u)) us

def spongePass1 (zs : List Bool) : List Bool := spongePass1Aux g0 zs
def spongePass1Inv (us : List Bool) : List Bool := spongePass1InvAux g0 us

theorem spongePass1InvAux_spongePass1Aux :
    ∀ (acc : Perm5) (zs : List Bool), spongePass1InvAux acc (spongePass1Aux acc zs) = zs
  | _, [] => rfl
  | acc, z :: zs => by
    simp only [spongePass1Aux, spongePass1InvAux]
    have hx : xor (xor z (pi acc)) (pi acc) = z := by
      cases z <;> cases pi acc <;> rfl
    rw [hx, spongePass1InvAux_spongePass1Aux]

theorem spongePass1Aux_spongePass1InvAux :
    ∀ (acc : Perm5) (us : List Bool), spongePass1Aux acc (spongePass1InvAux acc us) = us
  | _, [] => rfl
  | acc, u :: us => by
    simp only [spongePass1Aux, spongePass1InvAux]
    have hx : xor (xor u (pi acc)) (pi acc) = u := by
      cases u <;> cases pi acc <;> rfl
    rw [hx, spongePass1Aux_spongePass1InvAux]

theorem spongePass1Aux_length :
    ∀ (acc : Perm5) (zs : List Bool), (spongePass1Aux acc zs).length = zs.length
  | _, [] => rfl
  | acc, _ :: zs => by
    simp only [spongePass1Aux, List.length_cons]
    rw [spongePass1Aux_length]

theorem spongePass1InvAux_length :
    ∀ (acc : Perm5) (us : List Bool), (spongePass1InvAux acc us).length = us.length
  | _, [] => rfl
  | acc, _ :: us => by
    simp only [spongePass1InvAux, List.length_cons]
    rw [spongePass1InvAux_length]

/-- Forward sweep helper for Pass 2 (applied to reversed list for R -> L scan):
    `v_j = u_j ^^ pi(acc')`, `acc' <- acc' * g_{1 - v_j}`. -/
def spongePass2FwdAux (acc : Perm5) : List Bool → List Bool
  | [] => []
  | u :: us =>
    let v := xor u (pi acc)
    v :: spongePass2FwdAux (Perm5.mul acc (stepGen (!v))) us

def spongePass2InvFwdAux (acc : Perm5) : List Bool → List Bool
  | [] => []
  | v :: vs =>
    let u := xor v (pi acc)
    u :: spongePass2InvFwdAux (Perm5.mul acc (stepGen (!v))) vs

/-- Pass 2 (R -> L) starting from `acc' = g_1`. -/
def spongePass2 (us : List Bool) : List Bool :=
  (spongePass2FwdAux g1 us.reverse).reverse

def spongePass2Inv (vs : List Bool) : List Bool :=
  (spongePass2InvFwdAux g1 vs.reverse).reverse

theorem spongePass2InvFwdAux_spongePass2FwdAux :
    ∀ (acc : Perm5) (us : List Bool), spongePass2InvFwdAux acc (spongePass2FwdAux acc us) = us
  | _, [] => rfl
  | acc, u :: us => by
    simp only [spongePass2FwdAux, spongePass2InvFwdAux]
    have hx : xor (xor u (pi acc)) (pi acc) = u := by
      cases u <;> cases pi acc <;> rfl
    rw [hx, spongePass2InvFwdAux_spongePass2FwdAux]

theorem spongePass2FwdAux_spongePass2InvFwdAux :
    ∀ (acc : Perm5) (vs : List Bool), spongePass2FwdAux acc (spongePass2InvFwdAux acc vs) = vs
  | _, [] => rfl
  | acc, v :: vs => by
    simp only [spongePass2FwdAux, spongePass2InvFwdAux]
    have hx : xor (xor v (pi acc)) (pi acc) = v := by
      cases v <;> cases pi acc <;> rfl
    rw [hx, spongePass2FwdAux_spongePass2InvFwdAux]

theorem spongePass2FwdAux_length :
    ∀ (acc : Perm5) (us : List Bool), (spongePass2FwdAux acc us).length = us.length
  | _, [] => rfl
  | acc, _ :: us => by
    simp only [spongePass2FwdAux, List.length_cons]
    rw [spongePass2FwdAux_length]

theorem spongePass2InvFwdAux_length :
    ∀ (acc : Perm5) (vs : List Bool), (spongePass2InvFwdAux acc vs).length = vs.length
  | _, [] => rfl
  | acc, _ :: vs => by
    simp only [spongePass2InvFwdAux, List.length_cons]
    rw [spongePass2InvFwdAux_length]

/-- Full 2-pass `A_5` butterfly sponge `Phi_{S_5}` on arbitrary-length bitstrings `List Bool`. -/
def phiS5 (zs : List Bool) : List Bool :=
  spongePass2 (spongePass1 zs)

/-- Exact inverse `Phi_{S_5}^{-1}` on arbitrary-length bitstrings `List Bool`. -/
def phiS5Inv (vs : List Bool) : List Bool :=
  spongePass1Inv (spongePass2Inv vs)

theorem phiS5Inv_phiS5 (zs : List Bool) : phiS5Inv (phiS5 zs) = zs := by
  simp only [phiS5, phiS5Inv, spongePass1, spongePass1Inv, spongePass2, spongePass2Inv]
  rw [List.reverse_reverse, spongePass2InvFwdAux_spongePass2FwdAux, List.reverse_reverse,
      spongePass1InvAux_spongePass1Aux]

theorem phiS5_phiS5Inv (vs : List Bool) : phiS5 (phiS5Inv vs) = vs := by
  simp only [phiS5, phiS5Inv, spongePass1, spongePass1Inv, spongePass2, spongePass2Inv]
  rw [spongePass1Aux_spongePass1InvAux, List.reverse_reverse,
      spongePass2FwdAux_spongePass2InvFwdAux, List.reverse_reverse]

theorem phiS5_length (zs : List Bool) : (phiS5 zs).length = zs.length := by
  simp only [phiS5, spongePass2, spongePass1, List.length_reverse,
             spongePass2FwdAux_length, spongePass1Aux_length]

theorem phiS5Inv_length (vs : List Bool) : (phiS5Inv vs).length = vs.length := by
  simp only [phiS5Inv, spongePass1Inv, spongePass2Inv, List.length_reverse,
             spongePass1InvAux_length, spongePass2InvFwdAux_length]

/-- Bijectivity of `Phi_{S_5}` on `List Bool` (arbitrary `W : Nat`). -/
theorem phiS5_bijective : IsBijective phiS5 := by
  refine ⟨fun a b h => ?_, fun y => ⟨phiS5Inv y, phiS5_phiS5Inv y⟩⟩
  have := congrArg phiS5Inv h
  rwa [phiS5Inv_phiS5, phiS5Inv_phiS5] at this

/-! Cyclic Shift `rotl` / `rotr` Bijectivity for Arbitrary `W` -/

/-- Left cyclic rotation by `k` positions. -/
def rotl (k : Nat) (xs : List Bool) : List Bool :=
  if xs.length = 0 then []
  else
    let r := k % xs.length
    xs.drop r ++ xs.take r

/-- Right cyclic rotation by `k` positions (exact inverse of `rotl k`). -/
def rotr (k : Nat) (xs : List Bool) : List Bool :=
  if xs.length = 0 then []
  else
    let r := k % xs.length
    xs.drop (xs.length - r) ++ xs.take (xs.length - r)

theorem rotl_length (k : Nat) (xs : List Bool) : (rotl k xs).length = xs.length := by
  unfold rotl
  split
  · next h => exact h.symm
  · next h =>
    have hpos : 0 < xs.length := Nat.pos_of_ne_zero h
    have hr : k % xs.length < xs.length := Nat.mod_lt k hpos
    simp only [List.length_append, List.length_drop, List.length_take]
    omega

theorem rotr_length (k : Nat) (xs : List Bool) : (rotr k xs).length = xs.length := by
  unfold rotr
  split
  · next h => exact h.symm
  · next h =>
    have hpos : 0 < xs.length := Nat.pos_of_ne_zero h
    have hr : k % xs.length < xs.length := Nat.mod_lt k hpos
    simp only [List.length_append, List.length_drop, List.length_take]
    omega

private theorem swap_append_drop_take_eq {α : Type} (A B : List α) (m : Nat) (hm : A.length = m) :
    (A ++ B).drop m ++ (A ++ B).take m = B ++ A := by
  subst hm
  simp

theorem rotr_rotl (k : Nat) (xs : List Bool) : rotr k (rotl k xs) = xs := by
  by_cases h0 : xs.length = 0
  · cases xs with
    | nil => simp [rotl, rotr]
    | cons _ _ => simp at h0
  · have hlen : (rotl k xs).length = xs.length := rotl_length k xs
    unfold rotr
    rw [hlen]
    simp only [h0, ite_false]
    unfold rotl
    simp only [h0, ite_false]
    let r := k % xs.length
    have hdrop_len : (xs.drop r).length = xs.length - r := List.length_drop
    change (xs.drop r ++ xs.take r).drop (xs.length - r) ++
        (xs.drop r ++ xs.take r).take (xs.length - r) = xs
    rw [swap_append_drop_take_eq (xs.drop r) (xs.take r) (xs.length - r) hdrop_len]
    exact List.take_append_drop r xs

theorem rotl_rotr (k : Nat) (xs : List Bool) : rotl k (rotr k xs) = xs := by
  by_cases h0 : xs.length = 0
  · cases xs with
    | nil => simp [rotl, rotr]
    | cons _ _ => simp at h0
  · have hpos : 0 < xs.length := Nat.pos_of_ne_zero h0
    have hr : k % xs.length < xs.length := Nat.mod_lt k hpos
    have hlen : (rotr k xs).length = xs.length := rotr_length k xs
    unfold rotl
    rw [hlen]
    simp only [h0, ite_false]
    unfold rotr
    simp only [h0, ite_false]
    let r := k % xs.length
    have hdrop_len : (xs.drop (xs.length - r)).length = r := by
      rw [List.length_drop]
      omega
    change (xs.drop (xs.length - r) ++ xs.take (xs.length - r)).drop r ++
        (xs.drop (xs.length - r) ++ xs.take (xs.length - r)).take r = xs
    rw [swap_append_drop_take_eq (xs.drop (xs.length - r)) (xs.take (xs.length - r)) r hdrop_len]
    exact List.take_append_drop (xs.length - r) xs

theorem rotl_bijective (k : Nat) : IsBijective (rotl k) := by
  refine ⟨fun a b h => ?_, fun y => ⟨rotr k y, rotl_rotr k y⟩⟩
  have := congrArg (rotr k) h
  rwa [rotr_rotl, rotr_rotl] at this

/-! Bitwise XOR and Coupled 2-Tape `(S, X)` Butterfly Step Bijectivity -/

/-- Bitwise XOR of equal-length bitstrings. -/
def xorList : List Bool → List Bool → List Bool
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => xor a b :: xorList as bs

theorem xorList_length :
    ∀ (xs ys : List Bool), xs.length = ys.length → (xorList xs ys).length = xs.length
  | [], [], _ => rfl
  | _ :: xs, _ :: ys, h => by
    simp only [List.length_cons] at h
    simp only [xorList, List.length_cons]
    exact congrArg Nat.succ (xorList_length xs ys (Nat.succ.inj h))

theorem xorList_self_right :
    ∀ (xs ys : List Bool), xs.length = ys.length → xorList (xorList xs ys) ys = xs
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
    simp only [List.length_cons] at h
    simp only [xorList]
    have hx : xor (xor a b) b = a := by cases a <;> cases b <;> rfl
    rw [hx, xorList_self_right as bs (Nat.succ.inj h)]

theorem xorList_comm :
    ∀ (xs ys : List Bool), xorList xs ys = xorList ys xs
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by
    simp only [xorList]
    have hx : xor a b = xor b a := by cases a <;> cases b <;> rfl
    rw [hx, xorList_comm as bs]

/-- Coupled 2-tape `M_adv^{*(c)}` step `(S, X) ↦ (S', X')` with butterfly shift `k`:
    1. `S' = rotl k (phiS5 (S ⊕ X))`
    2. `X' = phiS5 (X ⊕ S')` -/
def coupledStep (k : Nat) (p : List Bool × List Bool) : List Bool × List Bool :=
  let S' := rotl k (phiS5 (xorList p.1 p.2))
  let X' := phiS5 (xorList p.2 S')
  (S', X')

/-- Exact inverse of `coupledStep k`. -/
def coupledStepInv (k : Nat) (p : List Bool × List Bool) : List Bool × List Bool :=
  let X := xorList (phiS5Inv p.2) p.1
  let S := xorList (phiS5Inv (rotr k p.1)) X
  (S, X)

theorem coupledStep_preserves_length (W k : Nat) (S X : List Bool)
    (hS : S.length = W) (hX : X.length = W) :
    (coupledStep k (S, X)).1.length = W ∧ (coupledStep k (S, X)).2.length = W := by
  have hSX : S.length = X.length := hS.trans hX.symm
  have hS' : (rotl k (phiS5 (xorList S X))).length = W := by
    rw [rotl_length, phiS5_length, xorList_length S X hSX, hS]
  have hX' : (phiS5 (xorList X (rotl k (phiS5 (xorList S X))))).length = W := by
    rw [phiS5_length, xorList_length X _ (hX.trans hS'.symm), hX]
  exact ⟨hS', hX'⟩

theorem coupledStepInv_preserves_length (W k : Nat) (S' X' : List Bool)
    (hS' : S'.length = W) (hX' : X'.length = W) :
    (coupledStepInv k (S', X')).1.length = W ∧ (coupledStepInv k (S', X')).2.length = W := by
  have hX : (xorList (phiS5Inv X') S').length = W := by
    rw [xorList_length (phiS5Inv X') S' (by rw [phiS5Inv_length, hX', hS']), phiS5Inv_length, hX']
  have hS : (xorList (phiS5Inv (rotr k S')) (xorList (phiS5Inv X') S')).length = W := by
    rw [xorList_length _ _ (by rw [phiS5Inv_length, rotr_length, hS', hX]),
        phiS5Inv_length, rotr_length, hS']
  exact ⟨hS, hX⟩

/-- Left inverse of coupled 2-tape `(S, X)` step for ALL widths `W` and shifts `k`. -/
theorem coupledStepInv_coupledStep (W k : Nat) (S X : List Bool)
    (hS : S.length = W) (hX : X.length = W) :
    coupledStepInv k (coupledStep k (S, X)) = (S, X) := by
  have hSX : S.length = X.length := hS.trans hX.symm
  have hS'_len : (rotl k (phiS5 (xorList S X))).length = W := by
    rw [rotl_length, phiS5_length, xorList_length S X hSX, hS]
  simp only [coupledStep, coupledStepInv]
  rw [phiS5Inv_phiS5, xorList_self_right X _ (hX.trans hS'_len.symm),
      rotr_rotl, phiS5Inv_phiS5, xorList_self_right S X hSX]

/-- Right inverse of coupled 2-tape `(S, X)` step for ALL widths `W` and shifts `k`. -/
theorem coupledStep_coupledStepInv (W k : Nat) (S' X' : List Bool)
    (hS' : S'.length = W) (hX' : X'.length = W) :
    coupledStep k (coupledStepInv k (S', X')) = (S', X') := by
  have hlen := coupledStepInv_preserves_length W k S' X' hS' hX'
  have hX_len : (xorList (phiS5Inv X') S').length = W := hlen.2
  have hZ_len : (phiS5Inv (rotr k S')).length = W := by
    rw [phiS5Inv_length, rotr_length, hS']
  have hY_len : (phiS5Inv X').length = W := by
    rw [phiS5Inv_length, hX']
  simp only [coupledStep, coupledStepInv]
  rw [xorList_self_right _ _ (hZ_len.trans hX_len.symm),
      phiS5_phiS5Inv, rotl_rotr,
      xorList_self_right _ _ (hY_len.trans hS'.symm),
      phiS5_phiS5Inv]

/-- Exact Latin-square row bijectivity (fixing `X` of length `W`, `S ↦ rotl k (phiS5 (S ⊕ X))`
    is a bijection on `{S : List Bool // S.length = W}` for ALL `W, k`). -/
theorem latin_square_row_bijective (W k : Nat) (X : List Bool) (hX : X.length = W) :
    IsBijective
      (fun S : {xs : List Bool // xs.length = W} =>
        (⟨rotl k (phiS5 (xorList S.1 X)), by
          rw [rotl_length, phiS5_length, xorList_length S.1 X (S.2.trans hX.symm), S.2]⟩ :
          {xs : List Bool // xs.length = W})) := by
  refine ⟨?_, ?_⟩
  · rintro ⟨s1, hs1⟩ ⟨s2, hs2⟩ heq
    have hv : rotl k (phiS5 (xorList s1 X)) = rotl k (phiS5 (xorList s2 X)) :=
      congrArg Subtype.val heq
    have h1 := congrArg (fun u => xorList (phiS5Inv (rotr k u)) X) hv
    rw [rotr_rotl, rotr_rotl, phiS5Inv_phiS5, phiS5Inv_phiS5,
        xorList_self_right s1 X (hs1.trans hX.symm),
        xorList_self_right s2 X (hs2.trans hX.symm)] at h1
    exact Subtype.ext h1
  · rintro ⟨y, hy⟩
    refine ⟨⟨xorList (phiS5Inv (rotr k y)) X, by
      rw [xorList_length _ _ (by rw [phiS5Inv_length, rotr_length, hy, hX]),
          phiS5Inv_length, rotr_length, hy]⟩, ?_⟩
    apply Subtype.ext
    dsimp only
    rw [xorList_self_right _ _ (by rw [phiS5Inv_length, rotr_length, hy, hX]),
        phiS5_phiS5Inv, rotl_rotr]


/-! ==========================================================================
    SECTION 3: EXACT 3-WAY CUBE-BALANCE THEOREM (LINE 139 AUDIT)
    ========================================================================== -/

/-- Exact 3-Way Cube-Balance Upper Bound:
    For all `r, M, W : Nat` with phase time budget `T_ph = r * M * W`,
    the minimum of the three evaluators `S_1 = M * W`, `S_2 = r * W`, `S_3 = r * M`
    satisfies `min(M*W, min(r*W, r*M))^3 <= T_ph^2` (asymptotic ceiling `T_ph^{2/3}`). -/
theorem cube_balance_three_way (r M W : Nat) :
    let T_ph := r * M * W
    (min (M * W) (min (r * W) (r * M))) ^ 3 ≤ T_ph ^ 2 := by
  dsimp only
  let m := min (M * W) (min (r * W) (r * M))
  have h1 : m ≤ M * W := Nat.min_le_left _ _
  have h23 : m ≤ min (r * W) (r * M) := Nat.min_le_right _ _
  have h2 : m ≤ r * W := Nat.le_trans h23 (Nat.min_le_left _ _)
  have h3 : m ≤ r * M := Nat.le_trans h23 (Nat.min_le_right _ _)
  have hmul : m * m * m ≤ (M * W) * (r * W) * (r * M) :=
    Nat.mul_le_mul (Nat.mul_le_mul h1 h2) h3
  have hlhs : m ^ 3 = m * m * m := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  have hrhs : (M * W) * (r * W) * (r * M) = (r * M * W) ^ 2 := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    ac_rfl
  change m ^ 3 ≤ (r * M * W) ^ 2
  rw [hlhs, ← hrhs]
  exact hmul

/-- Line 139 Primary Collapse Theorem:
    For ALL `r, M, W : Nat` with `T_ph = r * M * W`,
    `min(r * W, r * M)^2 <= r * T_ph`.
    Hence setting `r = O(log T)` collapses `min(S_2, S_3)` to `O~(sqrt(T))`
    simultaneously at EVERY `(M, W)`. -/
theorem line139_primary_collapse (r M W : Nat) :
    let T_ph := r * M * W
    (min (r * W) (r * M)) ^ 2 ≤ r * T_ph := by
  dsimp only
  let m := min (r * W) (r * M)
  have h1 : m ≤ r * W := Nat.min_le_left _ _
  have h2 : m ≤ r * M := Nat.min_le_right _ _
  have hmul : m * m ≤ (r * W) * (r * M) := Nat.mul_le_mul h1 h2
  have hlhs : m ^ 2 = m * m := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  have hrhs : (r * W) * (r * M) = r * (r * M * W) := by ac_rfl
  change m ^ 2 ≤ r * (r * M * W)
  rw [hlhs, ← hrhs]
  exact hmul

/-- Line 139 Balanced Fallback Collapse Theorem:
    When `r = M` and `W = r^2` (so `T_ph = r^4`, matching Line 139's `M = r = sqrt(T_ph / W)`
    at `W = sqrt(T_ph)`), the third evaluator `S_3 = r * M = r^2` satisfies
    `(r * M)^2 = T_ph` (exact `sqrt(T_ph)` collapse via Borodin DFS!), even though
    `M * W = r * W = r^3` (`T_ph^{3/4}`). -/
theorem line139_balanced_fallback_collapse (r : Nat) :
    let M := r
    let W := r ^ 2
    let T_ph := r * M * W
    (r * M) ^ 2 = T_ph ∧ M * W = r ^ 3 ∧ r * W = r ^ 3 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_assoc]
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_assoc]

/-- Cube-Balance Sharpness Theorem:
    At the symmetric cube point `r = M = W` (`T_ph = r^3`), all three evaluators equal `r^2`,
    hitting `(r^2)^3 = T_ph^2` (`T_ph^{2/3}`) AND strictly beating `sqrt(T_ph)`
    (`(r^2)^2 > T_ph`) for every `r >= 2`. -/
theorem cube_balance_sharpness (r : Nat) :
    let M := r
    let W := r
    let T_ph := r * M * W
    M * W = r ^ 2 ∧
    r * W = r ^ 2 ∧
    r * M = r ^ 2 ∧
    (r ^ 2) ^ 3 = T_ph ^ 2 ∧
    (2 ≤ r → T_ph < (r ^ 2) ^ 2) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
  · intro hr
    have hr3_pos : 0 < r * r * r :=
      Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (by omega)
    have hlt : 1 * (r * r * r) < r * (r * r * r) :=
      Nat.mul_lt_mul_of_pos_right (by omega) hr3_pos
    have hrhs : (r ^ 2) ^ 2 = r * (r * r * r) := by
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
    rw [hrhs]
    simpa [Nat.one_mul] using hlt

/-- Uniqueness of the Cube-Balance Optimum:
    For positive `r, M, W > 0`, equality `(min (M*W) (min (r*W) (r*M)))^3 = (r*M*W)^2`
    holds if and only if `r = M ∧ M = W`. -/
theorem cube_balance_unique_optimum (r M W : Nat) (hr : 0 < r) (hM : 0 < M) (hW : 0 < W) :
    (min (M * W) (min (r * W) (r * M))) ^ 3 = (r * M * W) ^ 2 ↔ (r = M ∧ M = W) := by
  constructor
  · intro heq
    let m := min (M * W) (min (r * W) (r * M))
    have h1 : m ≤ M * W := Nat.min_le_left _ _
    have h23 : m ≤ min (r * W) (r * M) := Nat.min_le_right _ _
    have h2 : m ≤ r * W := Nat.le_trans h23 (Nat.min_le_left _ _)
    have h3 : m ≤ r * M := Nat.le_trans h23 (Nat.min_le_right _ _)
    have hm_pos : 0 < m := by
      have hMW : 0 < M * W := Nat.mul_pos hM hW
      have hrW : 0 < r * W := Nat.mul_pos hr hW
      have hrM : 0 < r * M := Nat.mul_pos hr hM
      omega
    have hprod : m * m * m = (M * W) * (r * W) * (r * M) := by
      have hlhs : m ^ 3 = m * m * m := by
        simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
      have hrhs : (M * W) * (r * W) * (r * M) = (r * M * W) ^ 2 := by
        simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
      rw [← hlhs, hrhs]
      exact heq
    have heq1 : m = M * W := by
      rcases Nat.eq_or_lt_of_le h1 with h | hlt
      · exact h
      · have hlt2 : m * m < (M * W) * (r * W) :=
          Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt hm_pos) (Nat.mul_le_mul_left _ h2)
        have hlt3 : m * m * m < (M * W) * (r * W) * (r * M) :=
          Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt2 hm_pos) (Nat.mul_le_mul_left _ h3)
        omega
    have heq2 : m = r * W := by
      rcases Nat.eq_or_lt_of_le h2 with h | hlt
      · exact h
      · have hlt2 : m * m < (M * W) * (r * W) :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_right m h1) (Nat.mul_lt_mul_of_pos_left hlt (Nat.mul_pos hM hW))
        have hlt3 : m * m * m < (M * W) * (r * W) * (r * M) :=
          Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlt2 hm_pos) (Nat.mul_le_mul_left _ h3)
        omega
    have heq3 : m = r * M := by
      rcases Nat.eq_or_lt_of_le h3 with h | hlt
      · exact h
      · have hle2 : m * m ≤ (M * W) * (r * W) := Nat.mul_le_mul h1 h2
        have hlt3 : m * m * m < (M * W) * (r * W) * (r * M) :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_right m hle2)
            (Nat.mul_lt_mul_of_pos_left hlt (Nat.mul_pos (Nat.mul_pos hM hW) (Nat.mul_pos hr hW)))
        omega
    have hMW_rW : M * W = r * W := heq1.symm.trans heq2
    have hrW_rM : r * W = r * M := heq2.symm.trans heq3
    have hrM_eq : r = M := (Nat.eq_of_mul_eq_mul_right hW hMW_rW).symm
    have hMW_eq : M = W := (Nat.eq_of_mul_eq_mul_left hr hrW_rM).symm
    exact ⟨hrM_eq, hMW_eq⟩
  · rintro ⟨rfl, rfl⟩
    simp only [Nat.min_self, Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    ac_rfl

end Wall2Part2
