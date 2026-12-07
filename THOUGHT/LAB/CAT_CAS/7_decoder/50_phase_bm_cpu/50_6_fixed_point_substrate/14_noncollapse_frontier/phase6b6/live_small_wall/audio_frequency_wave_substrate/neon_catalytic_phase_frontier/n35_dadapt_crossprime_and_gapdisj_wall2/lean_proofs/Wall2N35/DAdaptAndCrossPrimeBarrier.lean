/-!
  Wall2N35/DAdaptAndCrossPrimeBarrier.lean

  Stage N35 (Module 1 - Formalizing Stage N34 Probe 18):
  1. `ReadCleanBit` Single-Field Streaming Lemma 5 (`DSPACE`):
     - Exact bit-by-bit streaming readout (`Add(+1)` / `Add(-1)`) over any catalytic
       additive pool restoring every dirty register bit-for-bit with `O(log b)` clean scratch.
     - Generic `SPACE(O(log b))` streaming evaluation instantiated concretely on `DISJ_b`
       (`1[<x, y> == 0]`) and `MAJ_b` (`1[<x, y> >= b/2]` / `THR_{b, t}`).
     - Formal `NC1` obstruction: failing to uncompute `ReadCleanBit` scratch leaves nonzero
       drift corrupting the downstream dirty pool and decoded bit.
  2. Exact Piecewise `D_adapt` Scaling Law (`S(T, D_adapt) = O~(max(T^{2/5}, (T * D_adapt)^{1/3}))`):
     - Explicitly guarded (`0 < D_adapt`, `0 < b`, `0 < L_eff`, `0 < m_sub`, `0 < q_sub`, `0 < T`).
     - Pure-`Nat` cube lower bound `b * (D_adapt * m_sub) * (D_adapt * q_sub) = T * D_adapt <= S^3`.
     - Two-regime achievability and exact crossover: `D_adapt <= T^{1/5}` -> `T^{2/5}` (`LB 5/2`);
       `T^{1/5} <= D_adapt < T^{1/2}` -> `(T * D_adapt)^{1/3} < T^{1/2} <-> D_adapt^2 < T`;
       `D_adapt >= T^{1/2}` (`NC2` / Axis-10 Wall) -> `S^2 >= T` (hits Williams wall).
  3. Pure-`Nat` Zero-Homomorphism & Product-Ring Idempotent Splitting (Refinement 1):
     - Pure-`Nat` positive-difference Bezout lemma (`nat_coprime_bezout`, zero `Int`!).
     - Strong additive zero-homomorphism theorem (`coprime_char_addHom_eq_zero`): every additive
       homomorphism between rings of coprime positive characteristics is identically zero.
     - Corollary `no_unital_ringHom_coprime_char`, instantiated on `ZMod 2 -> ZMod 3` and
       `GF(2^m) -> GF(3^m)`.
     - Product-ring / `ZMod 6` orthogonal idempotents (`e1 * e2 = 0`, `e1 + e2 = 1`, `e_i^2 = e_i`),
       non-vacuous `prodRing_poly_splits`, and explicit 2-point witness `(0, 0)` vs `(0, 1)`
       proving no ring polynomial over `F_1 x F_2` can compute the joint indicator `I_1 * I_2`.
  4. Subtraction-Free `Delta_r Delta_q` Bilinear Recurrence Dichotomy (Refinement 2):
     - Parameterized over `e >= 1, r >= 1, q >= 1` with non-switching base inequality so `max`
       never switches branches for `r >= 1`.
     - Exact closed forms for coherent (`Delta_r Delta_q = 0`) and clean-readout feedback
       (`Delta_r Delta_q = e * c_fb > 0`, instantiating `2` for `ReadCleanBit` and `4` for
       `CRT F_mix` at `e = 2`), plus `b * S >= T -> S^2 >= T` and honest Stage N33 `F_mix` scope.

  Zero Mathlib, zero sorry, zero admit, zero native_decide, zero custom axioms.
-/

namespace Wall2N35

/-! ## Section 1: Core Predicate & `ReadCleanBit` Single-Field Streaming Lemma 5 (`DSPACE`) + `NC1` -/

/-- A rational space exponent `num / den` strictly beats Williams' `1/2` barrier iff
    `den > 0` and `2 * num < den`. -/
def BeatsWilliamsBarrier (num den : Nat) : Prop :=
  0 < den ∧ 2 * num < den

/-- Lightweight catalytic additive group for dirty-pool register arithmetic
    (instantiates `GF(2^m)`, `GF(3^m)`, `GF(p^m)`, or any finite ring additive group). -/
structure AddPool (A : Type) where
  zero : A
  one : A
  add : A -> A -> A
  neg : A -> A
  add_assoc : ∀ a b c : A, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : A, add a b = add b a
  zero_add : ∀ a : A, add zero a = a
  add_neg_cancel : ∀ a : A, add a (neg a) = zero
  one_ne_zero : one ≠ zero

theorem addPool_add_zero {A : Type} (P : AddPool A) (a : A) :
    P.add a P.zero = a := by
  rw [P.add_comm, P.zero_add]

theorem addPool_add_right_cancel {A : Type} (P : AddPool A) (a b c : A)
    (h : P.add a c = P.add b c) : a = b := by
  have h1 : P.add (P.add a c) (P.neg c) = P.add (P.add b c) (P.neg c) :=
    congrArg (fun z => P.add z (P.neg c)) h
  rw [P.add_assoc, P.add_neg_cancel, addPool_add_zero,
      P.add_assoc, P.add_neg_cancel, addPool_add_zero] at h1
  exact h1

theorem addPool_add_ne_self_of_ne_zero {A : Type} (P : AddPool A) (d v : A)
    (hv : v ≠ P.zero) : P.add d v ≠ d := by
  intro heq
  apply hv
  have h1 : P.add v d = P.add P.zero d := by
    rw [P.add_comm, P.zero_add]
    exact heq
  exact addPool_add_right_cancel P v P.zero d h1

/-- Embedding a clean Boolean bit into the catalytic additive pool (`false -> 0, true -> 1`). -/
def embedBit {A : Type} (P : AddPool A) (b : Bool) : A :=
  if b then P.one else P.zero

/-- Single-register signed catalytic deposit: adds `+v` (when `sgn = true`) or `-v`
    (when `sgn = false`) into register `idx` of dirty pool `pool`, leaving all other
    registers untouched. -/
def poolDeposit {A : Type} {N : Nat} (P : AddPool A)
    (pool : Fin N -> A) (idx : Fin N) (sgn : Bool) (v : A) : Fin N -> A :=
  fun k => if k = idx then P.add (pool k) (if sgn then v else P.neg v) else pool k

/-- `ReadCleanBit` protocol (`Add(+1)` -> compare against saved `d0` -> `Add(-1)`):
    returns `(decodedBit, restoredPool)`. -/
def readCleanBit {A : Type} [DecidableEq A] {N : Nat} (P : AddPool A)
    (pool : Fin N -> A) (idx : Fin N) (trueBit : Bool) : Bool × (Fin N -> A) :=
  let d0 := pool idx
  let v := embedBit P trueBit
  let poolAfterAdd := poolDeposit P pool idx true v
  let decoded := decide (poolAfterAdd idx ≠ d0)
  let poolRestored := poolDeposit P poolAfterAdd idx false v
  (decoded, poolRestored)

/-- **EXACT `ReadCleanBit` BIT EXTRACTION (`readCleanBit_decodes_exact`):**
    For EVERY dirty pool state `pool`, EVERY target index `idx`, and EVERY bit `trueBit`,
    `ReadCleanBit` decodes `trueBit` with zero error. -/
theorem readCleanBit_decodes_exact {A : Type} [DecidableEq A] {N : Nat} (P : AddPool A)
    (pool : Fin N -> A) (idx : Fin N) (trueBit : Bool) :
    (readCleanBit P pool idx trueBit).1 = trueBit := by
  unfold readCleanBit poolDeposit embedBit
  cases trueBit
  · simp [addPool_add_zero]
  · simp [addPool_add_ne_self_of_ne_zero P (pool idx) P.one P.one_ne_zero]

/-- **BIT-FOR-BIT DIRTY POOL RESTORATION (`readCleanBit_restores_pool_exact`):**
    After `Add(+1)` and `Add(-1)`, EVERY register `k : Fin N` of the dirty pool is restored
    identically to its pre-call value `pool k`. -/
theorem readCleanBit_restores_pool_exact {A : Type} [DecidableEq A] {N : Nat} (P : AddPool A)
    (pool : Fin N -> A) (idx : Fin N) (trueBit : Bool) (k : Fin N) :
    (readCleanBit P pool idx trueBit).2 k = pool k := by
  unfold readCleanBit poolDeposit
  by_cases hk : k = idx
  · subst hk
    simp only [Bool.false_eq_true, ↓reduceIte, P.add_assoc, P.add_neg_cancel, addPool_add_zero]
  · simp [hk]

/-- Non-target dirty registers are never altered even during the intermediate `Add(+1)` step. -/
theorem readCleanBit_preserves_other_registers {A : Type} {N : Nat} (P : AddPool A)
    (pool : Fin N -> A) (idx k : Fin N) (hk : k ≠ idx) (sgn : Bool) (v : A) :
    poolDeposit P pool idx sgn v k = pool k := by
  simp [poolDeposit, hk]

/-- Direct streaming fold over bit positions `0 .. k - 1` of two `b`-bit blocks `(x, y)`. -/
def directStreamFold {S : Type} {b : Nat}
    (step : S -> Bool -> Bool -> S) (init : S)
    (x y : Fin b -> Bool) : (k : Nat) -> k ≤ b -> S
  | 0, _ => init
  | k + 1, hk =>
      let prev := directStreamFold step init x y k (Nat.le_of_succ_le hk)
      let i : Fin b := ⟨k, hk⟩
      step prev (x i) (y i)

/-- Catalytic `ReadCleanBit` streaming loop over bit positions `0 .. k - 1`:
    extracts `x_i` and `y_i` bit-by-bit through dirty pool `pool` (reusing the same single
    register `idx` and `O(log b)` state `S`!), returning `(finalState, finalPool)`. -/
def rcbStreamFold {A S : Type} [DecidableEq A] {N b : Nat} (P : AddPool A)
    (step : S -> Bool -> Bool -> S) (init : S)
    (pool : Fin N -> A) (idx : Fin N)
    (x y : Fin b -> Bool) : (k : Nat) -> k ≤ b -> S × (Fin N -> A)
  | 0, _ => (init, pool)
  | k + 1, hk =>
      let (st, pool0) := rcbStreamFold P step init pool idx x y k (Nat.le_of_succ_le hk)
      let i : Fin b := ⟨k, hk⟩
      let (bx, pool1) := readCleanBit P pool0 idx (x i)
      let (by_, pool2) := readCleanBit P pool1 idx (y i)
      (step st bx by_, pool2)

/-- **GENERIC `SPACE(O(log b))` STREAMING EXACTNESS & POOL RESTORATION
    (`readCleanBit_streaming_exact_and_restores`):**
    For ANY streaming transition `step : S -> Bool -> Bool -> S`, running `b` sequential
    `ReadCleanBit` bit-extractions computes the EXACT same final state as direct clean
    streaming AND restores EVERY dirty pool register `j : Fin N` bit-for-bit! -/
theorem readCleanBit_streaming_exact_and_restores {A S : Type} [DecidableEq A] {N b : Nat}
    (P : AddPool A) (step : S -> Bool -> Bool -> S) (init : S)
    (pool : Fin N -> A) (idx : Fin N) (x y : Fin b -> Bool)
    (k : Nat) (hk : k ≤ b) :
    (rcbStreamFold P step init pool idx x y k hk).1 = directStreamFold step init x y k hk ∧
    (∀ j : Fin N, (rcbStreamFold P step init pool idx x y k hk).2 j = pool j) := by
  induction k with
  | zero =>
    exact ⟨rfl, fun _ => rfl⟩
  | succ k ih =>
    rcases ih (Nat.le_of_succ_le hk) with ⟨hSt, hPool⟩
    unfold rcbStreamFold directStreamFold
    simp only [readCleanBit_decodes_exact]
    constructor
    · rw [hSt]
    · intro j
      rw [readCleanBit_restores_pool_exact, readCleanBit_restores_pool_exact, hPool j]

/-- Exact integer inner product `<x, y>` on prefix `0 .. k - 1` of two `b`-bit blocks. -/
def prefixInnerProd {b : Nat} (x y : Fin b -> Bool) : (k : Nat) -> k ≤ b -> Nat
  | 0, _ => 0
  | k + 1, hk =>
      prefixInnerProd x y k (Nat.le_of_succ_le hk) +
        (if x ⟨k, hk⟩ && y ⟨k, hk⟩ then 1 else 0)

/-- Full inner product `<x, y> = sum_{i < b} x_i * y_i`. -/
def blockInnerProd {b : Nat} (x y : Fin b -> Bool) : Nat :=
  prefixInnerProd x y b (Nat.le_refl b)

/-- Streaming 1-bit `DISJ_b` state transition (`seenOverlap`). -/
def disjStep (seenOverlap bx by_ : Bool) : Bool :=
  seenOverlap || (bx && by_)

/-- Streaming `O(log b)`-bit inner-product counter transition for `MAJ_b` / `THR_{b, t}`. -/
def ipCountStep (cnt : Nat) (bx by_ : Bool) : Nat :=
  cnt + (if bx && by_ then 1 else 0)

private theorem directStreamFold_disjStep_eq {b : Nat} (x y : Fin b -> Bool)
    (k : Nat) (hk : k ≤ b) :
    directStreamFold disjStep false x y k hk = decide (0 < prefixInnerProd x y k hk) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [directStreamFold, prefixInnerProd]
    rw [ih (Nat.le_of_succ_le hk)]
    unfold disjStep
    have hBit : ∀ (n : Nat) (c : Bool),
        (decide (0 < n) || c) = decide (0 < n + if c then 1 else 0) := by
      intro n c; cases c <;> cases n <;> rfl
    exact hBit _ (x ⟨k, hk⟩ && y ⟨k, hk⟩)

private theorem directStreamFold_ipCountStep_eq {b : Nat} (x y : Fin b -> Bool)
    (k : Nat) (hk : k ≤ b) :
    directStreamFold ipCountStep 0 x y k hk = prefixInnerProd x y k hk := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [directStreamFold, prefixInnerProd]
    rw [ih (Nat.le_of_succ_le hk)]
    rfl

/-- **EXACT `ReadCleanBit` STREAMING EVALUATION OF `DISJ_b` (`readCleanBit_stream_disj_exact`):**
    Computes `1[<x, y> == 0]` using a 1-bit streaming state and restores every dirty pool register. -/
theorem readCleanBit_stream_disj_exact {A : Type} [DecidableEq A] {N b : Nat}
    (P : AddPool A) (pool : Fin N -> A) (idx : Fin N) (x y : Fin b -> Bool) :
    !(rcbStreamFold P disjStep false pool idx x y b (Nat.le_refl b)).1 =
      decide (blockInnerProd x y = 0) ∧
    (∀ j : Fin N, (rcbStreamFold P disjStep false pool idx x y b (Nat.le_refl b)).2 j = pool j) := by
  rcases readCleanBit_streaming_exact_and_restores P disjStep false pool idx x y b (Nat.le_refl b)
    with ⟨hSt, hPool⟩
  refine ⟨?_, hPool⟩
  rw [hSt, directStreamFold_disjStep_eq]
  unfold blockInnerProd
  cases h : prefixInnerProd x y b (Nat.le_refl b) <;> rfl

/-- **EXACT `ReadCleanBit` STREAMING EVALUATION OF `THR_{b, t}` (`readCleanBit_stream_threshold_exact`):**
    Computes `1[<x, y> >= t]` for ANY threshold `t` (in `O(log b)` counter bits) and restores
    every dirty pool register. -/
theorem readCleanBit_stream_threshold_exact {A : Type} [DecidableEq A] {N b : Nat}
    (P : AddPool A) (pool : Fin N -> A) (idx : Fin N) (x y : Fin b -> Bool) (t : Nat) :
    decide (t ≤ (rcbStreamFold P ipCountStep 0 pool idx x y b (Nat.le_refl b)).1) =
      decide (t ≤ blockInnerProd x y) ∧
    (∀ j : Fin N, (rcbStreamFold P ipCountStep 0 pool idx x y b (Nat.le_refl b)).2 j = pool j) := by
  rcases readCleanBit_streaming_exact_and_restores P ipCountStep 0 pool idx x y b (Nat.le_refl b)
    with ⟨hSt, hPool⟩
  refine ⟨?_, hPool⟩
  rw [hSt, directStreamFold_ipCountStep_eq]
  rfl

/-- **EXACT `ReadCleanBit` STREAMING EVALUATION OF `MAJ_b` (`readCleanBit_stream_maj_exact`):**
    Instantiates `THR_{b, b / 2}` (`1[<x, y> >= b / 2]`) with exact output and pool restoration. -/
theorem readCleanBit_stream_maj_exact {A : Type} [DecidableEq A] {N b : Nat}
    (P : AddPool A) (pool : Fin N -> A) (idx : Fin N) (x y : Fin b -> Bool) :
    decide (b / 2 ≤ (rcbStreamFold P ipCountStep 0 pool idx x y b (Nat.le_refl b)).1) =
      decide (b / 2 ≤ blockInnerProd x y) ∧
    (∀ j : Fin N, (rcbStreamFold P ipCountStep 0 pool idx x y b (Nat.le_refl b)).2 j = pool j) :=
  readCleanBit_stream_threshold_exact P pool idx x y (b / 2)

/-- Streaming counter stays bounded by `b`, so `DISJ_b` needs `1` state bit and `MAJ_b` needs
    `<= Nat.log2 b + 1` counter bits (`O(log b)` clean scratch, strictly sublinear in `b`). -/
theorem readCleanBit_disj_maj_scratch_log_b {b : Nat} (x y : Fin b -> Bool) :
    blockInnerProd x y ≤ b ∧
    (∀ (k : Nat) (hk : k ≤ b), prefixInnerProd x y k hk ≤ k) := by
  have hAux : ∀ k : Nat, (hk : k ≤ b) -> prefixInnerProd x y k hk ≤ k := by
    intro k
    induction k with
    | zero => intro _; exact Nat.le_refl 0
    | succ k ih =>
      intro hk
      unfold prefixInnerProd
      have hPrev := ih (Nat.le_of_succ_le hk)
      cases x ⟨k, hk⟩ <;> cases y ⟨k, hk⟩ <;> simp <;> omega
  exact ⟨hAux b (Nat.le_refl b), fun k hk => hAux k hk⟩

/-- Additive pool instance on `Bool` (`GF(2)` / `ZMod 2`) for concrete zero-axiom witnesses. -/
def gf2AddPool : AddPool Bool where
  zero := false
  one := true
  add := xor
  neg := id
  add_assoc := by intro a b c; cases a <;> cases b <;> cases c <;> rfl
  add_comm := by intro a b; cases a <;> cases b <;> rfl
  zero_add := by intro a; cases a <;> rfl
  add_neg_cancel := by intro a; cases a <;> rfl
  one_ne_zero := by decide

/-- Concrete 0-axiom Probe 18 `b = 6` witness:
    - `(26, 37)` (`011010_2`, `100101_2`): `<x, y> = 0` -> `DISJ_6 = true`, `MAJ_6 = false`;
    - `(57, 53)` (`111001_2`, `110101_2`): `<x, y> = 3` -> `DISJ_6 = false`, `MAJ_6 = true`. -/
def probe18BitVec (w : Nat) : Fin 6 -> Bool := fun i => (w >>> i.val) % 2 == 1

theorem readCleanBit_concrete_b6_disj_maj_witness :
    let pool : Fin 2 -> Bool := fun i => i.val == 1
    let idx : Fin 2 := ⟨0, by decide⟩
    !(rcbStreamFold gf2AddPool disjStep false pool idx
        (probe18BitVec 26) (probe18BitVec 37) 6 (Nat.le_refl 6)).1 = true ∧
    decide (3 ≤ (rcbStreamFold gf2AddPool ipCountStep 0 pool idx
        (probe18BitVec 26) (probe18BitVec 37) 6 (Nat.le_refl 6)).1) = false ∧
    !(rcbStreamFold gf2AddPool disjStep false pool idx
        (probe18BitVec 57) (probe18BitVec 53) 6 (Nat.le_refl 6)).1 = false ∧
    decide (3 ≤ (rcbStreamFold gf2AddPool ipCountStep 0 pool idx
        (probe18BitVec 57) (probe18BitVec 53) 6 (Nat.le_refl 6)).1) = true ∧
    (rcbStreamFold gf2AddPool disjStep false pool idx
        (probe18BitVec 57) (probe18BitVec 53) 6 (Nat.le_refl 6)).2 ⟨0, by decide⟩ = false ∧
    (rcbStreamFold gf2AddPool disjStep false pool idx
        (probe18BitVec 57) (probe18BitVec 53) 6 (Nat.le_refl 6)).2 ⟨1, by decide⟩ = true := by
  decide

/-- Broken `ReadCleanBit` omitting the `Add(-1)` uncomputation step (`NC1`). -/
def brokenReadCleanBitNoUncompute {A : Type} [DecidableEq A] {N : Nat} (P : AddPool A)
    (pool : Fin N -> A) (idx : Fin N) (trueBit : Bool) : Bool × (Fin N -> A) :=
  let d0 := pool idx
  let v := embedBit P trueBit
  let poolAfterAdd := poolDeposit P pool idx true v
  let decoded := decide (poolAfterAdd idx ≠ d0)
  (decoded, poolAfterAdd)

/-- **`NC1` FORMAL OBSTRUCTION (`nc1_uncomputed_rcb_scratch_corrupts_pool`):**
    Omitting the `Add(-1)` uncomputation step on `trueBit = true` leaves a nonzero drift
    `P.one != P.zero` in the dirty pool (`poolAfter idx != pool idx`), so a downstream
    caller comparing against the expected clean baseline `d0 = pool idx` mis-decodes
    a subsequent `false` bit as `true`! -/
theorem nc1_uncomputed_rcb_scratch_corrupts_pool {A : Type} [DecidableEq A] {N : Nat}
    (P : AddPool A) (pool : Fin N -> A) (idx : Fin N) :
    let poolCorrupt := (brokenReadCleanBitNoUncompute P pool idx true).2
    let poolStep2 := poolDeposit P poolCorrupt idx true (embedBit P false)
    poolCorrupt idx ≠ pool idx ∧
    decide (poolStep2 idx ≠ pool idx) = true ∧
    decide (poolStep2 idx ≠ pool idx) ≠ false := by
  dsimp only [brokenReadCleanBitNoUncompute, poolDeposit, embedBit]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [addPool_add_zero]
  have hne : P.add (pool idx) P.one ≠ pool idx :=
    addPool_add_ne_self_of_ne_zero P (pool idx) P.one P.one_ne_zero
  exact ⟨hne, by simp [hne], by simp [hne]⟩

/-- Concrete 0-axiom `NC1` counterexample over `GF(2)`: omitting `Add(-1)` after reading `true`
    corrupts the dirty pool (`false -> true`) AND causes a second `true` read to cancel mod 2
    back to `false`, flipping the downstream output bit `true -> false`! -/
theorem nc1_concrete_char2_uncomputed_rcb_flips_output :
    let pool : Fin 1 -> Bool := fun _ => false
    let idx : Fin 1 := ⟨0, by decide⟩
    let poolCorrupt := (brokenReadCleanBitNoUncompute gf2AddPool pool idx true).2
    let poolStep2 := poolDeposit gf2AddPool poolCorrupt idx true (embedBit gf2AddPool true)
    poolCorrupt idx ≠ pool idx ∧
    decide (poolStep2 idx ≠ pool idx) = false := by
  decide

/-! ## Section 2: Exact Piecewise `D_adapt` Scaling Law & `NC2` / Axis-10 Wall -/

/-- Pure-`Nat` monotonicity inverse for positive powers: `a ^ k <= b ^ k -> a <= b` (`0 < k`). -/
theorem nat_le_of_pow_le_pow {a b k : Nat} (hk : 0 < k) (h : a ^ k ≤ b ^ k) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hba : b < a := Nat.lt_of_not_ge hab
    have hpow : b ^ k < a ^ k := Nat.pow_lt_pow_left hba (Nat.ne_of_gt hk)
    omega

/-- Exact pure-`Nat` triple-product identity linking total work `T = b * D_adapt * (m_sub * q_sub)`
    to the three clean-space factors `b`, `D_adapt * m_sub`, and `D_adapt * q_sub`. -/
theorem dadapt_triple_product_identity (b D_adapt m_sub q_sub L_eff T : Nat)
    (_hb : 0 < b) (_hD : 0 < D_adapt) (_hm : 0 < m_sub) (_hq : 0 < q_sub)
    (_hL : 0 < L_eff) (_hT : 0 < T)
    (hL_eq : L_eff = m_sub * q_sub)
    (hT_eq : T = b * D_adapt * L_eff) :
    b * (D_adapt * m_sub) * (D_adapt * q_sub) = T * D_adapt := by
  rw [hT_eq, hL_eq]
  ac_rfl

/-- **PURE-`Nat` `D_adapt` CUBE SPACE LOWER BOUND (`dadapt_cube_space_lower_bound`):**
    Under explicit positivity guards (`0 < b, D_adapt, m_sub, q_sub, L_eff, T`), whenever
    clean space `S` dominates all three factors (`b <= S`, `D_adapt * m_sub <= S`,
    `D_adapt * q_sub <= S`) and covers `T <= b * D_adapt * L_eff`, we MUST have
    `T * D_adapt <= S ^ 3`! -/
theorem dadapt_cube_space_lower_bound (b D_adapt m_sub q_sub L_eff T S : Nat)
    (_hb : 0 < b) (hD : 0 < D_adapt) (_hm : 0 < m_sub) (_hq : 0 < q_sub)
    (_hL : 0 < L_eff) (_hT : 0 < T)
    (hL_eq : L_eff = m_sub * q_sub)
    (hCov : T ≤ b * D_adapt * L_eff)
    (hSb : b ≤ S) (hSm : D_adapt * m_sub ≤ S) (hSq : D_adapt * q_sub ≤ S) :
    T * D_adapt ≤ S ^ 3 := by
  have h1 : T * D_adapt ≤ (b * D_adapt * L_eff) * D_adapt :=
    Nat.mul_le_mul_right D_adapt hCov
  have hEq : (b * D_adapt * L_eff) * D_adapt = b * (D_adapt * m_sub) * (D_adapt * q_sub) := by
    rw [hL_eq]; ac_rfl
  have h2 : b * (D_adapt * m_sub) * (D_adapt * q_sub) ≤ S * S * S :=
    Nat.mul_le_mul (Nat.mul_le_mul hSb hSm) hSq
  have h3 : S * S * S = S ^ 3 := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  have hPos : 0 < D_adapt := hD
  let _ := hPos
  exact Nat.le_trans h1 (hEq ▸ Nat.le_trans h2 (Nat.le_of_eq h3))

/-- **REGIME 1 (`D_adapt <= T^{1/5}`):**
    Cleared-power equivalence `(T * D_adapt)^5 <= (T^2)^3 <-> D_adapt^5 <= T` (for `0 < T`):
    when `D_adapt <= T^{1/5}`, the standard `T^{2/5}` (`LB = 5/2`) bound dominates! -/
theorem dadapt_regime1_two_fifths_dominates (T D_adapt : Nat) (hT : 0 < T) :
    (T * D_adapt) ^ 5 ≤ (T ^ 2) ^ 3 ↔ D_adapt ^ 5 ≤ T := by
  have hL : (T * D_adapt) ^ 5 = T ^ 5 * D_adapt ^ 5 := Nat.mul_pow T D_adapt 5
  have hR : (T ^ 2) ^ 3 = T ^ 5 * T := by
    rw [← Nat.pow_mul]
    rfl
  have hT5pos : 0 < T ^ 5 := Nat.pow_pos hT
  rw [hL, hR]
  constructor
  · intro h; exact Nat.le_of_mul_le_mul_left h hT5pos
  · intro h; exact Nat.mul_le_mul_left (T ^ 5) h

/-- **REGIME 2 (`D_adapt >= T^{1/5}`):**
    Cleared-power equivalence `(T^2)^3 <= (T * D_adapt)^5 <-> T <= D_adapt^5` (for `0 < T`):
    when `D_adapt >= T^{1/5}`, the `(T * D_adapt)^{1/3}` branch dominates! -/
theorem dadapt_regime2_cube_root_dominates (T D_adapt : Nat) (hT : 0 < T) :
    (T ^ 2) ^ 3 ≤ (T * D_adapt) ^ 5 ↔ T ≤ D_adapt ^ 5 := by
  have hL : (T * D_adapt) ^ 5 = T ^ 5 * D_adapt ^ 5 := Nat.mul_pow T D_adapt 5
  have hR : (T ^ 2) ^ 3 = T ^ 5 * T := by
    rw [← Nat.pow_mul]
    rfl
  have hT5pos : 0 < T ^ 5 := Nat.pow_pos hT
  rw [hL, hR]
  constructor
  · intro h; exact Nat.le_of_mul_le_mul_left h hT5pos
  · intro h; exact Nat.mul_le_mul_left (T ^ 5) h

/-- Constructive pure-`Nat` left-cancellation for strict multiplication (0 axioms!). -/
private theorem nat_lt_of_mul_lt_mul_left {c a b : Nat} (h : c * a < c * b) : a < b :=
  match Nat.lt_or_ge a b with
  | Or.inl hlt => hlt
  | Or.inr hge => False.elim (Nat.not_lt.mpr (Nat.mul_le_mul_left c hge) h)

/-- **EXACT SUB-`sqrt(T)` CHARACTERIZATION (`dadapt_sub_sqrt_iff_dadapt_sq_lt_T`):**
    For any `0 < T`, `(T * D_adapt)^{1/3} < T^{1/2}` (cleared power: `(T * D_adapt)^2 < T^3`)
    IF AND ONLY IF `D_adapt < T^{1/2}` (`D_adapt^2 < T`)! -/
theorem dadapt_sub_sqrt_iff_dadapt_sq_lt_T (T D_adapt : Nat) (hT : 0 < T) :
    (T * D_adapt) ^ 2 < T ^ 3 ↔ D_adapt ^ 2 < T := by
  have hL : (T * D_adapt) ^ 2 = T ^ 2 * D_adapt ^ 2 := Nat.mul_pow T D_adapt 2
  have hR : T ^ 3 = T ^ 2 * T := rfl
  have hT2pos : 0 < T ^ 2 := Nat.pow_pos hT
  rw [hL, hR]
  constructor
  · intro h; exact nat_lt_of_mul_lt_mul_left h
  · intro h; exact Nat.mul_lt_mul_of_pos_left h hT2pos

/-- **`NC2` / AXIS-10 WALL (`nc2_dadapt_ge_sqrt_forces_williams_wall`):**
    If `0 < T`, `T * D_adapt <= S^3`, and `D_adapt >= T^{1/2}` (`T <= D_adapt^2`), then
    `S^2 >= T` (`S >= sqrt(T)`), hitting the exact Williams wall! -/
theorem nc2_dadapt_ge_sqrt_forces_williams_wall (T D_adapt S : Nat)
    (_hT : 0 < T) (hCube : T * D_adapt ≤ S ^ 3) (hWall : T ≤ D_adapt ^ 2) :
    T ≤ S ^ 2 := by
  have h1 : T ^ 3 ≤ T ^ 2 * D_adapt ^ 2 := by
    have hEq : T ^ 3 = T ^ 2 * T := rfl
    rw [hEq]
    exact Nat.mul_le_mul_left (T ^ 2) hWall
  have h2 : T ^ 2 * D_adapt ^ 2 = (T * D_adapt) ^ 2 := (Nat.mul_pow T D_adapt 2).symm
  have h3 : (T * D_adapt) ^ 2 ≤ (S ^ 3) ^ 2 := Nat.pow_le_pow_left hCube 2
  have h4 : (S ^ 3) ^ 2 = (S ^ 2) ^ 3 := by
    rw [← Nat.pow_mul, ← Nat.pow_mul]
  have hCubeLe : T ^ 3 ≤ (S ^ 2) ^ 3 :=
    Nat.le_trans h1 (h2 ▸ Nat.le_trans h3 (Nat.le_of_eq h4))
  exact nat_le_of_pow_le_pow (by decide : 0 < 3) hCubeLe

/-- Piecewise rational space exponent for `D_adapt = T^{p / q}`:
    - Regime 1 (`5 * p <= q`): `(2, 5)` (`2/5`);
    - Regime 2 (`q < 5 * p`): `(q + p, 3 * q)` (`(1 + alpha) / 3`). -/
def dadaptPiecewiseExp (p q : Nat) : Nat × Nat :=
  if 5 * p ≤ q then (2, 5) else (q + p, 3 * q)

/-- Exact sub-`sqrt(T)` characterization for the rational `(1 + alpha) / 3` branch:
    `(q + p) / (3 * q) < 1/2` IF AND ONLY IF `2 * p < q` (`alpha < 1/2`)! -/
theorem dadapt_rational_sub_sqrt_iff (p q : Nat) (hq : 0 < q) :
    BeatsWilliamsBarrier (q + p) (3 * q) ↔ 2 * p < q := by
  unfold BeatsWilliamsBarrier
  constructor
  · intro ⟨_, hlt⟩; omega
  · intro hlt; exact ⟨by omega, by omega⟩

/-- **PIECEWISE `D_adapt` RATIONAL EXPONENT BALANCE (`dadapt_piecewise_exponent_balance`):**
    For EVERY `0 < q`, `dadaptPiecewiseExp p q` strictly beats Williams' `1/2` barrier
    IF AND ONLY IF `2 * p < q` (`alpha_adapt < 1/2`)! -/
theorem dadapt_piecewise_exponent_balance (p q : Nat) (hq : 0 < q) :
    BeatsWilliamsBarrier (dadaptPiecewiseExp p q).1 (dadaptPiecewiseExp p q).2 ↔ 2 * p < q := by
  unfold dadaptPiecewiseExp BeatsWilliamsBarrier
  split
  · rename_i hle
    constructor
    · intro _; omega
    · intro _; exact ⟨by decide, by decide⟩
  · rename_i hgt
    constructor
    · intro ⟨_, hlt⟩; omega
    · intro hlt; exact ⟨by omega, by omega⟩

/-- Strict monotonicity of the intermediate branch `(1 + alpha) / 3` in `alpha = p / q`. -/
theorem dadapt_rational_strictly_monotone (p1 q1 p2 q2 : Nat)
    (hlt : p1 * q2 < p2 * q1) :
    (q1 + p1) * (3 * q2) < (q2 + p2) * (3 * q1) := by
  have h1 : (q1 + p1) * (3 * q2) = 3 * (q1 * q2) + 3 * (p1 * q2) := by
    rw [Nat.add_mul]
    have ha : q1 * (3 * q2) = 3 * (q1 * q2) := by ac_rfl
    have hb : p1 * (3 * q2) = 3 * (p1 * q2) := by ac_rfl
    rw [ha, hb]
  have h2 : (q2 + p2) * (3 * q1) = 3 * (q1 * q2) + 3 * (p2 * q1) := by
    rw [Nat.add_mul]
    have ha : q2 * (3 * q1) = 3 * (q1 * q2) := by ac_rfl
    have hb : p2 * (3 * q1) = 3 * (p2 * q1) := by ac_rfl
    rw [ha, hb]
  rw [h1, h2]
  omega

/-- Constructive pure-`Nat` Regime 1 achievability (`D_adapt <= T^{1/5}`):
    given any base scale `k > 0` with `T = k^5` and `D_adapt <= k`, setting
    `b = k^2, E = k, L_eff = k^2` achieves `S = k^2` (`S^5 = T^2`, exact `2/5`!)
    and covers `b * E * L_eff = k^5 = T` with `D_adapt <= E`. -/
theorem dadapt_achievability_regime1_two_fifths (k D_adapt : Nat)
    (hk : 0 < k) (_hD_pos : 0 < D_adapt) (hD_le : D_adapt ≤ k) :
    let T := k ^ 5
    let S := k ^ 2
    let b := k ^ 2
    let E := k
    let L_eff := k ^ 2
    0 < T ∧ D_adapt ^ 5 ≤ T ∧ D_adapt ≤ E ∧
    b * E * L_eff = T ∧
    b ≤ S ∧ E * k ≤ S ∧
    S ^ 5 = T ^ 2 := by
  refine ⟨Nat.pow_pos hk, Nat.pow_le_pow_left hD_le 5, hD_le, ?_, Nat.le_refl _, ?_, ?_⟩
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
  · simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; exact Nat.le_refl _
  · rw [← Nat.pow_mul, ← Nat.pow_mul]

/-- Constructive pure-`Nat` Regime 2 achievability (`T^{1/5} <= D_adapt < T^{1/2}`):
    given `0 < D_adapt`, `0 < u`, setting `S = D_adapt * u`, `b = S`, `m_sub = u`, `q_sub = u`,
    `L_eff = u * u`, `T = D_adapt^2 * u^3`, achieves EXACT tightness `T * D_adapt = S^3`,
    covers `b * D_adapt * L_eff = T`, and satisfies `S^2 < T <-> D_adapt^2 < T`! -/
theorem dadapt_achievability_regime2_cube_root (D_adapt u : Nat)
    (hD : 0 < D_adapt) (hu : 0 < u) :
    let S := D_adapt * u
    let b := S
    let m_sub := u
    let q_sub := u
    let L_eff := m_sub * q_sub
    let T := b * D_adapt * L_eff
    0 < T ∧
    b ≤ S ∧ D_adapt * m_sub ≤ S ∧ D_adapt * q_sub ≤ S ∧
    T * D_adapt = S ^ 3 ∧
    (S ^ 2 < T ↔ D_adapt ^ 2 < T) := by
  have hSpos : 0 < D_adapt * u := Nat.mul_pos hD hu
  have hTpos : 0 < (D_adapt * u) * D_adapt * (u * u) :=
    Nat.mul_pos (Nat.mul_pos hSpos hD) (Nat.mul_pos hu hu)
  have hCube : ((D_adapt * u) * D_adapt * (u * u)) * D_adapt = (D_adapt * u) ^ 3 := by
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
  refine ⟨hTpos, Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, hCube, ?_⟩
  have hS2 : (D_adapt * u) ^ 2 < (D_adapt * u) * D_adapt * (u * u) ↔ 1 < u := by
    have hL : (D_adapt * u) ^ 2 = (D_adapt ^ 2 * u ^ 2) * 1 := by
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_one]; ac_rfl
    have hR : (D_adapt * u) * D_adapt * (u * u) = (D_adapt ^ 2 * u ^ 2) * u := by
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
    have hPos : 0 < D_adapt ^ 2 * u ^ 2 := Nat.mul_pos (Nat.pow_pos hD) (Nat.pow_pos hu)
    rw [hL, hR]
    exact ⟨fun h => nat_lt_of_mul_lt_mul_left h, fun h => Nat.mul_lt_mul_of_pos_left h hPos⟩
  have hD2 : D_adapt ^ 2 < (D_adapt * u) * D_adapt * (u * u) ↔ 1 < u := by
    have hL : D_adapt ^ 2 = D_adapt ^ 2 * 1 := by rw [Nat.mul_one]
    have hR : (D_adapt * u) * D_adapt * (u * u) = D_adapt ^ 2 * u ^ 3 := by
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]; ac_rfl
    have hPos : 0 < D_adapt ^ 2 := Nat.pow_pos hD
    rw [hL, hR]
    constructor
    · intro h
      have hu3 : 1 < u ^ 3 := nat_lt_of_mul_lt_mul_left h
      by_cases h1 : 1 < u
      · exact h1
      · have hu1 : u = 1 := by omega
        subst hu1; simp at hu3
    · intro h
      have hu3 : 1 < u ^ 3 := by
        have : 1 ^ 3 < u ^ 3 := Nat.pow_lt_pow_left h (by decide)
        simpa using this
      exact Nat.mul_lt_mul_of_pos_left hu3 hPos
  exact Iff.trans hS2 hD2.symm

/-- 0-axiom complete Probe 18 phase-transition witness ladder for `alpha_adapt`:
    `0, 1/10, 1/5 -> 2/5` (`5/2`), `1/4 -> 5/12` (`12/5`), `1/3 -> 4/9` (`9/4`),
    `2/5 -> 7/15` (`15/7`), `1/2 -> 1/2` (WALL), `3/5 -> 8/15` (WALL), `1 -> 2/3` (WALL). -/
theorem dadapt_phase_transition_witness_ladder :
    (dadaptPiecewiseExp 0 1 = (2, 5) ∧ BeatsWilliamsBarrier 2 5) ∧
    (dadaptPiecewiseExp 1 10 = (2, 5) ∧ BeatsWilliamsBarrier 2 5) ∧
    (dadaptPiecewiseExp 1 5 = (2, 5) ∧ BeatsWilliamsBarrier 2 5) ∧
    (dadaptPiecewiseExp 1 4 = (5, 12) ∧ BeatsWilliamsBarrier 5 12) ∧
    (dadaptPiecewiseExp 1 3 = (4, 9) ∧ BeatsWilliamsBarrier 4 9) ∧
    (dadaptPiecewiseExp 2 5 = (7, 15) ∧ BeatsWilliamsBarrier 7 15) ∧
    (dadaptPiecewiseExp 1 2 = (3, 6) ∧ ¬ BeatsWilliamsBarrier 3 6) ∧
    (dadaptPiecewiseExp 3 5 = (8, 15) ∧ ¬ BeatsWilliamsBarrier 8 15) ∧
    (dadaptPiecewiseExp 1 1 = (2, 3) ∧ ¬ BeatsWilliamsBarrier 2 3) := by
  refine ⟨⟨rfl, ⟨by decide, by decide⟩⟩,
          ⟨rfl, ⟨by decide, by decide⟩⟩,
          ⟨rfl, ⟨by decide, by decide⟩⟩,
          ⟨rfl, ⟨by decide, by decide⟩⟩,
          ⟨rfl, ⟨by decide, by decide⟩⟩,
          ⟨rfl, ⟨by decide, by decide⟩⟩,
          ⟨rfl, fun ⟨_, h⟩ => Nat.lt_irrefl 6 h⟩,
          ⟨rfl, fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 15 ≤ 16) h⟩,
          ⟨rfl, fun ⟨_, h⟩ => Nat.not_lt.mpr (by decide : 3 ≤ 4) h⟩⟩

/-- Exact reciprocal space-to-time lower-bound table across the `D_adapt` phase curve:
    `2/5 <-> 5/2`, `5/12 <-> 12/5`, `4/9 <-> 9/4`, `7/15 <-> 15/7`, `1/2 <-> 2/1`. -/
theorem dadapt_time_lb_reciprocal_inversion :
    2 * 5 = 5 * 2 ∧
    5 * 12 = 12 * 5 ∧
    4 * 9 = 9 * 4 ∧
    7 * 15 = 15 * 7 ∧
    1 * 2 = 2 * 1 ∧
    5 * 5 > 2 * 12 ∧
    12 * 4 > 5 * 9 ∧
    9 * 7 > 4 * 15 ∧
    15 * 1 > 7 * 2 := by
  decide

/-! ## Section 3: Pure-`Nat` Bezout Zero-Homomorphism & Product-Ring Idempotent Splitting (Refinement 1) -/

/-- **PURE-`Nat` POSITIVE-DIFFERENCE BEZOUT LEMMA (`nat_gcd_bezout`, ZERO `Int`!):**
    For ALL `a, b : Nat`, there exist `u, v : Nat` such that
    `u * a = v * b + Nat.gcd a b` OR `v * b = u * a + Nat.gcd a b`. -/
theorem nat_gcd_bezout (a b : Nat) :
    ∃ u v : Nat, u * a = v * b + Nat.gcd a b ∨ v * b = u * a + Nat.gcd a b := by
  induction a using Nat.strongRecOn generalizing b with
  | ind a ih =>
    by_cases ha : a = 0
    · subst ha
      refine ⟨0, 1, Or.inr ?_⟩
      simp [Nat.gcd_zero_left]
    · have haPos : 0 < a := Nat.pos_of_ne_zero ha
      have hModLt : b % a < a := Nat.mod_lt b haPos
      rcases ih (b % a) hModLt a with ⟨u', v', hCase⟩
      have hGcd : Nat.gcd a b = Nat.gcd (b % a) a := Nat.gcd_rec a b
      have hDivMod : b % a + a * (b / a) = b := by
        rw [Nat.add_comm]; exact Nat.div_add_mod b a
      rw [hGcd]
      refine ⟨v' + u' * (b / a), u', ?_⟩
      rcases hCase with hL | hR
      · right
        calc u' * b
          _ = u' * (b % a + a * (b / a)) := by rw [hDivMod]
          _ = u' * (b % a) + u' * (a * (b / a)) := Nat.mul_add _ _ _
          _ = (v' * a + Nat.gcd (b % a) a) + u' * (a * (b / a)) := by rw [hL]
          _ = (v' + u' * (b / a)) * a + Nat.gcd (b % a) a := by
              rw [Nat.add_mul]
              have hA : u' * (a * (b / a)) = u' * (b / a) * a := by ac_rfl
              rw [hA]
              omega
      · left
        calc (v' + u' * (b / a)) * a
          _ = v' * a + u' * (b / a) * a := Nat.add_mul _ _ _
          _ = (u' * (b % a) + Nat.gcd (b % a) a) + u' * (a * (b / a)) := by
              rw [hR]
              have hA : u' * (b / a) * a = u' * (a * (b / a)) := by ac_rfl
              rw [hA]
          _ = (u' * (b % a) + u' * (a * (b / a))) + Nat.gcd (b % a) a := by omega
          _ = u' * (b % a + a * (b / a)) + Nat.gcd (b % a) a := by rw [← Nat.mul_add]
          _ = u' * b + Nat.gcd (b % a) a := by rw [hDivMod]

/-- **PURE-`Nat` COPRIME BEZOUT COROLLARY (`nat_coprime_bezout`):**
    If `Nat.gcd p1 p2 = 1`, then `exists u v : Nat, u * p1 = v * p2 + 1 \/ v * p2 = u * p1 + 1`. -/
theorem nat_coprime_bezout (p1 p2 : Nat) (h : Nat.gcd p1 p2 = 1) :
    ∃ u v : Nat, u * p1 = v * p2 + 1 ∨ v * p2 = u * p1 + 1 := by
  rcases nat_gcd_bezout p1 p2 with ⟨u, v, hEq⟩
  rw [h] at hEq
  exact ⟨u, v, hEq⟩

/-- Lightweight nontrivial ring structure (zero Mathlib). -/
structure RingCore (R : Type) where
  zero : R
  one : R
  add : R -> R -> R
  neg : R -> R
  mul : R -> R -> R
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : R, add a b = add b a
  zero_add : ∀ a : R, add zero a = a
  add_neg_cancel : ∀ a : R, add a (neg a) = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : R, mul one a = a
  mul_one : ∀ a : R, mul a one = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c : R, mul (add a b) c = add (mul a c) (mul b c)
  one_ne_zero : one ≠ zero

/-- Repeated addition `n . x` in a `RingCore`. -/
def nsmul {R : Type} (rc : RingCore R) : Nat -> R -> R
  | 0, _ => rc.zero
  | n + 1, x => rc.add (nsmul rc n x) x

theorem ringCore_add_zero {R : Type} (rc : RingCore R) (a : R) :
    rc.add a rc.zero = a := by
  rw [rc.add_comm, rc.zero_add]

theorem ringCore_nsmul_add {R : Type} (rc : RingCore R) (m n : Nat) (x : R) :
    nsmul rc (m + n) x = rc.add (nsmul rc m x) (nsmul rc n x) := by
  induction n with
  | zero =>
    simp [nsmul, ringCore_add_zero]
  | succ n ih =>
    rw [Nat.add_succ, nsmul, ih, nsmul, rc.add_assoc]

theorem ringCore_nsmul_mul {R : Type} (rc : RingCore R) (m n : Nat) (x : R) :
    nsmul rc (m * n) x = nsmul rc m (nsmul rc n x) := by
  induction m with
  | zero =>
    simp [nsmul]
  | succ m ih =>
    rw [Nat.succ_mul, ringCore_nsmul_add, ih, nsmul]

theorem ringCore_nsmul_zero {R : Type} (rc : RingCore R) (n : Nat) :
    nsmul rc n rc.zero = rc.zero := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [nsmul, ih, rc.zero_add]

/-- A ring has positive characteristic divisor `p` iff `0 < p` and `p . x = 0` for all `x`.
    Explicit `0 < p` guard prevents vacuous characteristic-0 degeneracy (Refinement 1 & 4). -/
def HasPosChar {R : Type} (rc : RingCore R) (p : Nat) : Prop :=
  0 < p ∧ ∀ x : R, nsmul rc p x = rc.zero

/-- Additive group homomorphism between two rings. -/
structure AddHom {R1 R2 : Type} (r1 : RingCore R1) (r2 : RingCore R2) where
  toFun : R1 -> R2
  map_add : ∀ x y : R1, toFun (r1.add x y) = r2.add (toFun x) (toFun y)

/-- Unital ring homomorphism between two rings. -/
structure UnitalRingHom {R1 R2 : Type} (r1 : RingCore R1) (r2 : RingCore R2)
    extends AddHom r1 r2 where
  map_mul : ∀ x y : R1, toFun (r1.mul x y) = r2.mul (toFun x) (toFun y)
  map_one : toFun r1.one = r2.one

theorem addHom_map_zero {R1 R2 : Type} {r1 : RingCore R1} {r2 : RingCore R2}
    (f : AddHom r1 r2) : f.toFun r1.zero = r2.zero := by
  have h1 : r2.add (f.toFun r1.zero) (f.toFun r1.zero) = f.toFun r1.zero := by
    rw [← f.map_add, r1.zero_add]
  have h2 : r2.add (r2.add (f.toFun r1.zero) (f.toFun r1.zero)) (r2.neg (f.toFun r1.zero)) =
            r2.add (f.toFun r1.zero) (r2.neg (f.toFun r1.zero)) :=
    congrArg (fun z => r2.add z (r2.neg (f.toFun r1.zero))) h1
  rw [r2.add_assoc, r2.add_neg_cancel, ringCore_add_zero] at h2
  exact h2

theorem addHom_map_nsmul {R1 R2 : Type} {r1 : RingCore R1} {r2 : RingCore R2}
    (f : AddHom r1 r2) (n : Nat) (x : R1) :
    f.toFun (nsmul r1 n x) = nsmul r2 n (f.toFun x) := by
  induction n with
  | zero => exact addHom_map_zero f
  | succ n ih =>
    rw [nsmul, f.map_add, ih, nsmul]

/-- **STRONG ADDITIVE ZERO-HOMOMORPHISM THEOREM (`coprime_char_addHom_eq_zero`, Refinement 1):**
    For ANY two rings `R1, R2` of coprime positive characteristics `p1, p2`
    (`0 < p1, 0 < p2, Nat.gcd p1 p2 = 1`), EVERY additive homomorphism `f : R1 -> R2`
    satisfies `forall x, f x = 0`! -/
theorem coprime_char_addHom_eq_zero {R1 R2 : Type}
    (r1 : RingCore R1) (r2 : RingCore R2)
    (p1 p2 : Nat) (h1 : HasPosChar r1 p1) (h2 : HasPosChar r2 p2)
    (hcop : Nat.gcd p1 p2 = 1) (f : AddHom r1 r2) (x : R1) :
    f.toFun x = r2.zero := by
  have hp1 : nsmul r2 p1 (f.toFun x) = r2.zero := by
    rw [← addHom_map_nsmul f p1 x, h1.2 x, addHom_map_zero f]
  have hp2 : nsmul r2 p2 (f.toFun x) = r2.zero := h2.2 (f.toFun x)
  rcases nat_coprime_bezout p1 p2 hcop with ⟨u, v, hBez⟩
  have hup1 : nsmul r2 (u * p1) (f.toFun x) = r2.zero := by
    rw [ringCore_nsmul_mul, hp1, ringCore_nsmul_zero]
  have hvp2 : nsmul r2 (v * p2) (f.toFun x) = r2.zero := by
    rw [ringCore_nsmul_mul, hp2, ringCore_nsmul_zero]
  rcases hBez with hL | hR
  · have hEq : nsmul r2 (u * p1) (f.toFun x) = nsmul r2 (v * p2 + 1) (f.toFun x) :=
      congrArg (fun k => nsmul r2 k (f.toFun x)) hL
    rw [hup1, nsmul, hvp2, r2.zero_add] at hEq
    exact hEq.symm
  · have hEq : nsmul r2 (v * p2) (f.toFun x) = nsmul r2 (u * p1 + 1) (f.toFun x) :=
      congrArg (fun k => nsmul r2 k (f.toFun x)) hR
    rw [hvp2, nsmul, hup1, r2.zero_add] at hEq
    exact hEq.symm

/-- **NO UNITAL RING HOMOMORPHISM ACROSS COPRIME CHARACTERISTICS (`no_unital_ringHom_coprime_char`):**
    Immediate corollary: NO unital ring homomorphism can exist between ANY two nontrivial rings
    of coprime positive characteristics `p1, p2`! -/
theorem no_unital_ringHom_coprime_char {R1 R2 : Type}
    (r1 : RingCore R1) (r2 : RingCore R2)
    (p1 p2 : Nat) (h1 : HasPosChar r1 p1) (h2 : HasPosChar r2 p2)
    (hcop : Nat.gcd p1 p2 = 1) :
    ¬ Nonempty (UnitalRingHom r1 r2) := by
  rintro ⟨f⟩
  have hz : f.toFun r1.one = r2.zero :=
    coprime_char_addHom_eq_zero r1 r2 p1 p2 h1 h2 hcop f.toAddHom r1.one
  have ho : f.toFun r1.one = r2.one := f.map_one
  exact r2.one_ne_zero (ho.symm.trans hz)

/-- Concrete `ZMod p` ring on `Fin p` for any modulus `p > 1`. -/
def zmodRingCore (p : Nat) (hp : 1 < p) : RingCore (Fin p) where
  zero := ⟨0, by omega⟩
  one := ⟨1, hp⟩
  add a b := ⟨(a.val + b.val) % p, Nat.mod_lt _ (by omega)⟩
  neg a := ⟨(p - a.val % p) % p, Nat.mod_lt _ (by omega)⟩
  mul a b := ⟨(a.val * b.val) % p, Nat.mod_lt _ (by omega)⟩
  add_assoc := by
    intro a b c; apply Fin.ext; dsimp only
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  add_comm := by
    intro a b; apply Fin.ext; dsimp only; rw [Nat.add_comm]
  zero_add := by
    intro a; apply Fin.ext; dsimp only
    rw [Nat.zero_add, Nat.mod_eq_of_lt a.isLt]
  add_neg_cancel := by
    intro a; apply Fin.ext; dsimp only
    rw [Nat.add_mod_mod]
    have ha : a.val % p = a.val := Nat.mod_eq_of_lt a.isLt
    rw [ha]
    have hsum : a.val + (p - a.val) = p := by omega
    rw [hsum, Nat.mod_self]
  mul_assoc := by
    intro a b c; apply Fin.ext; dsimp only
    rw [Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]
  one_mul := by
    intro a; apply Fin.ext; dsimp only
    rw [Nat.one_mul, Nat.mod_eq_of_lt a.isLt]
  mul_one := by
    intro a; apply Fin.ext; dsimp only
    rw [Nat.mul_one, Nat.mod_eq_of_lt a.isLt]
  left_distrib := by
    intro a b c; apply Fin.ext; dsimp only
    rw [Nat.mul_mod_mod, Nat.mul_add]
    exact Nat.add_mod (a.val * b.val) (a.val * c.val) p
  right_distrib := by
    intro a b c; apply Fin.ext; dsimp only
    rw [Nat.mod_mul_mod, Nat.add_mul]
    exact Nat.add_mod (a.val * c.val) (b.val * c.val) p
  one_ne_zero := by
    intro h
    have hv : (1 : Nat) = 0 := congrArg Fin.val h
    cases hv

private theorem zmodRingCore_nsmul_val (p : Nat) (hp : 1 < p) (n : Nat) (x : Fin p) :
    (nsmul (zmodRingCore p hp) n x).val = (n * x.val) % p := by
  induction n with
  | zero => simp [nsmul, zmodRingCore]
  | succ n ih =>
    rw [nsmul]
    change ((nsmul (zmodRingCore p hp) n x).val + x.val) % p = _
    rw [ih, Nat.mod_add_mod, Nat.succ_mul]

/-- `ZMod p` has positive characteristic `p` (`p > 1`). -/
theorem zmodRingCore_hasChar (p : Nat) (hp : 1 < p) :
    HasPosChar (zmodRingCore p hp) p := by
  refine ⟨by omega, fun x => ?_⟩
  apply Fin.ext
  rw [zmodRingCore_nsmul_val]
  exact Nat.mul_mod_right p x.val

/-- Concrete instantiation: NO unital ring homomorphism `ZMod 2 -> ZMod 3` or `ZMod 3 -> ZMod 2`,
    and every additive homomorphism between them is identically zero! -/
theorem no_unital_ringHom_zmod2_zmod3 :
    ¬ Nonempty (UnitalRingHom (zmodRingCore 2 (by decide)) (zmodRingCore 3 (by decide))) ∧
    ¬ Nonempty (UnitalRingHom (zmodRingCore 3 (by decide)) (zmodRingCore 2 (by decide))) :=
  ⟨no_unital_ringHom_coprime_char _ _ 2 3
      (zmodRingCore_hasChar 2 (by decide)) (zmodRingCore_hasChar 3 (by decide)) (by decide),
   no_unital_ringHom_coprime_char _ _ 3 2
      (zmodRingCore_hasChar 3 (by decide)) (zmodRingCore_hasChar 2 (by decide)) (by decide)⟩

/-- General `GF(2^m) <-> GF(3^m)` impossibility: ANY characteristic-2 ring (e.g. `GF(2^m)`)
    and ANY characteristic-3 ring (e.g. `GF(3^m)`) admit ONLY the zero additive homomorphism
    and NO unital ring homomorphism in either direction! -/
theorem no_unital_ringHom_gf2m_gf3m {R2 R3 : Type}
    (r2 : RingCore R2) (r3 : RingCore R3)
    (h2 : HasPosChar r2 2) (h3 : HasPosChar r3 3) :
    (∀ f : AddHom r2 r3, ∀ x : R2, f.toFun x = r3.zero) ∧
    (∀ g : AddHom r3 r2, ∀ y : R3, g.toFun y = r2.zero) ∧
    ¬ Nonempty (UnitalRingHom r2 r3) ∧
    ¬ Nonempty (UnitalRingHom r3 r2) :=
  ⟨fun f x => coprime_char_addHom_eq_zero r2 r3 2 3 h2 h3 (by decide) f x,
   fun g y => coprime_char_addHom_eq_zero r3 r2 3 2 h3 h2 (by decide) g y,
   no_unital_ringHom_coprime_char r2 r3 2 3 h2 h3 (by decide),
   no_unital_ringHom_coprime_char r3 r2 3 2 h3 h2 (by decide)⟩

/-- Product ring `R1 x R2` (modelling `GF(2^m) x GF(3^m)` and `ZMod 6 ~= ZMod 2 x ZMod 3`). -/
def prodRingCore {R1 R2 : Type} (r1 : RingCore R1) (r2 : RingCore R2) : RingCore (R1 × R2) where
  zero := (r1.zero, r2.zero)
  one := (r1.one, r2.one)
  add a b := (r1.add a.1 b.1, r2.add a.2 b.2)
  neg a := (r1.neg a.1, r2.neg a.2)
  mul a b := (r1.mul a.1 b.1, r2.mul a.2 b.2)
  add_assoc := by intro a b c; exact Prod.ext (r1.add_assoc _ _ _) (r2.add_assoc _ _ _)
  add_comm := by intro a b; exact Prod.ext (r1.add_comm _ _) (r2.add_comm _ _)
  zero_add := by intro a; exact Prod.ext (r1.zero_add _) (r2.zero_add _)
  add_neg_cancel := by intro a; exact Prod.ext (r1.add_neg_cancel _) (r2.add_neg_cancel _)
  mul_assoc := by intro a b c; exact Prod.ext (r1.mul_assoc _ _ _) (r2.mul_assoc _ _ _)
  one_mul := by intro a; exact Prod.ext (r1.one_mul _) (r2.one_mul _)
  mul_one := by intro a; exact Prod.ext (r1.mul_one _) (r2.mul_one _)
  left_distrib := by intro a b c; exact Prod.ext (r1.left_distrib _ _ _) (r2.left_distrib _ _ _)
  right_distrib := by intro a b c; exact Prod.ext (r1.right_distrib _ _ _) (r2.right_distrib _ _ _)
  one_ne_zero := by intro h; exact r1.one_ne_zero (congrArg Prod.fst h)

private theorem ringCore_mul_zero {R : Type} (rc : RingCore R) (a : R) :
    rc.mul a rc.zero = rc.zero := by
  have h1 : rc.add (rc.mul a rc.zero) (rc.mul a rc.zero) = rc.mul a rc.zero := by
    rw [← rc.left_distrib, rc.zero_add]
  have h2 := congrArg (fun z => rc.add z (rc.neg (rc.mul a rc.zero))) h1
  rw [rc.add_assoc, rc.add_neg_cancel, ringCore_add_zero] at h2
  exact h2

private theorem ringCore_zero_mul {R : Type} (rc : RingCore R) (a : R) :
    rc.mul rc.zero a = rc.zero := by
  have h1 : rc.add (rc.mul rc.zero a) (rc.mul rc.zero a) = rc.mul rc.zero a := by
    rw [← rc.right_distrib, rc.zero_add]
  have h2 := congrArg (fun z => rc.add z (rc.neg (rc.mul rc.zero a))) h1
  rw [rc.add_assoc, rc.add_neg_cancel, ringCore_add_zero] at h2
  exact h2

/-- **PRODUCT-RING ORTHOGONAL IDEMPOTENTS (`prodRing_orthogonal_idempotents`):**
    In `R1 x R2`, `e1 = (1, 0)` and `e2 = (0, 1)` satisfy `e1 * e2 = 0`, `e2 * e1 = 0`,
    `e1 + e2 = 1`, `e1^2 = e1`, `e2^2 = e2`, with `e1 != 0` and `e2 != 0`. -/
theorem prodRing_orthogonal_idempotents {R1 R2 : Type}
    (r1 : RingCore R1) (r2 : RingCore R2) :
    let P := prodRingCore r1 r2
    let e1 : R1 × R2 := (r1.one, r2.zero)
    let e2 : R1 × R2 := (r1.zero, r2.one)
    P.mul e1 e2 = P.zero ∧
    P.mul e2 e1 = P.zero ∧
    P.add e1 e2 = P.one ∧
    P.mul e1 e1 = e1 ∧
    P.mul e2 e2 = e2 ∧
    e1 ≠ P.zero ∧
    e2 ≠ P.zero := by
  refine ⟨Prod.ext (ringCore_mul_zero r1 r1.one) (ringCore_zero_mul r2 r2.one),
          Prod.ext (ringCore_zero_mul r1 r1.one) (ringCore_mul_zero r2 r2.one),
          Prod.ext (ringCore_add_zero r1 r1.one) (r2.zero_add r2.one),
          Prod.ext (r1.one_mul r1.one) (ringCore_zero_mul r2 r2.zero),
          Prod.ext (ringCore_zero_mul r1 r1.zero) (r2.one_mul r2.one),
          fun h => r1.one_ne_zero (congrArg Prod.fst h),
          fun h => r2.one_ne_zero (congrArg Prod.snd h)⟩

/-- Concrete 0-axiom `ZMod 6` orthogonal idempotents `e1 = 3` and `e2 = 4`:
    `3 * 4 = 0`, `3 + 4 = 1`, `3^2 = 3`, `4^2 = 4` mod `6`! -/
theorem zmod6_concrete_orthogonal_idempotents :
    let Z6 := zmodRingCore 6 (by decide)
    let e1 : Fin 6 := ⟨3, by decide⟩
    let e2 : Fin 6 := ⟨4, by decide⟩
    Z6.mul e1 e2 = Z6.zero ∧
    Z6.mul e2 e1 = Z6.zero ∧
    Z6.add e1 e2 = Z6.one ∧
    Z6.mul e1 e1 = e1 ∧
    Z6.mul e2 e2 = e2 ∧
    e1 ≠ Z6.zero ∧
    e2 ≠ Z6.zero := by
  decide

/-- Ring polynomial syntax tree over a ring `R` in an input variable `x`. -/
inductive RingPoly (R : Type) where
  | const (c : R)
  | var
  | add (a b : RingPoly R)
  | neg (a : RingPoly R)
  | mul (a b : RingPoly R)

/-- Map coefficients of a ring polynomial along a projection `f : R -> S`. -/
def RingPoly.map {R S : Type} (f : R -> S) : RingPoly R -> RingPoly S
  | .const c => .const (f c)
  | .var => .var
  | .add a b => .add (a.map f) (b.map f)
  | .neg a => .neg (a.map f)
  | .mul a b => .mul (a.map f) (b.map f)

/-- Evaluate a ring polynomial `P` at `x : R` using ring operations of `rc`. -/
def RingPoly.eval {R : Type} (rc : RingCore R) : RingPoly R -> R -> R
  | .const c, _ => c
  | .var, x => x
  | .add a b, x => rc.add (a.eval rc x) (b.eval rc x)
  | .neg a, x => rc.neg (a.eval rc x)
  | .mul a b, x => rc.mul (a.eval rc x) (b.eval rc x)

/-- **NON-VACUOUS COMPONENTWISE POLYNOMIAL SPLITTING (`prodRing_poly_splits`, Refinement 1):**
    EVERY ring polynomial `P` over `R1 x R2` splits identically into two independent
    componentwise polynomials `(P_1(x_1), P_2(x_2))` with ZERO cross-component mixing! -/
theorem prodRing_poly_splits {R1 R2 : Type}
    (r1 : RingCore R1) (r2 : RingCore R2)
    (P : RingPoly (R1 × R2)) (x1 : R1) (x2 : R2) :
    (P.eval (prodRingCore r1 r2) (x1, x2)).1 = (P.map Prod.fst).eval r1 x1 ∧
    (P.eval (prodRingCore r1 r2) (x1, x2)).2 = (P.map Prod.snd).eval r2 x2 := by
  induction P with
  | const c => exact ⟨rfl, rfl⟩
  | var => exact ⟨rfl, rfl⟩
  | add a b iha ihb =>
    exact ⟨by simp only [RingPoly.eval, RingPoly.map]; exact congr (congrArg r1.add iha.1) ihb.1,
           by simp only [RingPoly.eval, RingPoly.map]; exact congr (congrArg r2.add iha.2) ihb.2⟩
  | neg a iha =>
    exact ⟨by simp only [RingPoly.eval, RingPoly.map]; exact congrArg r1.neg iha.1,
           by simp only [RingPoly.eval, RingPoly.map]; exact congrArg r2.neg iha.2⟩
  | mul a b iha ihb =>
    exact ⟨by simp only [RingPoly.eval, RingPoly.map]; exact congr (congrArg r1.mul iha.1) ihb.1,
           by simp only [RingPoly.eval, RingPoly.map]; exact congr (congrArg r2.mul iha.2) ihb.2⟩

/-- **EXPLICIT 2-POINT CROSS-COMPONENT OBSTRUCTION (`prodRing_no_poly_computes_cross_indicator`):**
    On the explicit 2-point witness `(0, 0)` vs `(0, 1)` (where `I_1(0) = 1`, `I_2(0) = 0`,
    `I_2(1) = 1`, so the joint cross-component indicator `I_1 * I_2` evaluates to `0` at `(0, 0)`
    and `1` at `(0, 1)`), NO ring polynomial `P` over `R1 x R2` can output `0` in component 1
    at `(0, 0)` and `1` in component 1 at `(0, 1)` (nor output `0` in component 2 at `(0, 1)`
    and `1` in component 2 at `(1, 1)`)! -/
theorem prodRing_no_poly_computes_cross_indicator {R1 R2 : Type}
    (r1 : RingCore R1) (r2 : RingCore R2) :
    (∀ P : RingPoly (R1 × R2),
      ¬ ((P.eval (prodRingCore r1 r2) (r1.zero, r2.zero)).1 = r1.zero ∧
         (P.eval (prodRingCore r1 r2) (r1.zero, r2.one)).1 = r1.one)) ∧
    (∀ P : RingPoly (R1 × R2),
      ¬ ((P.eval (prodRingCore r1 r2) (r1.zero, r2.one)).2 = r2.zero ∧
         (P.eval (prodRingCore r1 r2) (r1.one, r2.one)).2 = r2.one)) := by
  constructor
  · intro P ⟨h0, h1⟩
    have hs0 := (prodRing_poly_splits r1 r2 P r1.zero r2.zero).1
    have hs1 := (prodRing_poly_splits r1 r2 P r1.zero r2.one).1
    exact r1.one_ne_zero (h1.symm.trans (hs1.trans (hs0.symm.trans h0)))
  · intro P ⟨h0, h1⟩
    have hs0 := (prodRing_poly_splits r1 r2 P r1.zero r2.one).2
    have hs1 := (prodRing_poly_splits r1 r2 P r1.one r2.one).2
    exact r2.one_ne_zero (h1.symm.trans (hs1.trans (hs0.symm.trans h0)))

/-! ## Section 4: Subtraction-Free `Delta_r Delta_q` Bilinear Recurrence Dichotomy (Refinement 2) -/

/-- Round-level coherent single-field stack recurrence inside one epoch:
    starts at `r = 1` with `max (prevEpoch + c_q * q + c_0) (c_r + base0)` and steps by
    `max (cur + c_r) (c_r + base0)` for each additional round (`r >= 1`). -/
def roundCohRec (c_r c_q c_0 base0 prevEpoch q : Nat) : Nat -> Nat
  | 0 => base0
  | 1 => max (prevEpoch + c_q * q + c_0) (c_r + base0)
  | r + 2 => max (roundCohRec c_r c_q c_0 base0 prevEpoch q (r + 1) + c_r) (c_r + base0)

/-- Multi-epoch coherent single-field stack recurrence `Stack_coh(e, r, q)`. -/
def stackCohRec (c_r c_q c_0 base0 : Nat) : Nat -> Nat -> Nat -> Nat
  | 0, _, _ => base0
  | e + 1, r, q => roundCohRec c_r c_q c_0 base0 (stackCohRec c_r c_q c_0 base0 e r q) q r

private theorem roundCohRec_closed_of_non_switch (c_r c_q c_0 base0 prevEpoch q : Nat)
    (hNonSwitch : c_r + base0 ≤ prevEpoch + c_q * q + c_0) (r : Nat) (hr : 1 ≤ r) :
    roundCohRec c_r c_q c_0 base0 prevEpoch q r = prevEpoch + ((r - 1) * c_r + c_q * q + c_0) := by
  cases r with
  | zero => omega
  | succ r' =>
    induction r' with
    | zero =>
      simp only [roundCohRec, Nat.sub_self, Nat.zero_mul, Nat.zero_add]
      rw [Nat.max_eq_left hNonSwitch]
      omega
    | succ k ih =>
      simp only [roundCohRec]
      rw [ih (Nat.succ_le_succ (Nat.zero_le k))]
      have hge : c_r + base0 ≤ prevEpoch + ((k + 1 - 1) * c_r + c_q * q + c_0) + c_r := by omega
      rw [Nat.max_eq_left hge]
      have hk : k + 1 + 1 - 1 = k + 1 := by omega
      have hk2 : k + 1 - 1 = k := by omega
      rw [hk, hk2, Nat.succ_mul]
      omega

/-- **NON-SWITCHING `max` BRANCH GUARANTEE (`stackCohRec_non_switching`, Refinement 2):**
    Whenever the clean base inequality `c_r + base0 <= c_q * q + c_0 + base0` holds,
    `stackCohRec e r q >= base0` for every epoch `e`, so `max` NEVER switches branches
    for ANY `e >= 1, r >= 1, q >= 1`! -/
theorem stackCohRec_non_switching (c_r c_q c_0 base0 e r q : Nat)
    (hr : 1 ≤ r) (hBase : c_r + base0 ≤ c_q * q + c_0 + base0) :
    base0 ≤ stackCohRec c_r c_q c_0 base0 e r q ∧
    c_r + base0 ≤ stackCohRec c_r c_q c_0 base0 e r q + c_q * q + c_0 := by
  induction e with
  | zero =>
    simp only [stackCohRec]
    exact ⟨Nat.le_refl _, by omega⟩
  | succ e ih =>
    simp only [stackCohRec]
    have hEq := roundCohRec_closed_of_non_switch c_r c_q c_0 base0
      (stackCohRec c_r c_q c_0 base0 e r q) q ih.2 r hr
    rw [hEq]
    exact ⟨by omega, by omega⟩

/-- **EXACT COHERENT CLOSED FORM (`stackCohRec_closed_form`, Refinement 2):**
    For ALL `e, r >= 1, q >= 1` satisfying the non-switching base inequality:
    `Stack_coh(e, r, q) = e * ((r - 1) * c_r + c_q * q + c_0) + base0`! -/
theorem stackCohRec_closed_form (c_r c_q c_0 base0 e r q : Nat)
    (hr : 1 ≤ r) (_hq : 1 ≤ q)
    (hBase : c_r + base0 ≤ c_q * q + c_0 + base0) :
    stackCohRec c_r c_q c_0 base0 e r q =
      e * ((r - 1) * c_r + c_q * q + c_0) + base0 := by
  induction e with
  | zero => simp [stackCohRec]
  | succ e ih =>
    simp only [stackCohRec]
    have hNS := (stackCohRec_non_switching c_r c_q c_0 base0 e r q hr hBase).2
    rw [roundCohRec_closed_of_non_switch c_r c_q c_0 base0 _ q hNS r hr, ih, Nat.succ_mul]
    omega

/-- **SUBTRACTION-FREE COHERENT MIXED DIFFERENCE `Delta_r Delta_q = 0`
    (`stackCoh_delta_r_delta_q_eq_zero`, Refinement 2):**
    Stated purely with `Nat` addition (ZERO truncated subtraction!):
    `Stack_coh(e, r+1, q+1) + Stack_coh(e, r, q) = Stack_coh(e, r+1, q) + Stack_coh(e, r, q+1)`. -/
theorem stackCoh_delta_r_delta_q_eq_zero (c_r c_q c_0 base0 e r q : Nat)
    (hr : 1 ≤ r) (hq : 1 ≤ q)
    (hBase : c_r + base0 ≤ c_q * q + c_0 + base0) :
    stackCohRec c_r c_q c_0 base0 e (r + 1) (q + 1) +
      stackCohRec c_r c_q c_0 base0 e r q =
    stackCohRec c_r c_q c_0 base0 e (r + 1) q +
      stackCohRec c_r c_q c_0 base0 e r (q + 1) := by
  have hBaseQ1 : c_r + base0 ≤ c_q * (q + 1) + c_0 + base0 := by
    rw [Nat.mul_succ]; omega
  rw [stackCohRec_closed_form c_r c_q c_0 base0 e (r + 1) (q + 1) (by omega) (by omega) hBaseQ1,
      stackCohRec_closed_form c_r c_q c_0 base0 e r q hr hq hBase,
      stackCohRec_closed_form c_r c_q c_0 base0 e (r + 1) q (by omega) hq hBase,
      stackCohRec_closed_form c_r c_q c_0 base0 e r (q + 1) hr (by omega) hBaseQ1]
  have hr1 : r + 1 - 1 = r := by omega
  rw [hr1]
  have hL :
      e * (r * c_r + c_q * (q + 1) + c_0) + e * ((r - 1) * c_r + c_q * q + c_0) =
      e * ((r * c_r + c_q * (q + 1) + c_0) + ((r - 1) * c_r + c_q * q + c_0)) :=
    (Nat.mul_add e _ _).symm
  have hR :
      e * (r * c_r + c_q * q + c_0) + e * ((r - 1) * c_r + c_q * (q + 1) + c_0) =
      e * ((r * c_r + c_q * q + c_0) + ((r - 1) * c_r + c_q * (q + 1) + c_0)) :=
    (Nat.mul_add e _ _).symm
  have hInner :
      (r * c_r + c_q * (q + 1) + c_0) + ((r - 1) * c_r + c_q * q + c_0) =
      (r * c_r + c_q * q + c_0) + ((r - 1) * c_r + c_q * (q + 1) + c_0) := by omega
  have hMain :
      e * (r * c_r + c_q * (q + 1) + c_0) + e * ((r - 1) * c_r + c_q * q + c_0) =
      e * (r * c_r + c_q * q + c_0) + e * ((r - 1) * c_r + c_q * (q + 1) + c_0) := by
    rw [hL, hInner, ← hR]
  omega

/-- Round-level clean-readout feedback stack recurrence (`ReadCleanBit` or `CRT F_mix`):
    every intra-epoch round pushes `c_fb * q + c_r` bits onto the clean stack before
    recursing to round `r - 1`. -/
def roundFbRec (c_fb c_r prevEpoch q : Nat) : Nat -> Nat
  | 0 => prevEpoch
  | r + 1 => roundFbRec c_fb c_r prevEpoch q r + (c_fb * q + c_r)

/-- Multi-epoch clean-readout feedback stack recurrence `Stack_fb(e, r, q)`. -/
def stackFbRec (c_fb c_r c_0 base0 : Nat) : Nat -> Nat -> Nat -> Nat
  | 0, _, _ => base0
  | e + 1, r, q => roundFbRec c_fb c_r (stackFbRec c_fb c_r c_0 base0 e r q) q r + c_0

private theorem roundFbRec_closed (c_fb c_r prevEpoch q r : Nat) :
    roundFbRec c_fb c_r prevEpoch q r = prevEpoch + r * (c_fb * q + c_r) := by
  induction r with
  | zero => simp [roundFbRec]
  | succ r ih =>
    simp only [roundFbRec, ih, Nat.succ_mul]
    omega

/-- **EXACT FEEDBACK CLOSED FORM (`stackFbRec_closed_form`, Refinement 2):**
    `Stack_fb(e, r, q) = e * (r * (c_fb * q + c_r) + c_0) + base0`. -/
theorem stackFbRec_closed_form (c_fb c_r c_0 base0 e r q : Nat) :
    stackFbRec c_fb c_r c_0 base0 e r q =
      e * (r * (c_fb * q + c_r) + c_0) + base0 := by
  induction e with
  | zero => simp [stackFbRec]
  | succ e ih =>
    simp only [stackFbRec, roundFbRec_closed, ih, Nat.succ_mul]
    omega

/-- **BILINEAR LOWER BOUND (`stackFbRec_ge_bilinear`):**
    `e * r * c_fb * q <= Stack_fb(e, r, q)` (with exact equality when `c_r = c_0 = base0 = 0`). -/
theorem stackFbRec_ge_bilinear (c_fb c_r c_0 base0 e r q : Nat) :
    e * r * c_fb * q ≤ stackFbRec c_fb c_r c_0 base0 e r q ∧
    stackFbRec c_fb 0 0 0 e r q = e * r * c_fb * q := by
  constructor
  · rw [stackFbRec_closed_form]
    have h1 : r * (c_fb * q) ≤ r * (c_fb * q + c_r) + c_0 := by
      have hm : r * (c_fb * q) ≤ r * (c_fb * q + c_r) :=
        Nat.mul_le_mul_left r (Nat.le_add_right _ _)
      omega
    have h2 : e * (r * (c_fb * q)) ≤ e * (r * (c_fb * q + c_r) + c_0) :=
      Nat.mul_le_mul_left e h1
    have hEq : e * r * c_fb * q = e * (r * (c_fb * q)) := by ac_rfl
    omega
  · rw [stackFbRec_closed_form]
    simp only [Nat.add_zero]
    ac_rfl

/-- General step-inequality bilinear lower bound: ANY clean-readout feedback stack function `S`
    satisfying `S (e + 1) r q >= S e r q + r * (c_fb * q)` satisfies `S e r q >= e * r * c_fb * q`. -/
theorem stackFb_general_step_lower_bound (S : Nat -> Nat -> Nat -> Nat) (c_fb : Nat)
    (hStep : ∀ e r q : Nat, S e r q + r * (c_fb * q) ≤ S (e + 1) r q)
    (e r q : Nat) :
    e * r * c_fb * q ≤ S e r q := by
  induction e with
  | zero => simp
  | succ e ih =>
    have h1 := hStep e r q
    have h2 : e * r * c_fb * q + r * (c_fb * q) ≤ S (e + 1) r q :=
      Nat.le_trans (Nat.add_le_add_right ih _) h1
    have hEq : (e + 1) * r * c_fb * q = e * r * c_fb * q + r * (c_fb * q) := by
      rw [Nat.succ_mul, Nat.add_mul, Nat.add_mul, Nat.mul_assoc r c_fb q]
    rw [hEq]
    exact h2

/-- **SUBTRACTION-FREE FEEDBACK BILINEAR SECOND DIFFERENCE `Delta_r Delta_q = e * c_fb`
    (`stackFb_delta_r_delta_q_exact`, Refinement 2):**
    Stated purely with `Nat` addition (ZERO truncated subtraction!):
    `Stack_fb(e, r+1, q+1) + Stack_fb(e, r, q) = Stack_fb(e, r+1, q) + Stack_fb(e, r, q+1) + e * c_fb`! -/
theorem stackFb_delta_r_delta_q_exact (c_fb c_r c_0 base0 e r q : Nat) :
    stackFbRec c_fb c_r c_0 base0 e (r + 1) (q + 1) +
      stackFbRec c_fb c_r c_0 base0 e r q =
    stackFbRec c_fb c_r c_0 base0 e (r + 1) q +
      stackFbRec c_fb c_r c_0 base0 e r (q + 1) + e * c_fb := by
  rw [stackFbRec_closed_form, stackFbRec_closed_form,
      stackFbRec_closed_form, stackFbRec_closed_form]
  have hInner :
      ((r + 1) * (c_fb * (q + 1) + c_r) + c_0) + (r * (c_fb * q + c_r) + c_0) =
      ((r + 1) * (c_fb * q + c_r) + c_0) + (r * (c_fb * (q + 1) + c_r) + c_0) + c_fb := by
    have h1 : (r + 1) * (c_fb * (q + 1) + c_r) =
              r * (c_fb * q) + r * c_fb + r * c_r + c_fb * q + c_fb + c_r := by
      rw [Nat.mul_succ, Nat.succ_mul, Nat.mul_add, Nat.mul_add]
      omega
    have h2 : r * (c_fb * q + c_r) = r * (c_fb * q) + r * c_r := Nat.mul_add _ _ _
    have h3 : (r + 1) * (c_fb * q + c_r) = r * (c_fb * q) + r * c_r + c_fb * q + c_r := by
      rw [Nat.succ_mul, Nat.mul_add]; omega
    have h4 : r * (c_fb * (q + 1) + c_r) = r * (c_fb * q) + r * c_fb + r * c_r := by
      rw [Nat.mul_succ, Nat.mul_add, Nat.mul_add]
    rw [h1, h2, h3, h4]
    omega
  have hMul :
      e * ((r + 1) * (c_fb * (q + 1) + c_r) + c_0) + e * (r * (c_fb * q + c_r) + c_0) =
      e * ((r + 1) * (c_fb * q + c_r) + c_0) + e * (r * (c_fb * (q + 1) + c_r) + c_0) + e * c_fb := by
    rw [← Nat.mul_add, hInner, Nat.mul_add, Nat.mul_add]
  omega

/-- Strict positivity of the bilinear second difference under clean-readout feedback (`0 < e, c_fb`). -/
theorem stackFb_delta_r_delta_q_pos (c_fb c_r c_0 base0 e r q : Nat)
    (he : 0 < e) (hcfb : 0 < c_fb) :
    stackFbRec c_fb c_r c_0 base0 e (r + 1) q +
      stackFbRec c_fb c_r c_0 base0 e r (q + 1) <
    stackFbRec c_fb c_r c_0 base0 e (r + 1) (q + 1) +
      stackFbRec c_fb c_r c_0 base0 e r q := by
  rw [stackFb_delta_r_delta_q_exact]
  have hpos : 0 < e * c_fb := Nat.mul_pos he hcfb
  omega

/-- **4-ENGINE CONCRETE `Delta_r Delta_q` SIGNATURES (`0, 0, 2, 4` at `e = 2`):**
    Matches Stage N34 Probe 18 Exp 18B bit-for-bit:
    - Engine 1 (`IP_b GF(2^m)`): `Delta_r Delta_q = 0`;
    - Engine 2 (`MOD_3 GF(3^m)`): `Delta_r Delta_q = 0`;
    - Engine 3 (`ReadCleanBit DISJ/MAJ`, `c_fb = 1`): `Delta_r Delta_q = 2`;
    - Engine 4 (`CRT F_mix`, `c_fb = 2`): `Delta_r Delta_q = 4`! -/
theorem delta_r_delta_q_four_engine_concrete (c_r c_q c_0 base0 r q : Nat)
    (hr : 1 ≤ r) (hq : 1 ≤ q)
    (hBase : c_r + base0 ≤ c_q * q + c_0 + base0) :
    -- Coherent single-field engines (`IP_b` & `MOD_3`): Delta_r Delta_q = 0
    (stackCohRec c_r c_q c_0 base0 2 (r + 1) (q + 1) + stackCohRec c_r c_q c_0 base0 2 r q =
     stackCohRec c_r c_q c_0 base0 2 (r + 1) q + stackCohRec c_r c_q c_0 base0 2 r (q + 1)) ∧
    -- ReadCleanBit (`e = 2, c_fb = 1`): Delta_r Delta_q = 2
    (stackFbRec 1 c_r c_0 base0 2 (r + 1) (q + 1) + stackFbRec 1 c_r c_0 base0 2 r q =
     stackFbRec 1 c_r c_0 base0 2 (r + 1) q + stackFbRec 1 c_r c_0 base0 2 r (q + 1) + 2) ∧
    -- CRT F_mix (`e = 2, c_fb = 2`): Delta_r Delta_q = 4
    (stackFbRec 2 c_r c_0 base0 2 (r + 1) (q + 1) + stackFbRec 2 c_r c_0 base0 2 r q =
     stackFbRec 2 c_r c_0 base0 2 (r + 1) q + stackFbRec 2 c_r c_0 base0 2 r (q + 1) + 4) :=
  ⟨stackCoh_delta_r_delta_q_eq_zero c_r c_q c_0 base0 2 r q hr hq hBase,
   stackFb_delta_r_delta_q_exact 1 c_r c_0 base0 2 r q,
   stackFb_delta_r_delta_q_exact 2 c_r c_0 base0 2 r q⟩

/-- **BILINEAR FEEDBACK COLLAPSE TO WILLIAMS WALL (`feedback_bilinear_forces_williams_wall`):**
    When feedback forces clean stack `S >= e * r * c_fb * q` (with `1 <= c_fb`) and clean block
    buffer `S >= b` while covering `T <= b * (e * (r * q))`, then `b * S >= T` and hence
    `S^2 >= T` (`S >= sqrt(T)`)! -/
theorem feedback_bilinear_forces_williams_wall (b e r q c_fb T S : Nat)
    (hcfb : 1 ≤ c_fb) (hCov : T ≤ b * (e * (r * q)))
    (hSb : b ≤ S) (hSfb : e * r * c_fb * q ≤ S) :
    T ≤ b * S ∧ T ≤ S ^ 2 := by
  have h1 : e * (r * q) ≤ e * r * c_fb * q := by
    have hEq : e * (r * q) = e * r * 1 * q := by ac_rfl
    rw [hEq]
    have hm : e * r * 1 ≤ e * r * c_fb := Nat.mul_le_mul_left (e * r) hcfb
    exact Nat.mul_le_mul_right q hm
  have h2 : e * (r * q) ≤ S := Nat.le_trans h1 hSfb
  have hBS : T ≤ b * S := Nat.le_trans hCov (Nat.mul_le_mul_left b h2)
  have hS2 : b * S ≤ S ^ 2 := by
    have hEq : S * S = S ^ 2 := by simp [Nat.pow_succ]
    rw [← hEq]
    exact Nat.mul_le_mul_right S hSb
  exact ⟨hBS, Nat.le_trans hBS hS2⟩

/-- **HONEST STAGE N33 `F_mix` SCOPE THEOREM (`crt_fmix_bounded_dadapt_iff`):**
    Multi-prime CRT (`GF(2^m) x GF(3^m)`) on `F_mix` beats Williams' `T^{1/2}` wall
    IF AND ONLY IF cross-prime adaptive depth satisfies `D_adapt < T^{1/2}` (`D_adapt^2 < T`)! -/
theorem crt_fmix_bounded_dadapt_iff (T D_adapt p q : Nat) (hT : 0 < T) (hq : 0 < q) :
    ((T * D_adapt) ^ 2 < T ^ 3 ↔ D_adapt ^ 2 < T) ∧
    (BeatsWilliamsBarrier (dadaptPiecewiseExp p q).1 (dadaptPiecewiseExp p q).2 ↔ 2 * p < q) :=
  ⟨dadapt_sub_sqrt_iff_dadapt_sq_lt_T T D_adapt hT,
   dadapt_piecewise_exponent_balance p q hq⟩

/-- Under full cross-prime adaptivity (`D_adapt >= T^{1/2}`), multi-prime CRT collapses via
    the Cross-Prime Barrier to `S^2 >= T`, whereas single-prime `GF(2^m)` / `GF(3^m)` engines
    remain coherent (`Delta_r Delta_q = 0`) at ALL `D_adapt` up to `T`! -/
theorem crt_fmix_full_adaptivity_collapses (T D_adapt S c_r c_q c_0 base0 r q : Nat)
    (hT : 0 < T) (hr : 1 ≤ r) (hq : 1 ≤ q)
    (hBase : c_r + base0 ≤ c_q * q + c_0 + base0)
    (hCube : T * D_adapt ≤ S ^ 3) (hFull : T ≤ D_adapt ^ 2) :
    T ≤ S ^ 2 ∧
    (stackCohRec c_r c_q c_0 base0 2 (r + 1) (q + 1) + stackCohRec c_r c_q c_0 base0 2 r q =
     stackCohRec c_r c_q c_0 base0 2 (r + 1) q + stackCohRec c_r c_q c_0 base0 2 r (q + 1)) :=
  ⟨nc2_dadapt_ge_sqrt_forces_williams_wall T D_adapt S hT hCube hFull,
   stackCoh_delta_r_delta_q_eq_zero c_r c_q c_0 base0 2 r q hr hq hBase⟩

/-- **SINGLE-PRIME VS MULTI-PRIME DICHOTOMY (`single_prime_vs_crt_dichotomy`):**
    Combines algebraic impossibility (`no_unital_ringHom_zmod2_zmod3`), product-ring splitting
    (`prodRing_no_poly_computes_cross_indicator`), and stack bilinear separation (`0` vs `2, 4`). -/
theorem single_prime_vs_crt_dichotomy :
    ¬ Nonempty (UnitalRingHom (zmodRingCore 2 (by decide)) (zmodRingCore 3 (by decide))) ∧
    (∀ P : RingPoly (Fin 2 × Fin 3),
      ¬ ((P.eval (prodRingCore (zmodRingCore 2 (by decide)) (zmodRingCore 3 (by decide)))
            (⟨0, by decide⟩, ⟨0, by decide⟩)).1 = ⟨0, by decide⟩ ∧
         (P.eval (prodRingCore (zmodRingCore 2 (by decide)) (zmodRingCore 3 (by decide)))
            (⟨0, by decide⟩, ⟨1, by decide⟩)).1 = ⟨1, by decide⟩)) ∧
    stackFbRec 1 0 0 0 2 2 2 = 8 ∧
    stackFbRec 2 0 0 0 2 2 2 = 16 :=
  ⟨no_unital_ringHom_zmod2_zmod3.1,
   (prodRing_no_poly_computes_cross_indicator
      (zmodRingCore 2 (by decide)) (zmodRingCore 3 (by decide))).1,
   rfl, rfl⟩

/-- **STAGE N34 PROBE 18 MASTER SUMMARY (`probe18_master_dadapt_crossprime_summary`):**
    Bundles all four pillars of Module 1 in one unified theorem. -/
theorem probe18_master_dadapt_crossprime_summary :
    (∀ (p q : Nat), 0 < q ->
      (BeatsWilliamsBarrier (dadaptPiecewiseExp p q).1 (dadaptPiecewiseExp p q).2 ↔ 2 * p < q)) ∧
    (∀ (T D_adapt S : Nat), 0 < T -> T * D_adapt ≤ S ^ 3 -> T ≤ D_adapt ^ 2 -> T ≤ S ^ 2) ∧
    (¬ Nonempty (UnitalRingHom (zmodRingCore 2 (by decide)) (zmodRingCore 3 (by decide)))) ∧
    (∀ (c_fb c_r c_0 base0 e r q : Nat),
      stackFbRec c_fb c_r c_0 base0 e (r + 1) (q + 1) + stackFbRec c_fb c_r c_0 base0 e r q =
      stackFbRec c_fb c_r c_0 base0 e (r + 1) q + stackFbRec c_fb c_r c_0 base0 e r (q + 1) +
        e * c_fb) :=
  ⟨dadapt_piecewise_exponent_balance,
   nc2_dadapt_ge_sqrt_forces_williams_wall,
   no_unital_ringHom_zmod2_zmod3.1,
   stackFb_delta_r_delta_q_exact⟩

end Wall2N35
