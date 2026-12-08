/-!
  Wall2Part2/CatalyticAmplification.lean

  Zero-Mathlib Lean 4.35.0 formalization for Stage N16 (Wall 2 Part 2):
  1. Shared-Catalyst h-Level Block-Telescoping Soundness (with non-vacuous concrete DAG witness).
  2. Catalytic Product Amplification Exponent Law (cleared Nat denominators, exact iff boundary,
     Williams/Cook-Mertz hyperbola invariance, and concrete amplification witnesses).
  3. Pure-State Universal Quantum Catalysis Triviality Lemma (algebraic linearity over Int modules).
-/

namespace Wall2Part2

/-! ==========================================================================
    SECTION 1: SHARED-CATALYST h-LEVEL BLOCK-TELESCOPING SOUNDNESS
    ========================================================================== -/

/-- An interactive catalytic block program over an arbitrary catalyst state type `Cat`.
    A node may mutate the shared catalyst (`pre`), invoke a catalytic predecessor oracle
    on node `u` passing the mutated catalyst, branch on the returned bit, and finally
    return `(outputBit, restoredCatalyst)`. -/
inductive CatProg (Cat : Type) where
  | done (res : Cat → Bool × Cat) : CatProg Cat
  | query (u : Nat) (pre : Cat → Cat) (cont : Bool → CatProg Cat) : CatProg Cat

/-- Execute a catalytic block program against an oracle for predecessor blocks,
    threading a SINGLE shared catalyst `tau` sequentially through all mutations
    and recursive predecessor calls. -/
def runProg {Cat : Type} (oracle : Nat → Cat → Bool × Cat) : CatProg Cat → Cat → Bool × Cat
  | .done res, tau => res tau
  | .query u pre cont, tau =>
    let res := oracle u (pre tau)
    runProg oracle (cont res.1) res.2

/-- Ideal catalytic oracle returning the ground-truth bit while preserving any dirty catalyst. -/
def pureOracle {Cat : Type} (truth : Nat → Bool) : Nat → Cat → Bool × Cat :=
  fun u tau => (truth u, tau)

/-- Strict DAG depth discipline: every predecessor `u` queried by the program
    has strictly smaller level than `d`. -/
def ProgRespectsDepth {Cat : Type} (d : Nat) (level : Nat → Nat) : CatProg Cat → Prop
  | .done _ => True
  | .query u _ cont => level u < d ∧ ∀ b : Bool, ProgRespectsDepth d level (cont b)

/-- Congruence of `runProg`: if two oracles agree on every node strictly below level `d`
    for every catalyst state, they produce identical results on any depth-respecting program. -/
theorem runProg_congr {Cat : Type} (d : Nat) (level : Nat → Nat)
    (o1 o2 : Nat → Cat → Bool × Cat)
    (h_eq : ∀ u, level u < d → ∀ tau, o1 u tau = o2 u tau) :
    ∀ (p : CatProg Cat), ProgRespectsDepth d level p → ∀ tau,
      runProg o1 p tau = runProg o2 p tau
  | .done _, _, _ => rfl
  | .query u pre cont, ⟨h_lt, h_cont⟩, tau => by
    simp only [runProg]
    rw [h_eq u h_lt (pre tau)]
    exact runProg_congr d level o1 o2 h_eq (cont (o2 u (pre tau)).1) (h_cont _) (o2 u (pre tau)).2

/-- An abstract leveled catalytic DAG.
    Each node `v` has a depth `level v`, a ground-truth output bit `truth v`, and a
    catalytic block evaluator `prog v` that only queries predecessors of strictly lower
    level and is locally sound + catalyst-restoring given an ideal catalytic oracle. -/
structure CatalyticDAG (Cat : Type) where
  level : Nat → Nat
  truth : Nat → Bool
  prog : Nat → CatProg Cat
  respects_depth : ∀ v, ProgRespectsDepth (level v) level (prog v)
  block_sound : ∀ v tau, runProg (pureOracle truth) (prog v) tau = (truth v, tau)

/-- Recursive shared-catalyst evaluator with recursion depth bound `h`.
    One single top-level catalyst `tau` is threaded across all `h` levels without copying. -/
def evalDAG {Cat : Type} (G : CatalyticDAG Cat) : Nat → Nat → Cat → Bool × Cat
  | 0, v, tau => runProg (fun _ t => (false, t)) (G.prog v) tau
  | h + 1, v, tau => runProg (evalDAG G h) (G.prog v) tau

/-- Main Inductive Soundness & Exact Restoration Theorem for Shared-Catalyst
    h-Level Block-Telescoping.
    By induction on depth `h`, sharing ONE dirty catalyst `tau` across all `h` levels
    computes the exact ground-truth output bit AND restores `tau` bit-for-bit. -/
theorem evalDAG_sound_and_restore {Cat : Type} (G : CatalyticDAG Cat) :
    ∀ (h v : Nat), G.level v ≤ h → ∀ tau : Cat,
      evalDAG G h v tau = (G.truth v, tau)
  | 0, v, hv, tau => by
    have h_eq : ∀ u, G.level u < G.level v → ∀ t : Cat,
        (false, t) = pureOracle G.truth u t := by
      intro u hu
      omega
    calc
      evalDAG G 0 v tau
          = runProg (fun _ t => (false, t)) (G.prog v) tau := rfl
      _ = runProg (pureOracle G.truth) (G.prog v) tau :=
            runProg_congr (G.level v) G.level _ _ h_eq (G.prog v) (G.respects_depth v) tau
      _ = (G.truth v, tau) := G.block_sound v tau
  | h + 1, v, hv, tau => by
    have h_eq : ∀ u, G.level u < G.level v → ∀ t : Cat,
        evalDAG G h u t = pureOracle G.truth u t := by
      intro u hu t
      have hu_le : G.level u ≤ h := by omega
      exact evalDAG_sound_and_restore G h u hu_le t
    calc
      evalDAG G (h + 1) v tau
          = runProg (evalDAG G h) (G.prog v) tau := rfl
      _ = runProg (pureOracle G.truth) (G.prog v) tau :=
            runProg_congr (G.level v) G.level _ _ h_eq (G.prog v) (G.respects_depth v) tau
      _ = (G.truth v, tau) := G.block_sound v tau

/-- Exact ground-truth output corollary. -/
theorem evalDAG_exact_output {Cat : Type} (G : CatalyticDAG Cat)
    (h v : Nat) (hv : G.level v ≤ h) (tau : Cat) :
    (evalDAG G h v tau).1 = G.truth v := by
  rw [evalDAG_sound_and_restore G h v hv tau]

/-- Exact bit-for-bit catalyst restoration corollary (`restore_exact`). -/
theorem evalDAG_restore_exact {Cat : Type} (G : CatalyticDAG Cat)
    (h v : Nat) (hv : G.level v ≤ h) (tau : Cat) :
    (evalDAG G h v tau).2 = tau := by
  rw [evalDAG_sound_and_restore G h v hv tau]

/-! Concrete Non-Vacuous Depth-3 Witness Instance -/

/-- Helper catalytic binary gate program on dirty catalyst `Bool × Nat`:
    1. Mutates catalyst `(c, m) ↦ (!c, m + 5)` before querying `u1`.
    2. Mutates catalyst `(c1, m1) ↦ (xor c1 b1, m1 + 11)` before querying `u2`.
    3. Computes `op b1 b2` and uncomputes both mutations back to `(c, m)`. -/
def catBinGate (u1 u2 : Nat) (op : Bool → Bool → Bool) : CatProg (Bool × Nat) :=
  .query u1 (fun s => (!s.1, s.2 + 5)) fun b1 =>
    .query u2 (fun s => (xor s.1 b1, s.2 + 11)) fun b2 =>
      .done (fun s => (op b1 b2, (xor (!s.1) b1, s.2 - 16)))

/-- Helper catalytic leaf program that touches and restores the catalyst. -/
def catLeaf (b : Bool) : CatProg (Bool × Nat) :=
  .done (fun s => (b, (!!s.1, (s.2 + 3) - 3)))

theorem catBinGate_pre_mutates (s : Bool × Nat) :
    (!s.1, s.2 + 5) ≠ s := by
  intro h
  have h2 : s.2 + 5 = s.2 := congrArg Prod.snd h
  omega

theorem catBinGate_sound (truth : Nat → Bool) (u1 u2 : Nat) (op : Bool → Bool → Bool)
    (tau : Bool × Nat) :
    runProg (pureOracle truth) (catBinGate u1 u2 op) tau =
      (op (truth u1) (truth u2), tau) := by
  rcases tau with ⟨c, m⟩
  simp only [catBinGate, runProg, pureOracle]
  have hb : xor (!(xor (!c) (truth u1))) (truth u1) = c := by
    cases c <;> cases truth u1 <;> rfl
  have hm : m + 5 + 11 - 16 = m := by omega
  rw [hb, hm]

/-- Concrete depth-3 DAG over 6 nodes:
    - Level 0: node 0 (`true`), node 1 (`false`)
    - Level 1: node 2 (`xor 0 1 = true`), node 3 (`and 0 1 = false`)
    - Level 2: node 4 (`or 2 3 = true`)
    - Level 3: node 5 (`xor 4 3 = true`) -/
def witnessLevel : Nat → Nat
  | 0 => 0
  | 1 => 0
  | 2 => 1
  | 3 => 1
  | 4 => 2
  | 5 => 3
  | _ => 0

def witnessTruth : Nat → Bool
  | 0 => true
  | 1 => false
  | 2 => true
  | 3 => false
  | 4 => true
  | 5 => true
  | _ => false

def witnessProg : Nat → CatProg (Bool × Nat)
  | 0 => catLeaf true
  | 1 => catLeaf false
  | 2 => catBinGate 0 1 xor
  | 3 => catBinGate 0 1 and
  | 4 => catBinGate 2 3 or
  | 5 => catBinGate 4 3 xor
  | _ => catLeaf false

def witnessDAG : CatalyticDAG (Bool × Nat) where
  level := witnessLevel
  truth := witnessTruth
  prog := witnessProg
  respects_depth := by
    intro v
    match v with
    | 0 => trivial
    | 1 => trivial
    | 2 => exact ⟨by decide, fun _ => ⟨by decide, fun _ => trivial⟩⟩
    | 3 => exact ⟨by decide, fun _ => ⟨by decide, fun _ => trivial⟩⟩
    | 4 => exact ⟨by decide, fun _ => ⟨by decide, fun _ => trivial⟩⟩
    | 5 => exact ⟨by decide, fun _ => ⟨by decide, fun _ => trivial⟩⟩
    | n + 6 => trivial
  block_sound := by
    intro v tau
    match v with
    | 0 =>
      rcases tau with ⟨c, m⟩
      simp only [witnessProg, witnessTruth, catLeaf, runProg]
      cases c <;> simp
    | 1 =>
      rcases tau with ⟨c, m⟩
      simp only [witnessProg, witnessTruth, catLeaf, runProg]
      cases c <;> simp
    | 2 => exact catBinGate_sound witnessTruth 0 1 xor tau
    | 3 => exact catBinGate_sound witnessTruth 0 1 and tau
    | 4 => exact catBinGate_sound witnessTruth 2 3 or tau
    | 5 => exact catBinGate_sound witnessTruth 4 3 xor tau
    | n + 6 =>
      rcases tau with ⟨c, m⟩
      simp only [witnessProg, witnessTruth, catLeaf, runProg]
      cases c <;> simp

/-- Non-vacuous depth-3 witness certification: for EVERY dirty catalyst `tau`,
    the recursive evaluator produces `(true, tau)`. -/
theorem witnessDAG_root_exact (tau : Bool × Nat) :
    evalDAG witnessDAG 3 5 tau = (true, tau) :=
  evalDAG_sound_and_restore witnessDAG 3 5 (Nat.le_refl 3) tau


/-! ==========================================================================
    SECTION 2: CATALYTIC PRODUCT AMPLIFICATION EXPONENT LAW
    ========================================================================== -/

/-- Main Catalytic Product Amplification Theorem (cleared integer denominators).
    A catalytic simulator with free-space exponent `a/d` and catalytic-space exponent `c/d`
    balancing `(T / B) * B^{a/d} = B^{c/d}` sets `B = T^{d / D_opt}` with `D_opt = d - a + c`.
    Whenever `c >= a` and `a + c < d`, the block scale is legal (`B <= T`, i.e., `D_opt >= d`),
    ordinary space is strictly sub-square-root (`2 * c < D_opt`, i.e., `c / (d - a + c) < 1/2`),
    and free-space exponent is strictly below `1/2` (`2 * a < d`). -/
theorem catalytic_product_amplification_law (d a c : Nat)
    (_hd : 0 < d) (hca : a ≤ c) (hsum : a + c < d) :
    let D_opt := d - a + c
    d ≤ D_opt ∧ 2 * c < D_opt ∧ 2 * a < d := by
  dsimp only
  omega

/-- Legal-block sub-square-root achievability predicate (cleared denominators):
    There exists a rational block exponent `beta = p / q` with `0 <= beta <= 1` (`q > 0, p <= q`)
    such that BOTH the outer-recursion space exponent `1 - beta + beta*(a/d)` and the
    catalytic-tape exponent `beta*(c/d)` are strictly below `1/2`. -/
def SubSqrtAchievable (d a c : Nat) : Prop :=
  ∃ p q : Nat, 0 < q ∧ p ≤ q ∧
    2 * ((q - p) * d + p * a) < q * d ∧
    2 * (p * c) < q * d

/-- Necessity and Sufficiency of BOTH `a < 1/2` AND `a + c < 1`:
    Sub-square-root ordinary space with a legal block size `B <= T` is achievable
    IF AND ONLY IF `2 * a < d` AND `a + c < d`. -/
theorem catalytic_amplification_iff (d a c : Nat) (hd : 0 < d) :
    SubSqrtAchievable d a c ↔ (2 * a < d ∧ a + c < d) := by
  constructor
  · rintro ⟨p, q, hq, hpq, h_outer, h_cat⟩
    have ha_lt_d : a < d := by
      rcases Nat.lt_or_ge a d with hlt | hda
      · exact hlt
      · have h1 : q * d ≤ (q - p) * d + p * a := by
          calc
            q * d = (q - p) * d + p * d := by
              rw [← Nat.add_mul, Nat.sub_add_cancel hpq]
            _ ≤ (q - p) * d + p * a := Nat.add_le_add_left (Nat.mul_le_mul_left p hda) _
        omega
    have h2a : 2 * a < d := by
      have h_le : q * a ≤ (q - p) * d + p * a := by
        calc
          q * a = (q - p) * a + p * a := by
            rw [← Nat.add_mul, Nat.sub_add_cancel hpq]
          _ ≤ (q - p) * d + p * a :=
            Nat.add_le_add_right (Nat.mul_le_mul_left (q - p) (Nat.le_of_lt ha_lt_d)) _
      have h_mul : q * (2 * a) < q * d := by
        calc
          q * (2 * a) = 2 * (q * a) := by
            rw [Nat.mul_left_comm]
          _ ≤ 2 * ((q - p) * d + p * a) := Nat.mul_le_mul_left 2 h_le
          _ < q * d := h_outer
      exact Nat.lt_of_mul_lt_mul_left h_mul
    have hsum : a + c < d := by
      rcases Nat.lt_or_ge (a + c) d with hlt | h_ge
      · exact hlt
      · have h_le : d - a ≤ c := by omega
        have h_p : p * (d - a) ≤ p * c := Nat.mul_le_mul_left p h_le
        have h_id : (q - p) * d + p * a + p * (d - a) = q * d := by
          calc
            (q - p) * d + p * a + p * (d - a)
                = (q - p) * d + (p * a + p * (d - a)) := Nat.add_assoc _ _ _
            _ = (q - p) * d + p * (a + (d - a)) := by rw [← Nat.mul_add]
            _ = (q - p) * d + p * d := by rw [Nat.add_sub_of_le (Nat.le_of_lt ha_lt_d)]
            _ = ((q - p) + p) * d := by rw [← Nat.add_mul]
            _ = q * d := by rw [Nat.sub_add_cancel hpq]
        omega
    exact ⟨h2a, hsum⟩
  · rintro ⟨h2a, hsum⟩
    by_cases hca : a ≤ c
    · refine ⟨d, d - a + c, by omega, by omega, ?_, ?_⟩
      · have h_sub : (d - a + c) - d = c - a := by omega
        rw [h_sub]
        have h_eq : (c - a) * d + d * a = d * c := by
          calc
            (c - a) * d + d * a = (c - a) * d + a * d := by rw [Nat.mul_comm d a]
            _ = ((c - a) + a) * d := by rw [← Nat.add_mul]
            _ = c * d := by rw [Nat.sub_add_cancel hca]
            _ = d * c := Nat.mul_comm c d
        rw [h_eq]
        have h2c : 2 * c < d - a + c := by omega
        calc
          2 * (d * c) = d * (2 * c) := by rw [Nat.mul_left_comm]
          _ < d * (d - a + c) := Nat.mul_lt_mul_of_pos_left h2c hd
          _ = (d - a + c) * d := Nat.mul_comm _ _
      · have h2c : 2 * c < d - a + c := by omega
        calc
          2 * (d * c) = d * (2 * c) := by rw [Nat.mul_left_comm]
          _ < d * (d - a + c) := Nat.mul_lt_mul_of_pos_left h2c hd
          _ = (d - a + c) * d := Nat.mul_comm _ _
    · -- Direct B = T regime (p = 1, q = 1) beats 1/2 since c < a < d/2
      refine ⟨1, 1, by omega, by omega, ?_, ?_⟩
      · simp only [Nat.sub_self, Nat.zero_mul, Nat.zero_add, Nat.one_mul]
        exact h2a
      · simp only [Nat.one_mul]
        omega

/-- Direct `B = T` regime: when `c < a` and `2 * a < d`, choosing `B = T` (`p = 1, q = 1`)
    strictly beats `1/2` with ordinary space exponent `a / d < 1/2`. -/
theorem direct_regime_beats_half (d a c : Nat) (hca : c < a) (h2a : 2 * a < d) :
    SubSqrtAchievable d a c := by
  refine ⟨1, 1, by omega, by omega, ?_, ?_⟩
  · simp only [Nat.sub_self, Nat.zero_mul, Nat.zero_add, Nat.one_mul]
    exact h2a
  · simp only [Nat.one_mul]
    omega

/-- Failure of `a + c < d` alone when `c < a` and `2 * a >= d`:
    NO legal block size `B <= T` can beat `1/2`. -/
theorem legal_block_cannot_beat_half_when_a_ge_half (d a c : Nat)
    (hd : 0 < d) (h2a : d ≤ 2 * a) :
    ¬ SubSqrtAchievable d a c := by
  intro h
  have ⟨h2a_lt, _⟩ := (catalytic_amplification_iff d a c hd).mp h
  omega

/-- Concrete counterexample showing `a + c < d` is NOT sufficient without `2 * a < d`:
    `a = 6/10, c = 2/10` has `a + c = 8/10 < 1`, yet `¬ SubSqrtAchievable 10 6 2`. -/
theorem witness_a6_c2_blocked :
    6 + 2 < 10 ∧ 2 < 6 ∧ ¬ SubSqrtAchievable 10 6 2 :=
  ⟨by decide, by decide, legal_block_cannot_beat_half_when_a_ge_half 10 6 2 (by decide) (by decide)⟩

/-- Williams / Cook-Mertz Hyperbola Invariance:
    On the hyperbola `a + c = d` with `c >= a`, the optimal exponent is locked
    identically at `1/2` (`2 * c = d - a + c`) for every `c`. -/
theorem williams_hyperbola_invariance (d a c : Nat) (hsum : a + c = d) (hca : a ≤ c) :
    2 * c = d - a + c := by
  omega

/-- Concrete Witness 1: `(a = 1/4, c = 5/8)` i.e. `d = 8, a = 2, c = 5`.
    Total space at scale `B` is `5/8 > 1/2` (worse than Williams!), yet amplification
    achieves `D_opt = 11 >= 8` and ordinary space exponent `5/11 < 1/2`. -/
theorem witness_quarter_five_eighths :
    let d := 8
    let a := 2
    let c := 5
    let D_opt := d - a + c
    2 * c > d ∧ D_opt = 11 ∧ d ≤ D_opt ∧ 2 * c < D_opt ∧ SubSqrtAchievable d a c := by
  refine ⟨by decide, rfl, by decide, by decide, ?_⟩
  exact (catalytic_amplification_iff 8 2 5 (by decide)).mpr ⟨by decide, by decide⟩

/-- Concrete Witness 2: `(a = 0, c = 9/10)` i.e. `d = 10, a = 0, c = 9`.
    Amplifies `9/10` catalytic space down to `9/19 < 1/2` ordinary space. -/
theorem witness_zero_nine_tenths :
    let d := 10
    let a := 0
    let c := 9
    let D_opt := d - a + c
    2 * c > d ∧ D_opt = 19 ∧ d ≤ D_opt ∧ 2 * c < D_opt ∧ SubSqrtAchievable d a c := by
  refine ⟨by decide, rfl, by decide, by decide, ?_⟩
  exact (catalytic_amplification_iff 10 0 9 (by decide)).mpr ⟨by decide, by decide⟩


/-! ==========================================================================
    SECTION 3: PURE-STATE UNIVERSAL QUANTUM CATALYSIS TRIVIALITY LEMMA
    ========================================================================== -/

/-- Tensor product of `u ∈ Z^m` and `w ∈ Z^n`, represented as `Fin m → Fin n → Int`. -/
def tensorProd {m n : Nat} (u : Fin m → Int) (w : Fin n → Int) : Fin m → Fin n → Int :=
  fun i j => u i * w j

/-- Standard basis vector `e_idx ∈ Z^k`. -/
def stdBasis {k : Nat} (idx : Fin k) : Fin k → Int :=
  fun i => if i = idx then 1 else 0

/-- Vector addition in `Z^k`. -/
def vecAdd {k : Nat} (v1 v2 : Fin k → Int) : Fin k → Int :=
  fun i => v1 i + v2 i

/-- Zero element of `Z^m ⊗ Z^n`. -/
def matZero {m n : Nat} : Fin m → Fin n → Int :=
  fun _ _ => 0

/-- Addition in `Z^m ⊗ Z^n`. -/
def matAdd {m n : Nat} (A B : Fin m → Fin n → Int) : Fin m → Fin n → Int :=
  fun i j => A i j + B i j

/-- Scalar multiplication in `Z^m ⊗ Z^n`. -/
def matSmul {m n : Nat} (c : Int) (A : Fin m → Fin n → Int) : Fin m → Fin n → Int :=
  fun i j => c * A i j

/-- `Int`-linearity of a map `U : (Fin m → Fin n → Int) → (Fin m → Fin n → Int)`. -/
structure IsIntLinear {m n : Nat} (U : (Fin m → Fin n → Int) → (Fin m → Fin n → Int)) : Prop where
  map_add : ∀ A B, U (matAdd A B) = matAdd (U A) (U B)
  map_smul : ∀ (c : Int) A, U (matSmul c A) = matSmul c (U A)

theorem tensorProd_add_right {m n : Nat} (u : Fin m → Int) (w1 w2 : Fin n → Int) :
    tensorProd u (vecAdd w1 w2) = matAdd (tensorProd u w1) (tensorProd u w2) := by
  funext i j
  exact Int.mul_add (u i) (w1 j) (w2 j)

/-- Pure-State Universal Quantum Catalysis Triviality Lemma (Basis Equality):
    If an additive map `U` satisfies:
      (1) `U(e0 ⊗ e_j) = y_j ⊗ e_j` for all basis vectors `e_j`, and
      (2) `U(e0 ⊗ (e_j + e_k)) = y_{jk} ⊗ (e_j + e_k)` for all `j ≠ k`
    (allowing arbitrary state-dependent output/phase `y_psi`!),
    then `y_j = y_k` for ALL `j, k : Fin n`. -/
theorem pure_state_catalysis_constant_output {m n : Nat}
    (U : (Fin m → Fin n → Int) → (Fin m → Fin n → Int))
    (hAdd : ∀ A B, U (matAdd A B) = matAdd (U A) (U B))
    (e0 : Fin m → Int)
    (y : Fin n → (Fin m → Int))
    (hBasis : ∀ j : Fin n, U (tensorProd e0 (stdBasis j)) = tensorProd (y j) (stdBasis j))
    (hPair : ∀ (j k : Fin n), j ≠ k →
      ∃ y_jk : Fin m → Int,
        U (tensorProd e0 (vecAdd (stdBasis j) (stdBasis k))) =
          tensorProd y_jk (vecAdd (stdBasis j) (stdBasis k))) :
    ∀ j k : Fin n, y j = y k := by
  intro j k
  by_cases hjk : j = k
  · rw [hjk]
  · obtain ⟨y_jk, h_eq⟩ := hPair j k hjk
    have h_lin :
        matAdd (tensorProd (y j) (stdBasis j)) (tensorProd (y k) (stdBasis k)) =
          tensorProd y_jk (vecAdd (stdBasis j) (stdBasis k)) := by
      calc
        matAdd (tensorProd (y j) (stdBasis j)) (tensorProd (y k) (stdBasis k))
            = matAdd (U (tensorProd e0 (stdBasis j))) (U (tensorProd e0 (stdBasis k))) := by
              rw [hBasis j, hBasis k]
        _ = U (matAdd (tensorProd e0 (stdBasis j)) (tensorProd e0 (stdBasis k))) :=
              (hAdd _ _).symm
        _ = U (tensorProd e0 (vecAdd (stdBasis j) (stdBasis k))) := by
              rw [tensorProd_add_right]
        _ = tensorProd y_jk (vecAdd (stdBasis j) (stdBasis k)) := h_eq
    funext i
    have h_at_j : y j i = y_jk i := by
      have h := congrFun (congrFun h_lin i) j
      simp [matAdd, tensorProd, vecAdd, stdBasis, hjk] at h
      exact h
    have h_at_k : y k i = y_jk i := by
      have h := congrFun (congrFun h_lin i) k
      have hkj : k ≠ j := fun h' => hjk h'.symm
      simp [matAdd, tensorProd, vecAdd, stdBasis, hkj] at h
      exact h
    exact h_at_j.trans h_at_k.symm

/-- Finite sum over `Fin k`. -/
def finSum {α : Type} (zero : α) (add : α → α → α) : (k : Nat) → (Fin k → α) → α
  | 0, _ => zero
  | k + 1, f => add (finSum zero add k (fun t => f t.castSucc)) (f (Fin.last k))

theorem isIntLinear_map_zero {m n : Nat}
    (U : (Fin m → Fin n → Int) → (Fin m → Fin n → Int)) (hLin : IsIntLinear U) :
    U matZero = matZero := by
  have h0 : matSmul (0 : Int) (matZero (m := m) (n := n)) = matZero := by
    funext i j; simp [matSmul, matZero]
  have h1 := hLin.map_smul 0 (matZero (m := m) (n := n))
  rw [h0] at h1
  rw [h1]
  funext i j; simp [matSmul, matZero]

theorem isIntLinear_finSum {m n : Nat}
    (U : (Fin m → Fin n → Int) → (Fin m → Fin n → Int)) (hLin : IsIntLinear U) :
    ∀ (k : Nat) (g : Fin k → (Fin m → Fin n → Int)),
      U (finSum matZero matAdd k g) = finSum matZero matAdd k (fun t => U (g t))
  | 0, _ => isIntLinear_map_zero U hLin
  | k + 1, g => by
    simp only [finSum]
    rw [hLin.map_add, isIntLinear_finSum U hLin k]

theorem finSum_mat_eval {m n : Nat} :
    ∀ (k : Nat) (g : Fin k → (Fin m → Fin n → Int)) (i : Fin m) (j : Fin n),
      finSum matZero matAdd k g i j = finSum (0 : Int) (· + ·) k (fun t => g t i j)
  | 0, _, _, _ => rfl
  | k + 1, g, i, j => by
    simp only [finSum, matAdd]
    rw [finSum_mat_eval k (fun t => g t.castSucc) i j]

theorem finSum_basis_coord {n : Nat} (u_i : Int) (w : Fin n → Int) (j : Fin n) :
    ∀ (k : Nat) (hk : k ≤ n),
      finSum (0 : Int) (· + ·) k
        (fun t => w ⟨t.val, Nat.lt_of_lt_of_le t.isLt hk⟩ *
          (u_i * stdBasis ⟨t.val, Nat.lt_of_lt_of_le t.isLt hk⟩ j)) =
      if j.val < k then u_i * w j else 0
  | 0, _ => by simp [finSum]
  | k + 1, hk => by
    simp only [finSum]
    have ih := finSum_basis_coord u_i w j k (Nat.le_of_succ_le hk)
    simp only [Fin.val_castSucc, Fin.val_last] at ih ⊢
    rw [ih]
    by_cases hjk : j.val < k
    · have hlt : j.val < k + 1 := Nat.lt_succ_of_lt hjk
      have hne : j ≠ ⟨k, hk⟩ := by
        intro h
        have : j.val = k := congrArg Fin.val h
        omega
      simp [stdBasis, hjk, hlt, hne]
    · by_cases hjeq : j.val = k
      · have heq : j = ⟨k, hk⟩ := Fin.ext hjeq
        simp [stdBasis, heq]
        exact Int.mul_comm _ _
      · have hnot : ¬ j.val < k + 1 := by omega
        have hne : j ≠ ⟨k, hk⟩ := by
          intro h
          have : j.val = k := congrArg Fin.val h
          omega
        simp [stdBasis, hjk, hnot, hne]

theorem tensorProd_decomp {m n : Nat} (u : Fin m → Int) (w : Fin n → Int) :
    tensorProd u w =
      finSum matZero matAdd n (fun t => matSmul (w t) (tensorProd u (stdBasis t))) := by
  funext i j
  rw [finSum_mat_eval]
  have h := finSum_basis_coord (u i) w j n (Nat.le_refl n)
  simp [j.isLt] at h
  exact h.symm

/-- Full Factorization Theorem (`U = y ⊗ I_W` on `e0 ⊗ W`):
    Under the hypotheses of `pure_state_catalysis_constant_output` plus `Int`-linearity,
    for ANY catalyst state `w : Fin n → Int`, `U(e0 ⊗ w) = y(j0) ⊗ w` with a single
    catalyst-independent output vector `y(j0)`. -/
theorem pure_state_catalysis_factors {m n : Nat}
    (U : (Fin m → Fin n → Int) → (Fin m → Fin n → Int))
    (hLin : IsIntLinear U)
    (e0 : Fin m → Int)
    (y : Fin n → (Fin m → Int))
    (hBasis : ∀ j : Fin n, U (tensorProd e0 (stdBasis j)) = tensorProd (y j) (stdBasis j))
    (hPair : ∀ (j k : Fin n), j ≠ k →
      ∃ y_jk : Fin m → Int,
        U (tensorProd e0 (vecAdd (stdBasis j) (stdBasis k))) =
          tensorProd y_jk (vecAdd (stdBasis j) (stdBasis k)))
    (j0 : Fin n) (w : Fin n → Int) :
    U (tensorProd e0 w) = tensorProd (y j0) w := by
  have hConst : ∀ j : Fin n, y j = y j0 := fun j =>
    pure_state_catalysis_constant_output U hLin.map_add e0 y hBasis hPair j j0
  calc
    U (tensorProd e0 w)
        = U (finSum matZero matAdd n (fun t => matSmul (w t) (tensorProd e0 (stdBasis t)))) := by
          rw [tensorProd_decomp e0 w]
    _ = finSum matZero matAdd n (fun t => U (matSmul (w t) (tensorProd e0 (stdBasis t)))) :=
          isIntLinear_finSum U hLin n _
    _ = finSum matZero matAdd n (fun t => matSmul (w t) (U (tensorProd e0 (stdBasis t)))) := by
          congr 1; funext t; exact hLin.map_smul (w t) _
    _ = finSum matZero matAdd n (fun t => matSmul (w t) (tensorProd (y t) (stdBasis t))) := by
          congr 1; funext t; rw [hBasis t]
    _ = finSum matZero matAdd n (fun t => matSmul (w t) (tensorProd (y j0) (stdBasis t))) := by
          congr 1; funext t; rw [hConst t]
    _ = tensorProd (y j0) w := (tensorProd_decomp (y j0) w).symm

/-- Non-vacuous witness: computational-basis phase-kickback map on `m = 2, n = 2`
    (`U(A) i 0 = A i 0`, `U(A) i 1 = -A i 1`) satisfies the basis-state catalysis condition
    with `y 0 ≠ y 1`, proving that the superposition condition `hPair` is genuinely
    necessary and cannot be dropped. -/
def phaseKickbackMap (A : Fin 2 → Fin 2 → Int) : Fin 2 → Fin 2 → Int :=
  fun i j => if j = ⟨0, by decide⟩ then A i j else -(A i j)

theorem phaseKickbackMap_linear : IsIntLinear phaseKickbackMap where
  map_add := by
    intro A B; funext i j
    simp only [phaseKickbackMap, matAdd]
    split <;> omega
  map_smul := by
    intro c A; funext i j
    simp only [phaseKickbackMap, matSmul]
    split
    · rfl
    · exact (Int.mul_neg c (A i j)).symm

theorem phaseKickbackMap_basis_catalysis :
    let e0 : Fin 2 → Int := stdBasis ⟨0, by decide⟩
    let y : Fin 2 → (Fin 2 → Int) := fun j =>
      if j = ⟨0, by decide⟩ then e0 else (fun i => -(e0 i))
    (∀ j : Fin 2, phaseKickbackMap (tensorProd e0 (stdBasis j)) = tensorProd (y j) (stdBasis j)) ∧
      y ⟨0, by decide⟩ ≠ y ⟨1, by decide⟩ := by
  refine ⟨?_, ?_⟩
  · intro j
    funext i k
    match j, i, k with
    | ⟨0, _⟩, ⟨0, _⟩, ⟨0, _⟩ => rfl
    | ⟨0, _⟩, ⟨0, _⟩, ⟨1, _⟩ => rfl
    | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => rfl
    | ⟨0, _⟩, ⟨1, _⟩, ⟨1, _⟩ => rfl
    | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => rfl
    | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => rfl
    | ⟨1, _⟩, ⟨1, _⟩, ⟨0, _⟩ => rfl
    | ⟨1, _⟩, ⟨1, _⟩, ⟨1, _⟩ => rfl
  · intro h
    have h0 := congrFun h ⟨0, by decide⟩
    revert h0; decide

end Wall2Part2
