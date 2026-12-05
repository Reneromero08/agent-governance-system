/-!
  Wall2N17/QuantumCatalyticAmplification.lean

  Zero-Mathlib Lean 4.35.0 formalization for Stage N17:
  1. Bennett Phase-Cancellation Theorem (`U -> CNOT -> U^dagger`) over an abstract
     commutative amplitude ring `R`, canceling arbitrary catalyst-dependent unit phases
     `phi(tau)` on arbitrary parent superpositions `alpha : Fin N -> R`, with concrete
     negative control (`|+> -> |->` under raw `U`) and formal reconciliation with
     Stage N16's `pure_state_catalysis_factors`.
  2. Coherent `h`-Level Quantum Shared-Catalyst DAG Amplification (`evalQDAG`),
     with measurement-free quantum wire uncomputation (`w1, w2 -> |0>|0>`) and a
     non-vacuous depth-3 witness over `GaussInt` (`N = 4`, 2 catalyst qubits) with
     distinct non-constant unit phases `{1, -1, i, -i}` at every node.
  3. Bounded-Error `BQCSPACE` Amplification Budget Invariance Lemma and Exact
     `QCSPACE`/`BQCSPACE` Product Amplification Threshold (`a < 1/2 /\ a + c < 1`),
     including concrete `(1/4, 5/8) -> 5/11` and `(0, 9/10) -> 9/19` witnesses.
-/

namespace Wall2N17

/-! ==========================================================================
    SECTION 1: AMPLITUDE ALGEBRA & BENNETT PHASE-CANCELLATION THEOREM
    ========================================================================== -/

/-- Minimal commutative ring interface for quantum statevector amplitudes
    (zero Mathlib dependencies). -/
structure CommRingAmp (R : Type) where
  zero : R
  one : R
  add : R → R → R
  mul : R → R → R
  add_zero : ∀ a, add a zero = a
  zero_add : ∀ a, add zero a = a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  zero_mul : ∀ a, mul zero a = zero
  mul_zero : ∀ a, mul a zero = zero
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)

/-- Standard integer amplitude ring. -/
def intRing : CommRingAmp Int where
  zero := 0
  one := 1
  add := (· + ·)
  mul := (· * ·)
  add_zero := Int.add_zero
  zero_add := Int.zero_add
  add_assoc := Int.add_assoc
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  zero_mul := Int.zero_mul
  mul_zero := Int.mul_zero
  left_distrib := Int.mul_add

/-- Gaussian integers `Z[i]`, supporting non-trivial complex unit phases `{1, -1, i, -i}`. -/
structure GaussInt where
  re : Int
  im : Int
  deriving DecidableEq, Repr

def GaussInt.add (x y : GaussInt) : GaussInt :=
  ⟨x.re + y.re, x.im + y.im⟩

def GaussInt.mul (x y : GaussInt) : GaussInt :=
  ⟨x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re⟩

def gZero : GaussInt := ⟨0, 0⟩
def gOne : GaussInt := ⟨1, 0⟩
def gNegOne : GaussInt := ⟨-1, 0⟩
def gI : GaussInt := ⟨0, 1⟩
def gNegI : GaussInt := ⟨0, -1⟩

/-- `GaussInt` forms a commutative ring of complex amplitudes. -/
def gaussRing : CommRingAmp GaussInt where
  zero := gZero
  one := gOne
  add := GaussInt.add
  mul := GaussInt.mul
  add_zero := by
    intro ⟨a, b⟩
    simp [GaussInt.add, gZero]
  zero_add := by
    intro ⟨a, b⟩
    simp [GaussInt.add, gZero]
  add_assoc := by
    intro ⟨a1, b1⟩ ⟨a2, b2⟩ ⟨a3, b3⟩
    simp [GaussInt.add, Int.add_assoc]
  mul_assoc := by
    intro ⟨a1, b1⟩ ⟨a2, b2⟩ ⟨a3, b3⟩
    simp only [GaussInt.mul]
    congr 1
    · rw [Int.sub_mul, Int.add_mul, Int.mul_sub, Int.mul_add]
      repeat rw [Int.mul_assoc]
      omega
    · rw [Int.sub_mul, Int.add_mul, Int.mul_add, Int.mul_sub]
      repeat rw [Int.mul_assoc]
      omega
  mul_comm := by
    intro ⟨a1, b1⟩ ⟨a2, b2⟩
    simp only [GaussInt.mul]
    congr 1
    · rw [Int.mul_comm a1 a2, Int.mul_comm b1 b2]
    · rw [Int.mul_comm a1 b2, Int.mul_comm b1 a2, Int.add_comm]
  one_mul := by
    intro ⟨a, b⟩
    simp [GaussInt.mul, gOne]
  zero_mul := by
    intro ⟨a, b⟩
    simp [GaussInt.mul, gZero]
  mul_zero := by
    intro ⟨a, b⟩
    simp [GaussInt.mul, gZero]
  left_distrib := by
    intro ⟨a1, b1⟩ ⟨a2, b2⟩ ⟨a3, b3⟩
    simp only [GaussInt.mul, GaussInt.add]
    congr 1
    · rw [Int.mul_add, Int.mul_add]
      omega
    · rw [Int.mul_add, Int.mul_add]
      omega

/-- Quantum statevector over `(anc : Bool) x (out : Bool) x (tau : Fin N)` with amplitudes in `R`. -/
abbrev QState (R : Type) (N : Nat) := Bool → Bool → Fin N → R

def zeroState {R : Type} (ring : CommRingAmp R) {N : Nat} : QState R N :=
  fun _ _ _ => ring.zero

def addState {R : Type} (ring : CommRingAmp R) {N : Nat} (ψ1 ψ2 : QState R N) : QState R N :=
  fun a b t => ring.add (ψ1 a b t) (ψ2 a b t)

def smulState {R : Type} (ring : CommRingAmp R) {N : Nat} (c : R) (ψ : QState R N) : QState R N :=
  fun a b t => ring.mul c (ψ a b t)

/-- Product state `|anc0> |out0> (sum_tau alpha(tau) |tau>)`. -/
def prodState {R : Type} (ring : CommRingAmp R) {N : Nat}
    (anc0 out0 : Bool) (alpha : Fin N → R) : QState R N :=
  fun a b t => if a = anc0 ∧ b = out0 then alpha t else ring.zero

/-- Computational basis state `|anc0> |out0> |tau0>`. -/
def basisState {R : Type} (ring : CommRingAmp R) {N : Nat}
    (anc0 out0 : Bool) (tau0 : Fin N) : QState R N :=
  fun a b t => if a = anc0 ∧ b = out0 ∧ t = tau0 then ring.one else ring.zero

/-- `R`-linearity of an operator on `QState R N`. -/
structure IsRLinear {R : Type} (ring : CommRingAmp R) {N : Nat}
    (L : QState R N → QState R N) : Prop where
  map_add : ∀ ψ1 ψ2, L (addState ring ψ1 ψ2) = addState ring (L ψ1) (L ψ2)
  map_smul : ∀ c ψ, L (smulState ring c ψ) = smulState ring c (L ψ)

/-- Finite sum over `Fin k`. -/
def finSum {α : Type} (zero : α) (add : α → α → α) : (k : Nat) → (Fin k → α) → α
  | 0, _ => zero
  | k + 1, f => add (finSum zero add k (fun t => f t.castSucc)) (f (Fin.last k))

theorem isRLinear_map_zero {R : Type} (ring : CommRingAmp R) {N : Nat}
    (L : QState R N → QState R N) (hLin : IsRLinear ring L) :
    L (zeroState ring) = zeroState ring := by
  have h0 : smulState ring ring.zero (zeroState ring (N := N)) = zeroState ring := by
    funext a b t
    exact ring.zero_mul ring.zero
  have h1 := hLin.map_smul ring.zero (zeroState ring (N := N))
  rw [h0] at h1
  rw [h1]
  funext a b t
  exact ring.zero_mul _

theorem isRLinear_finSum {R : Type} (ring : CommRingAmp R) {N : Nat}
    (L : QState R N → QState R N) (hLin : IsRLinear ring L) :
    ∀ (k : Nat) (g : Fin k → QState R N),
      L (finSum (zeroState ring) (addState ring) k g) =
        finSum (zeroState ring) (addState ring) k (fun t => L (g t))
  | 0, _ => isRLinear_map_zero ring L hLin
  | k + 1, g => by
    simp only [finSum]
    rw [hLin.map_add, isRLinear_finSum ring L hLin k]

theorem finSum_state_eval {R : Type} (ring : CommRingAmp R) {N : Nat} :
    ∀ (k : Nat) (g : Fin k → QState R N) (a b : Bool) (t : Fin N),
      finSum (zeroState ring) (addState ring) k g a b t =
        finSum ring.zero ring.add k (fun i => g i a b t)
  | 0, _, _, _, _ => rfl
  | k + 1, g, a, b, t => by
    simp only [finSum, addState]
    rw [finSum_state_eval ring k (fun i => g i.castSucc) a b t]

theorem finSum_basis_entry {R : Type} (ring : CommRingAmp R) {N : Nat}
    (anc0 out0 a b : Bool) (alpha : Fin N → R) (tau : Fin N) :
    ∀ (k : Nat) (hk : k ≤ N),
      finSum ring.zero ring.add k
        (fun i =>
          ring.mul (alpha ⟨i.val, Nat.lt_of_lt_of_le i.isLt hk⟩)
            (basisState ring anc0 out0 ⟨i.val, Nat.lt_of_lt_of_le i.isLt hk⟩ a b tau)) =
      if a = anc0 ∧ b = out0 ∧ tau.val < k then alpha tau else ring.zero
  | 0, _ => by
    simp [finSum]
  | k + 1, hk => by
    simp only [finSum]
    have ih := finSum_basis_entry ring anc0 out0 a b alpha tau k (Nat.le_of_succ_le hk)
    simp only [Fin.val_castSucc, Fin.val_last] at ih ⊢
    rw [ih]
    by_cases hab : a = anc0 ∧ b = out0
    · rcases hab with ⟨ha, hb⟩
      by_cases hlt : tau.val < k
      · have hlt1 : tau.val < k + 1 := Nat.lt_succ_of_lt hlt
        have hne : tau ≠ ⟨k, hk⟩ := by
          intro h
          have hv : tau.val = k := congrArg Fin.val h
          omega
        simp only [ha, hb, hlt, hlt1, hne, basisState, and_self, and_false, ↓reduceIte]
        rw [ring.mul_zero, ring.add_zero]
      · by_cases heq : tau.val = k
        · have hfin : tau = ⟨k, hk⟩ := Fin.ext heq
          have hlt1 : k < k + 1 := Nat.lt_succ_self k
          have hnotk : ¬ k < k := Nat.lt_irrefl k
          rw [hfin]
          simp only [ha, hb, hlt1, hnotk, basisState, and_self, and_false, ↓reduceIte]
          rw [ring.zero_add, ring.mul_comm, ring.one_mul]
        · have hnot : ¬ tau.val < k + 1 := by omega
          have hne : tau ≠ ⟨k, hk⟩ := by
            intro h
            have hv : tau.val = k := congrArg Fin.val h
            omega
          simp only [ha, hb, hlt, hnot, hne, basisState, and_false, ↓reduceIte]
          rw [ring.mul_zero, ring.add_zero]
    · have hnot1 : ¬ (a = anc0 ∧ b = out0 ∧ tau.val < k) := fun ⟨h1, h2, _⟩ => hab ⟨h1, h2⟩
      have hnot2 : ¬ (a = anc0 ∧ b = out0 ∧ tau.val < k + 1) := fun ⟨h1, h2, _⟩ => hab ⟨h1, h2⟩
      have hnot3 : ¬ (a = anc0 ∧ b = out0 ∧ tau = ⟨k, hk⟩) := fun ⟨h1, h2, _⟩ => hab ⟨h1, h2⟩
      simp only [hnot1, hnot2, hnot3, basisState, ↓reduceIte]
      rw [ring.mul_zero, ring.add_zero]

/-- Decomposition of any product state `|anc0>|out0>(sum_tau alpha(tau)|tau>)`
    into computational basis states. -/
theorem prodState_decomp {R : Type} (ring : CommRingAmp R) {N : Nat}
    (anc0 out0 : Bool) (alpha : Fin N → R) :
    prodState ring anc0 out0 alpha =
      finSum (zeroState ring) (addState ring) N
        (fun t => smulState ring (alpha t) (basisState ring anc0 out0 t)) := by
  funext a b tau
  rw [finSum_state_eval]
  have h := finSum_basis_entry ring anc0 out0 a b alpha tau N (Nat.le_refl N)
  simp only [tau.isLt, and_true] at h
  exact h.symm

/-- Unitary `CNOT` controlled on `anc` targeting `out`: `|a>|b>|tau> -> |a>|b ^^ a>|tau>`. -/
def applyCNOT {R : Type} {N : Nat} (ψ : QState R N) : QState R N :=
  fun a b t => ψ a (xor b a) t

theorem applyCNOT_linear {R : Type} (ring : CommRingAmp R) {N : Nat} :
    IsRLinear ring (applyCNOT (R := R) (N := N)) where
  map_add := fun _ _ => rfl
  map_smul := fun _ _ => rfl

theorem applyCNOT_involutive {R : Type} {N : Nat} (ψ : QState R N) :
    applyCNOT (applyCNOT ψ) = ψ := by
  funext a b t
  simp only [applyCNOT]
  cases a <;> cases b <;> rfl

theorem applyCNOT_basis {R : Type} (ring : CommRingAmp R) {N : Nat}
    (anc0 out0 : Bool) (tau0 : Fin N) :
    applyCNOT (basisState ring anc0 out0 tau0) =
      basisState ring anc0 (xor out0 anc0) tau0 := by
  funext a b t
  simp only [applyCNOT, basisState]
  cases anc0 <;> cases out0 <;> cases a <;> cases b <;> simp

theorem smulState_smul {R : Type} (ring : CommRingAmp R) {N : Nat}
    (c1 c2 : R) (ψ : QState R N) :
    smulState ring c1 (smulState ring c2 ψ) = smulState ring (ring.mul c1 c2) ψ := by
  funext a b t
  exact (ring.mul_assoc c1 c2 (ψ a b t)).symm

theorem smulState_one {R : Type} (ring : CommRingAmp R) {N : Nat} (ψ : QState R N) :
    smulState ring ring.one ψ = ψ := by
  funext a b t
  exact ring.one_mul (ψ a b t)

/-- **General Abstract Bennett Phase-Cancellation Theorem (`U -> CNOT -> U^dagger`):**
    For ANY `R`-linear maps `U` and `U_dag` on `QState R N`, ANY deterministic Boolean
    answer `ans`, and ANY catalyst-dependent unit phases `phi, phi_inv : Fin N -> R`
    satisfying `phi_inv(tau) * phi(tau) = 1`, if:
      - `U |0_a>|b>|tau> = phi(tau) |ans>|b>|tau>`, and
      - `U_dag |ans>|b>|tau> = phi_inv(tau) |0_a>|b>|tau>`,
    then on EVERY parent catalyst superposition `alpha : Fin N -> R` and EVERY
    initial output bit `b0 : Bool`:
      `U_dag (CNOT (U (|0_a>|b0>|alpha>))) = |0_a>|b0 ^^ ans>|alpha>`.
    Every `tau`-dependent phase cancels identically with zero decoherence. -/
theorem bennett_phase_cancellation_general {R : Type} (ring : CommRingAmp R) {N : Nat}
    (U U_dag : QState R N → QState R N)
    (hLinU : IsRLinear ring U)
    (hLinUdag : IsRLinear ring U_dag)
    (ans : Bool)
    (phi phi_inv : Fin N → R)
    (hUnit : ∀ t : Fin N, ring.mul (phi_inv t) (phi t) = ring.one)
    (hU : ∀ (b : Bool) (t : Fin N),
      U (basisState ring false b t) = smulState ring (phi t) (basisState ring ans b t))
    (hUdag : ∀ (b : Bool) (t : Fin N),
      U_dag (basisState ring ans b t) = smulState ring (phi_inv t) (basisState ring false b t))
    (b0 : Bool) (alpha : Fin N → R) :
    U_dag (applyCNOT (U (prodState ring false b0 alpha))) =
      prodState ring false (xor b0 ans) alpha := by
  calc
    U_dag (applyCNOT (U (prodState ring false b0 alpha)))
        = U_dag (applyCNOT (U (finSum (zeroState ring) (addState ring) N
            (fun t => smulState ring (alpha t) (basisState ring false b0 t))))) := by
          rw [prodState_decomp ring false b0 alpha]
    _ = U_dag (applyCNOT (finSum (zeroState ring) (addState ring) N
          (fun t => U (smulState ring (alpha t) (basisState ring false b0 t))))) := by
          rw [isRLinear_finSum ring U hLinU N]
    _ = U_dag (finSum (zeroState ring) (addState ring) N
          (fun t => applyCNOT (U (smulState ring (alpha t) (basisState ring false b0 t))))) := by
          rw [isRLinear_finSum ring applyCNOT (applyCNOT_linear ring) N]
    _ = finSum (zeroState ring) (addState ring) N
          (fun t => U_dag (applyCNOT (U (smulState ring (alpha t) (basisState ring false b0 t))))) := by
          rw [isRLinear_finSum ring U_dag hLinUdag N]
    _ = finSum (zeroState ring) (addState ring) N
          (fun t => smulState ring (alpha t) (basisState ring false (xor b0 ans) t)) := by
          congr 1
          funext t
          rw [hLinU.map_smul, hU b0 t, (applyCNOT_linear ring).map_smul,
            (applyCNOT_linear ring).map_smul, applyCNOT_basis,
            hLinUdag.map_smul, hLinUdag.map_smul, hUdag (xor b0 ans) t,
            smulState_smul ring (phi t) (phi_inv t), ring.mul_comm (phi t) (phi_inv t),
            hUnit t, smulState_one]
    _ = prodState ring false (xor b0 ans) alpha :=
          (prodState_decomp ring false (xor b0 ans) alpha).symm

/-- Concrete full-space basis-catalytic unitary `U`:
    `U |anc>|b>|tau> = phi(tau) |anc ^^ ans>|b>|tau>`. -/
def phaseCatalyticU {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi : Fin N → R) (ψ : QState R N) : QState R N :=
  fun a b t => ring.mul (phi t) (ψ (xor a ans) b t)

/-- Concrete exact inverse `U^dagger`:
    `U^dagger |anc>|b>|tau> = phi_inv(tau) |anc ^^ ans>|b>|tau>`. -/
def phaseCatalyticUDag {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi_inv : Fin N → R) (ψ : QState R N) : QState R N :=
  fun a b t => ring.mul (phi_inv t) (ψ (xor a ans) b t)

/-- Bennett wrapper `W = U^dagger ∘ CNOT ∘ U`. -/
def bennettWrap {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi phi_inv : Fin N → R) (ψ : QState R N) : QState R N :=
  phaseCatalyticUDag ring ans phi_inv (applyCNOT (phaseCatalyticU ring ans phi ψ))

theorem phaseCatalyticU_linear {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi : Fin N → R) :
    IsRLinear ring (phaseCatalyticU ring ans phi) where
  map_add := by
    intro ψ1 ψ2
    funext a b t
    exact ring.left_distrib (phi t) (ψ1 (xor a ans) b t) (ψ2 (xor a ans) b t)
  map_smul := by
    intro c ψ
    funext a b t
    simp only [phaseCatalyticU, smulState]
    rw [← ring.mul_assoc, ring.mul_comm (phi t) c, ring.mul_assoc]

theorem phaseCatalyticUDag_linear {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi_inv : Fin N → R) :
    IsRLinear ring (phaseCatalyticUDag ring ans phi_inv) :=
  phaseCatalyticU_linear ring ans phi_inv

theorem bennettWrap_linear {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi phi_inv : Fin N → R) :
    IsRLinear ring (bennettWrap ring ans phi phi_inv) where
  map_add := by
    intro ψ1 ψ2
    simp only [bennettWrap]
    rw [(phaseCatalyticU_linear ring ans phi).map_add,
      (applyCNOT_linear ring).map_add,
      (phaseCatalyticUDag_linear ring ans phi_inv).map_add]
  map_smul := by
    intro c ψ
    simp only [bennettWrap]
    rw [(phaseCatalyticU_linear ring ans phi).map_smul,
      (applyCNOT_linear ring).map_smul,
      (phaseCatalyticUDag_linear ring ans phi_inv).map_smul]

/-- Exact two-sided unitarity (left inverse): `U^dagger (U psi) = psi` on ALL states. -/
theorem phaseCatalyticUDag_comp_U {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi phi_inv : Fin N → R)
    (hUnit : ∀ t : Fin N, ring.mul (phi_inv t) (phi t) = ring.one)
    (ψ : QState R N) :
    phaseCatalyticUDag ring ans phi_inv (phaseCatalyticU ring ans phi ψ) = ψ := by
  funext a b t
  simp only [phaseCatalyticUDag, phaseCatalyticU]
  have hxor : xor (xor a ans) ans = a := by cases a <;> cases ans <;> rfl
  rw [hxor, ← ring.mul_assoc, hUnit t, ring.one_mul]

/-- Exact two-sided unitarity (right inverse): `U (U^dagger psi) = psi` on ALL states. -/
theorem phaseCatalyticU_comp_UDag {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi phi_inv : Fin N → R)
    (hUnit : ∀ t : Fin N, ring.mul (phi_inv t) (phi t) = ring.one)
    (ψ : QState R N) :
    phaseCatalyticU ring ans phi (phaseCatalyticUDag ring ans phi_inv ψ) = ψ := by
  funext a b t
  simp only [phaseCatalyticUDag, phaseCatalyticU]
  have hxor : xor (xor a ans) ans = a := by cases a <;> cases ans <;> rfl
  rw [hxor, ← ring.mul_assoc, ring.mul_comm (phi t) (phi_inv t), hUnit t, ring.one_mul]

theorem phaseCatalyticU_on_basis {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi : Fin N → R) (b : Bool) (t : Fin N) :
    phaseCatalyticU ring ans phi (basisState ring false b t) =
      smulState ring (phi t) (basisState ring ans b t) := by
  funext a b' t'
  simp only [phaseCatalyticU, smulState, basisState]
  have ha : (xor a ans = false) ↔ (a = ans) := by cases a <;> cases ans <;> simp
  by_cases hcond : a = ans ∧ b' = b ∧ t' = t
  · rcases hcond with ⟨rfl, rfl, rfl⟩
    have h1 : xor a a = false := by cases a <;> rfl
    simp only [h1, and_self, ↓reduceIte]
  · have hcond' : ¬ (xor a ans = false ∧ b' = b ∧ t' = t) := by
      intro ⟨h1, h2, h3⟩
      exact hcond ⟨ha.mp h1, h2, h3⟩
    simp only [hcond, hcond', ↓reduceIte]
    rw [ring.mul_zero, ring.mul_zero]

theorem phaseCatalyticUDag_on_basis {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi_inv : Fin N → R) (b : Bool) (t : Fin N) :
    phaseCatalyticUDag ring ans phi_inv (basisState ring ans b t) =
      smulState ring (phi_inv t) (basisState ring false b t) := by
  funext a b' t'
  simp only [phaseCatalyticUDag, smulState, basisState]
  have ha : (xor a ans = ans) ↔ (a = false) := by cases a <;> cases ans <;> simp
  by_cases hcond : a = false ∧ b' = b ∧ t' = t
  · rcases hcond with ⟨rfl, rfl, rfl⟩
    simp only [Bool.false_xor, and_self, ↓reduceIte]
  · have hcond' : ¬ (xor a ans = ans ∧ b' = b ∧ t' = t) := by
      intro ⟨h1, h2, h3⟩
      exact hcond ⟨ha.mp h1, h2, h3⟩
    simp only [hcond, hcond', ↓reduceIte]
    rw [ring.mul_zero, ring.mul_zero]

/-- Concrete Bennett Phase-Cancellation Corollary for `bennettWrap`. -/
theorem bennettWrap_exact {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi phi_inv : Fin N → R)
    (hUnit : ∀ t : Fin N, ring.mul (phi_inv t) (phi t) = ring.one)
    (b0 : Bool) (alpha : Fin N → R) :
    bennettWrap ring ans phi phi_inv (prodState ring false b0 alpha) =
      prodState ring false (xor b0 ans) alpha :=
  bennett_phase_cancellation_general ring
    (phaseCatalyticU ring ans phi)
    (phaseCatalyticUDag ring ans phi_inv)
    (phaseCatalyticU_linear ring ans phi)
    (phaseCatalyticUDag_linear ring ans phi_inv)
    ans phi phi_inv hUnit
    (phaseCatalyticU_on_basis ring ans phi)
    (phaseCatalyticUDag_on_basis ring ans phi_inv)
    b0 alpha

theorem bennettWrap_zero {R : Type} (ring : CommRingAmp R) {N : Nat}
    (ans : Bool) (phi phi_inv : Fin N → R) :
    bennettWrap ring ans phi phi_inv (zeroState ring) = zeroState ring :=
  isRLinear_map_zero ring (bennettWrap ring ans phi phi_inv)
    (bennettWrap_linear ring ans phi phi_inv)

/-! Negative Control & Reconciliation with Stage N16 `pure_state_catalysis_factors` -/

/-- Sign-flip phase on `Fin 2`: `phi(0) = 1`, `phi(1) = -1`. -/
def signPhase2 : Fin 2 → Int :=
  fun t => if t.val = 0 then 1 else -1

/-- Unnormalized `|+> = (1, 1)` superposition on `Fin 2`. -/
def plusVec2 : Fin 2 → Int := fun _ => 1

/-- Unnormalized `|-> = (1, -1)` superposition on `Fin 2`. -/
def minusVec2 : Fin 2 → Int := fun t => if t.val = 0 then 1 else -1

/-- **Negative Control Theorem:**
    Raw `U` (without `U^dagger`) with non-constant phase `phi(0) = 1, phi(1) = -1`
    maps `|+>` strictly to the orthogonal state `|->` (`<+|-> = 0`), destroying
    superposition coherence, whereas `bennettWrap` on the EXACT same `U` preserves
    `|+>` identically. -/
theorem raw_U_decoheres_superposition :
    phaseCatalyticU intRing true signPhase2 (prodState intRing false false plusVec2) =
      prodState intRing true false minusVec2 ∧
    prodState intRing true false minusVec2 ≠ prodState intRing true false plusVec2 ∧
    (plusVec2 ⟨0, by decide⟩ * minusVec2 ⟨0, by decide⟩ +
      plusVec2 ⟨1, by decide⟩ * minusVec2 ⟨1, by decide⟩ = 0) ∧
    bennettWrap intRing true signPhase2 signPhase2 (prodState intRing false false plusVec2) =
      prodState intRing false true plusVec2 := by
  refine ⟨?_, ?_, by decide, ?_⟩
  · funext a b t
    match a, b, t with
    | false, false, ⟨0, _⟩ => rfl
    | false, false, ⟨1, _⟩ => rfl
    | false, true, ⟨0, _⟩ => rfl
    | false, true, ⟨1, _⟩ => rfl
    | true, false, ⟨0, _⟩ => rfl
    | true, false, ⟨1, _⟩ => rfl
    | true, true, ⟨0, _⟩ => rfl
    | true, true, ⟨1, _⟩ => rfl
  · intro h
    have h1 := congrFun (congrFun (congrFun h true) false) ⟨1, by decide⟩
    revert h1
    decide
  · exact bennettWrap_exact intRing true signPhase2 signPhase2
      (fun t => by match t with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl)
      false plusVec2

/-- **Reconciliation with Stage N16 `pure_state_catalysis_factors`:**
    The wrapped operator `W = U^dagger ∘ CNOT ∘ U` is `R`-linear and acts globally
    as `V_ans ⊗ I_cat` (constant phase `1`, catalyst-independent output `b0 ^^ true`)
    on EVERY superposition `alpha : Fin 2 -> Int`, completely satisfying Stage N16's
    factorization law -- EVEN THOUGH its internal subroutine `U` has strictly
    non-constant `tau`-dependent phases `phi(0) != phi(1)`! -/
theorem bennett_reconciles_with_n16_factorization :
    let W := bennettWrap intRing true signPhase2 signPhase2
    IsRLinear intRing W ∧
    (∀ (b0 : Bool) (alpha : Fin 2 → Int),
      W (prodState intRing false b0 alpha) = prodState intRing false (xor b0 true) alpha) ∧
    signPhase2 ⟨0, by decide⟩ ≠ signPhase2 ⟨1, by decide⟩ := by
  refine ⟨bennettWrap_linear intRing true signPhase2 signPhase2, ?_, by decide⟩
  intro b0 alpha
  exact bennettWrap_exact intRing true signPhase2 signPhase2
    (fun t => by match t with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl)
    b0 alpha


/-! ==========================================================================
    SECTION 2: COHERENT h-LEVEL QUANTUM SHARED-CATALYST DAG AMPLIFICATION
    ========================================================================== -/

/-- Extended coherent workspace statevector `(w1, w2, anc, out, tau)` used inside
    internal quantum DAG nodes so child answers are computed and uncomputed coherently
    with zero classical measurement. -/
abbrev QState2 (R : Type) (N : Nat) := Bool → Bool → QState R N

def prodState2 {R : Type} (ring : CommRingAmp R) {N : Nat}
    (w10 w20 anc0 out0 : Bool) (alpha : Fin N → R) : QState2 R N :=
  fun w1 w2 a out t =>
    if w1 = w10 ∧ w2 = w20 ∧ a = anc0 ∧ out = out0 then alpha t else ring.zero

def embedW {R : Type} (ring : CommRingAmp R) {N : Nat} (ψ : QState R N) : QState2 R N :=
  fun w1 w2 a out t => if w1 = false ∧ w2 = false then ψ a out t else ring.zero

def projectW {R : Type} {N : Nat} (S : QState2 R N) : QState R N :=
  fun a out t => S false false a out t

/-- Lift a quantum operator on `(anc, target, cat)` to act on `(anc, w1, cat)`. -/
def liftOnW1 {R : Type} {N : Nat} (f : QState R N → QState R N) (S : QState2 R N) : QState2 R N :=
  fun w1 w2 a out t => f (fun a' w1' t' => S w1' w2 a' out t') a w1 t

/-- Lift a quantum operator on `(anc, target, cat)` to act on `(anc, w2, cat)`. -/
def liftOnW2 {R : Type} {N : Nat} (f : QState R N → QState R N) (S : QState2 R N) : QState2 R N :=
  fun w1 w2 a out t => f (fun a' w2' t' => S w1 w2' a' out t') a w2 t

/-- Apply a `(w1, w2)`-controlled operator on `(anc, out, cat)`. -/
def liftOnOut {R : Type} {N : Nat}
    (f : Bool → Bool → QState R N → QState R N) (S : QState2 R N) : QState2 R N :=
  fun w1 w2 a out t => f w1 w2 (S w1 w2) a out t

/-- Apply a diagonal catalyst phase unitary `|tau> -> phi(tau)|tau>` on the shared catalyst. -/
def liftPhaseCat {R : Type} (ring : CommRingAmp R) {N : Nat}
    (phi : Fin N → R) (S : QState2 R N) : QState2 R N :=
  fun w1 w2 a out t => ring.mul (phi t) (S w1 w2 a out t)

def scaleVec {R : Type} (ring : CommRingAmp R) {N : Nat}
    (phi : Fin N → R) (alpha : Fin N → R) : Fin N → R :=
  fun t => ring.mul (phi t) (alpha t)

theorem embedW_zero {R : Type} (ring : CommRingAmp R) {N : Nat} :
    embedW ring (zeroState ring (N := N)) = fun _ _ _ _ _ => ring.zero := by
  funext w1 w2 a out t
  simp [embedW, zeroState]

theorem embedW_prod {R : Type} (ring : CommRingAmp R) {N : Nat}
    (anc0 out0 : Bool) (alpha : Fin N → R) :
    embedW ring (prodState ring anc0 out0 alpha) =
      prodState2 ring false false anc0 out0 alpha := by
  funext w1 w2 a out t
  by_cases h1 : w1 = false ∧ w2 = false
  · rcases h1 with ⟨rfl, rfl⟩
    by_cases h2 : a = anc0 ∧ out = out0
    · rcases h2 with ⟨rfl, rfl⟩
      simp [embedW, prodState, prodState2]
    · simp [embedW, prodState, prodState2, h2]
  · have hnot : ¬ (w1 = false ∧ w2 = false ∧ a = anc0 ∧ out = out0) :=
      fun ⟨hw1, hw2, _, _⟩ => h1 ⟨hw1, hw2⟩
    simp [embedW, prodState2, h1, hnot]

theorem liftPhaseCat_prod {R : Type} (ring : CommRingAmp R) {N : Nat}
    (phi : Fin N → R) (w10 w20 anc0 out0 : Bool) (alpha : Fin N → R) :
    liftPhaseCat ring phi (prodState2 ring w10 w20 anc0 out0 alpha) =
      prodState2 ring w10 w20 anc0 out0 (scaleVec ring phi alpha) := by
  funext w1 w2 a out t
  simp only [liftPhaseCat, prodState2, scaleVec]
  split
  · rfl
  · exact ring.mul_zero (phi t)

theorem liftOnW1_prod {R : Type} (ring : CommRingAmp R) {N : Nat}
    (f : QState R N → QState R N) (ans : Bool)
    (hf0 : f (zeroState ring) = zeroState ring)
    (hf : ∀ b alpha, f (prodState ring false b alpha) = prodState ring false (xor b ans) alpha)
    (w10 w20 out0 : Bool) (alpha : Fin N → R) :
    liftOnW1 f (prodState2 ring w10 w20 false out0 alpha) =
      prodState2 ring (xor w10 ans) w20 false out0 alpha := by
  funext w1 w2 a out t
  simp only [liftOnW1]
  by_cases h2 : w2 = w20 ∧ out = out0
  · rcases h2 with ⟨rfl, rfl⟩
    have hslice : (fun a' w1' t' => prodState2 ring w10 w2 false out alpha w1' w2 a' out t') =
        prodState ring false w10 alpha := by
      funext a' w1' t'
      by_cases h : a' = false ∧ w1' = w10
      · rcases h with ⟨rfl, rfl⟩
        simp [prodState2, prodState]
      · have h1 : ¬ (w1' = w10 ∧ a' = false) := fun ⟨hw1, ha⟩ => h ⟨ha, hw1⟩
        simp only [prodState2, prodState, true_and, and_true, h, h1, ↓reduceIte]
    rw [hslice, hf w10 alpha]
    by_cases h3 : a = false ∧ w1 = xor w10 ans
    · rcases h3 with ⟨rfl, rfl⟩
      simp [prodState, prodState2]
    · have h3' : ¬ (w1 = xor w10 ans ∧ a = false) := fun ⟨hw1, ha⟩ => h3 ⟨ha, hw1⟩
      simp only [prodState, prodState2, true_and, and_true, h3, h3', ↓reduceIte]
  · have hslice : (fun a' w1' t' => prodState2 ring w10 w20 false out0 alpha w1' w2 a' out t') =
        zeroState ring := by
      funext a' w1' t'
      have h' : ¬ (w1' = w10 ∧ w2 = w20 ∧ a' = false ∧ out = out0) :=
        fun ⟨_, hw2, _, ho⟩ => h2 ⟨hw2, ho⟩
      simp [prodState2, zeroState, h']
    rw [hslice, hf0]
    have h3 : ¬ (w1 = xor w10 ans ∧ w2 = w20 ∧ a = false ∧ out = out0) :=
      fun ⟨_, hw2, _, ho⟩ => h2 ⟨hw2, ho⟩
    simp [zeroState, prodState2, h3]

theorem liftOnW2_prod {R : Type} (ring : CommRingAmp R) {N : Nat}
    (f : QState R N → QState R N) (ans : Bool)
    (hf0 : f (zeroState ring) = zeroState ring)
    (hf : ∀ b alpha, f (prodState ring false b alpha) = prodState ring false (xor b ans) alpha)
    (w10 w20 out0 : Bool) (alpha : Fin N → R) :
    liftOnW2 f (prodState2 ring w10 w20 false out0 alpha) =
      prodState2 ring w10 (xor w20 ans) false out0 alpha := by
  funext w1 w2 a out t
  simp only [liftOnW2]
  by_cases h1 : w1 = w10 ∧ out = out0
  · rcases h1 with ⟨rfl, rfl⟩
    have hslice : (fun a' w2' t' => prodState2 ring w1 w20 false out alpha w1 w2' a' out t') =
        prodState ring false w20 alpha := by
      funext a' w2' t'
      by_cases h : a' = false ∧ w2' = w20
      · rcases h with ⟨rfl, rfl⟩
        simp [prodState2, prodState]
      · have h1 : ¬ (w2' = w20 ∧ a' = false) := fun ⟨hw2, ha⟩ => h ⟨ha, hw2⟩
        simp only [prodState2, prodState, true_and, and_true, h, h1, ↓reduceIte]
    rw [hslice, hf w20 alpha]
    by_cases h3 : a = false ∧ w2 = xor w20 ans
    · rcases h3 with ⟨rfl, rfl⟩
      simp [prodState, prodState2]
    · have h3' : ¬ (w2 = xor w20 ans ∧ a = false) := fun ⟨hw2, ha⟩ => h3 ⟨ha, hw2⟩
      simp only [prodState, prodState2, true_and, and_true, h3, h3', ↓reduceIte]
  · have hslice : (fun a' w2' t' => prodState2 ring w10 w20 false out0 alpha w1 w2' a' out t') =
        zeroState ring := by
      funext a' w2' t'
      have h' : ¬ (w1 = w10 ∧ w2' = w20 ∧ a' = false ∧ out = out0) :=
        fun ⟨hw1, _, _, ho⟩ => h1 ⟨hw1, ho⟩
      simp [prodState2, zeroState, h']
    rw [hslice, hf0]
    have h3 : ¬ (w1 = w10 ∧ w2 = xor w20 ans ∧ a = false ∧ out = out0) :=
      fun ⟨hw1, _, _, ho⟩ => h1 ⟨hw1, ho⟩
    simp [zeroState, prodState2, h3]

theorem liftOnOut_bennett_prod {R : Type} (ring : CommRingAmp R) {N : Nat}
    (op : Bool → Bool → Bool) (phi phi_inv : Fin N → R)
    (hUnit : ∀ t : Fin N, ring.mul (phi_inv t) (phi t) = ring.one)
    (w10 w20 out0 : Bool) (alpha : Fin N → R) :
    liftOnOut (fun w1 w2 => bennettWrap ring (op w1 w2) phi phi_inv)
      (prodState2 ring w10 w20 false out0 alpha) =
      prodState2 ring w10 w20 false (xor out0 (op w10 w20)) alpha := by
  funext w1 w2 a out t
  simp only [liftOnOut]
  by_cases hw : w1 = w10 ∧ w2 = w20
  · rcases hw with ⟨rfl, rfl⟩
    have hslice : prodState2 ring w1 w2 false out0 alpha w1 w2 =
        prodState ring false out0 alpha := by
      funext a' out' t'
      simp [prodState2, prodState]
    rw [hslice, bennettWrap_exact ring (op w1 w2) phi phi_inv hUnit out0 alpha]
    simp [prodState, prodState2]
  · have hslice : prodState2 ring w10 w20 false out0 alpha w1 w2 = zeroState ring := by
      funext a' out' t'
      have h' : ¬ (w1 = w10 ∧ w2 = w20 ∧ a' = false ∧ out' = out0) :=
        fun ⟨hw1, hw2, _, _⟩ => hw ⟨hw1, hw2⟩
      simp [prodState2, zeroState, h']
    rw [hslice, bennettWrap_zero]
    have h' : ¬ (w1 = w10 ∧ w2 = w20 ∧ a = false ∧ out = xor out0 (op w10 w20)) :=
      fun ⟨hw1, hw2, _, _⟩ => hw ⟨hw1, hw2⟩
    simp [zeroState, prodState2, h']

/-- A node specification in a coherent quantum catalytic DAG:
    - `leaf val phi phi_inv`: applies `W_v = U_v^dagger ∘ CNOT ∘ U_v` directly.
    - `node u1 u2 op phi_pre phi_pre_inv phi_v phi_v_inv`:
      1. Rotates the shared catalyst superposition by `phi_pre` (active mutation!),
      2. Coherently calls children `u1, u2` into clean wires `w1, w2`,
      3. Applies node `v`'s controlled Bennett gate `W_v` with distinct phase `phi_v`,
      4. Coherently uncomputes `w2` and `w1` back to `|0>|0>` via `u2, u1`,
      5. Uncomputes `phi_pre` via `phi_pre_inv`. -/
inductive QNodeSpec (R : Type) (N : Nat) where
  | leaf (val : Bool) (phi phi_inv : Fin N → R)
  | node (u1 u2 : Nat) (op : Bool → Bool → Bool)
      (phi_pre phi_pre_inv phi_v phi_v_inv : Fin N → R)

/-- An abstract leveled coherent quantum catalytic DAG over `R` and `Fin N`. -/
structure QuantumCatDAG {R : Type} (ring : CommRingAmp R) (N : Nat) where
  level : Nat → Nat
  truth : Nat → Bool
  spec : Nat → QNodeSpec R N
  spec_valid : ∀ v,
    match spec v with
    | .leaf val phi phi_inv =>
        val = truth v ∧
        (∀ t : Fin N, ring.mul (phi_inv t) (phi t) = ring.one)
    | .node u1 u2 op phi_pre phi_pre_inv phi_v phi_v_inv =>
        level u1 < level v ∧
        level u2 < level v ∧
        op (truth u1) (truth u2) = truth v ∧
        (∀ t : Fin N, ring.mul (phi_pre_inv t) (phi_pre t) = ring.one) ∧
        (∀ t : Fin N, ring.mul (phi_v_inv t) (phi_v t) = ring.one)

/-- Execute the extended coherent workspace circuit for a single node `v` given a
    recursive child evaluator `recEval`. -/
def evalQNodeFull {R : Type} (ring : CommRingAmp R) {N : Nat}
    (recEval : Nat → QState R N → QState R N)
    (sp : QNodeSpec R N) (ψ : QState R N) : QState2 R N :=
  match sp with
  | .leaf val phi phi_inv =>
      embedW ring (bennettWrap ring val phi phi_inv ψ)
  | .node u1 u2 op phi_pre phi_pre_inv phi_v phi_v_inv =>
      let s0 := embedW ring ψ
      let s1 := liftPhaseCat ring phi_pre s0
      let s2 := liftOnW1 (recEval u1) s1
      let s3 := liftOnW2 (recEval u2) s2
      let s4 := liftOnOut (fun w1 w2 => bennettWrap ring (op w1 w2) phi_v phi_v_inv) s3
      let s5 := liftOnW2 (recEval u2) s4
      let s6 := liftOnW1 (recEval u1) s5
      liftPhaseCat ring phi_pre_inv s6

/-- Recursive `h`-level coherent quantum shared-catalyst DAG evaluator. -/
def evalQDAG {R : Type} (ring : CommRingAmp R) {N : Nat}
    (G : QuantumCatDAG ring N) : Nat → Nat → QState R N → QState R N
  | 0, v, ψ => projectW (evalQNodeFull ring (fun _ s => s) (G.spec v) ψ)
  | h + 1, v, ψ => projectW (evalQNodeFull ring (evalQDAG ring G h) (G.spec v) ψ)

/-- Extended workspace state before projecting `w1, w2` (used to verify zero
    amplitude leakage into garbage branches `(w1, w2) != (false, false)`). -/
def evalQDAGFull {R : Type} (ring : CommRingAmp R) {N : Nat}
    (G : QuantumCatDAG ring N) : Nat → Nat → QState R N → QState2 R N
  | 0, v, ψ => evalQNodeFull ring (fun _ s => s) (G.spec v) ψ
  | h + 1, v, ψ => evalQNodeFull ring (evalQDAG ring G h) (G.spec v) ψ

theorem evalQNodeFull_zero {R : Type} (ring : CommRingAmp R) {N : Nat}
    (recEval : Nat → QState R N → QState R N)
    (hRec0 : ∀ u, recEval u (zeroState ring) = zeroState ring)
    (sp : QNodeSpec R N) :
    evalQNodeFull ring recEval sp (zeroState ring) = fun _ _ _ _ _ => ring.zero := by
  cases sp with
  | leaf val phi phi_inv =>
    simp only [evalQNodeFull, bennettWrap_zero, embedW_zero]
  | node u1 u2 op phi_pre phi_pre_inv phi_v phi_v_inv =>
    have hStep0 : embedW ring (zeroState ring (N := N)) = fun _ _ _ _ _ => ring.zero :=
      embedW_zero ring
    have hPhase : ∀ (phi : Fin N → R), liftPhaseCat ring phi (fun _ _ _ _ _ => ring.zero) =
        fun _ _ _ _ _ => ring.zero := by
      intro phi; funext w1 w2 a out t; exact ring.mul_zero (phi t)
    have hW1 : ∀ u, liftOnW1 (recEval u) (fun _ _ _ _ _ => ring.zero) =
        fun _ _ _ _ _ => ring.zero := by
      intro u; funext w1 w2 a out t
      simp only [liftOnW1]
      exact congrFun (congrFun (congrFun (hRec0 u) a) w1) t
    have hW2 : ∀ u, liftOnW2 (recEval u) (fun _ _ _ _ _ => ring.zero) =
        fun _ _ _ _ _ => ring.zero := by
      intro u; funext w1 w2 a out t
      simp only [liftOnW2]
      exact congrFun (congrFun (congrFun (hRec0 u) a) w2) t
    have hOut : liftOnOut (fun w1 w2 => bennettWrap ring (op w1 w2) phi_v phi_v_inv)
        (fun _ _ _ _ _ => ring.zero) = fun _ _ _ _ _ => ring.zero := by
      funext w1 w2 a out t
      simp only [liftOnOut]
      exact congrFun (congrFun (congrFun (bennettWrap_zero ring (op w1 w2) phi_v phi_v_inv) a) out) t
    simp only [evalQNodeFull, hStep0, hPhase, hW1, hW2, hOut]

/-- **Main Coherent `h`-Level Quantum Shared-Catalyst DAG Amplification Theorem:**
    By induction on depth `h`, for ANY leveled quantum DAG `G`, ANY node `v` with
    `level v <= h`, ANY initial output bit `b0`, and ANY parent catalyst superposition
    `alpha : Fin N -> R`:
    1. Zero state is preserved (`evalQDAG G h v 0 = 0`),
    2. The full extended circuit returns `|0_w1>|0_w2>|0_a>|b0 ^^ truth(v)>|alpha>`
       with ZERO amplitude leakage on garbage wires `(w1, w2) != (0, 0)`, and
    3. `evalQDAG G h v (|0_a>|b0>|alpha>) = |0_a>|b0 ^^ truth(v)>|alpha>` — exact
       Boolean evaluation and exact phase-free restoration of the arbitrary superposition
       `alpha` across all `h` levels! -/
theorem evalQDAG_exact_and_phase_free {R : Type} (ring : CommRingAmp R) {N : Nat}
    (G : QuantumCatDAG ring N) :
    ∀ (h v : Nat), G.level v ≤ h →
      evalQDAG ring G h v (zeroState ring) = zeroState ring ∧
      ∀ (b0 : Bool) (alpha : Fin N → R),
        evalQDAGFull ring G h v (prodState ring false b0 alpha) =
          prodState2 ring false false false (xor b0 (G.truth v)) alpha ∧
        evalQDAG ring G h v (prodState ring false b0 alpha) =
          prodState ring false (xor b0 (G.truth v)) alpha
  | 0, v, hv => by
    have hspec := G.spec_valid v
    cases hsp : G.spec v with
    | leaf val phi phi_inv =>
      rw [hsp] at hspec
      rcases hspec with ⟨hval, hunit⟩
      constructor
      · simp only [evalQDAG, hsp, evalQNodeFull, bennettWrap_zero, embedW_zero]
        rfl
      · intro b0 alpha
        have hfull : evalQDAGFull ring G 0 v (prodState ring false b0 alpha) =
            prodState2 ring false false false (xor b0 (G.truth v)) alpha := by
          simp only [evalQDAGFull, hsp, evalQNodeFull]
          rw [bennettWrap_exact ring val phi phi_inv hunit b0 alpha, hval, embedW_prod]
        refine ⟨hfull, ?_⟩
        simp only [evalQDAG]
        change projectW (evalQDAGFull ring G 0 v (prodState ring false b0 alpha)) = _
        rw [hfull]
        funext a out t
        simp [projectW, prodState2, prodState]
    | node u1 u2 op phi_pre phi_pre_inv phi_v phi_v_inv =>
      rw [hsp] at hspec
      omega
  | h + 1, v, hv => by
    have hspec := G.spec_valid v
    cases hsp : G.spec v with
    | leaf val phi phi_inv =>
      rw [hsp] at hspec
      rcases hspec with ⟨hval, hunit⟩
      constructor
      · simp only [evalQDAG, hsp, evalQNodeFull, bennettWrap_zero, embedW_zero]
        rfl
      · intro b0 alpha
        have hfull : evalQDAGFull ring G (h + 1) v (prodState ring false b0 alpha) =
            prodState2 ring false false false (xor b0 (G.truth v)) alpha := by
          simp only [evalQDAGFull, hsp, evalQNodeFull]
          rw [bennettWrap_exact ring val phi phi_inv hunit b0 alpha, hval, embedW_prod]
        refine ⟨hfull, ?_⟩
        simp only [evalQDAG]
        change projectW (evalQDAGFull ring G (h + 1) v (prodState ring false b0 alpha)) = _
        rw [hfull]
        funext a out t
        simp [projectW, prodState2, prodState]
    | node u1 u2 op phi_pre phi_pre_inv phi_v phi_v_inv =>
      rw [hsp] at hspec
      rcases hspec with ⟨hu1_lt, hu2_lt, hop, hpre_unit, hv_unit⟩
      have hu1_le : G.level u1 ≤ h := by omega
      have hu2_le : G.level u2 ≤ h := by omega
      have ih1 := evalQDAG_exact_and_phase_free ring G h u1 hu1_le
      have ih2 := evalQDAG_exact_and_phase_free ring G h u2 hu2_le
      constructor
      · simp only [evalQDAG, hsp, evalQNodeFull]
        have hStep0 : embedW ring (zeroState ring (N := N)) = fun _ _ _ _ _ => ring.zero :=
          embedW_zero ring
        have hPhase : ∀ (phi : Fin N → R), liftPhaseCat ring phi (fun _ _ _ _ _ => ring.zero) =
            fun _ _ _ _ _ => ring.zero := by
          intro phi; funext w1 w2 a out t; exact ring.mul_zero (phi t)
        have hW1 : liftOnW1 (evalQDAG ring G h u1) (fun _ _ _ _ _ => ring.zero) =
            fun _ _ _ _ _ => ring.zero := by
          funext w1 w2 a out t
          simp only [liftOnW1]
          exact congrFun (congrFun (congrFun ih1.1 a) w1) t
        have hW2 : liftOnW2 (evalQDAG ring G h u2) (fun _ _ _ _ _ => ring.zero) =
            fun _ _ _ _ _ => ring.zero := by
          funext w1 w2 a out t
          simp only [liftOnW2]
          exact congrFun (congrFun (congrFun ih2.1 a) w2) t
        have hOut : liftOnOut (fun w1 w2 => bennettWrap ring (op w1 w2) phi_v phi_v_inv)
            (fun _ _ _ _ _ => ring.zero) = fun _ _ _ _ _ => ring.zero := by
          funext w1 w2 a out t
          simp only [liftOnOut]
          exact congrFun (congrFun (congrFun (bennettWrap_zero ring (op w1 w2) phi_v phi_v_inv) a) out) t
        rw [hStep0, hPhase phi_pre, hW1, hW2, hOut, hW2, hW1, hPhase phi_pre_inv]
        rfl
      · intro b0 alpha
        have hfull : evalQDAGFull ring G (h + 1) v (prodState ring false b0 alpha) =
            prodState2 ring false false false (xor b0 (G.truth v)) alpha := by
          simp only [evalQDAGFull, hsp, evalQNodeFull]
          rw [embedW_prod, liftPhaseCat_prod]
          rw [liftOnW1_prod ring (evalQDAG ring G h u1) (G.truth u1) ih1.1
            (fun b a => (ih1.2 b a).2)]
          rw [liftOnW2_prod ring (evalQDAG ring G h u2) (G.truth u2) ih2.1
            (fun b a => (ih2.2 b a).2)]
          rw [liftOnOut_bennett_prod ring op phi_v phi_v_inv hv_unit]
          rw [liftOnW2_prod ring (evalQDAG ring G h u2) (G.truth u2) ih2.1
            (fun b a => (ih2.2 b a).2)]
          rw [liftOnW1_prod ring (evalQDAG ring G h u1) (G.truth u1) ih1.1
            (fun b a => (ih1.2 b a).2)]
          rw [liftPhaseCat_prod]
          have h1 : xor (xor false (G.truth u1)) (G.truth u1) = false := by
            cases G.truth u1 <;> rfl
          have h2 : xor (xor false (G.truth u2)) (G.truth u2) = false := by
            cases G.truth u2 <;> rfl
          have h3 : op (xor false (G.truth u1)) (xor false (G.truth u2)) = G.truth v := by
            simp only [Bool.false_xor]
            exact hop
          have hscale : scaleVec ring phi_pre_inv (scaleVec ring phi_pre alpha) = alpha := by
            funext t
            simp only [scaleVec]
            rw [← ring.mul_assoc, hpre_unit t, ring.one_mul]
          rw [h1, h2, h3, hscale]
        refine ⟨hfull, ?_⟩
        simp only [evalQDAG]
        change projectW (evalQDAGFull ring G (h + 1) v (prodState ring false b0 alpha)) = _
        rw [hfull]
        funext a out t
        simp [projectW, prodState2, prodState]

/-- Corollary: garbage wire branches `(w1, w2) != (false, false)` have identically zero amplitude. -/
theorem evalQDAG_garbage_zero {R : Type} (ring : CommRingAmp R) {N : Nat}
    (G : QuantumCatDAG ring N) (h v : Nat) (hv : G.level v ≤ h)
    (b0 : Bool) (alpha : Fin N → R) (w1 w2 a out : Bool) (t : Fin N)
    (hgarb : ¬ (w1 = false ∧ w2 = false)) :
    evalQDAGFull ring G h v (prodState ring false b0 alpha) w1 w2 a out t = ring.zero := by
  rw [(evalQDAG_exact_and_phase_free ring G h v hv).2 b0 alpha |>.1]
  have hnot : ¬ (w1 = false ∧ w2 = false ∧ a = false ∧ out = xor b0 (G.truth v)) :=
    fun ⟨hw1, hw2, _, _⟩ => hgarb ⟨hw1, hw2⟩
  simp [prodState2, hnot]

/-! Concrete Non-Vacuous Depth-3 Quantum DAG Witness (`GaussInt`, `N = 4`, 2 catalyst qubits) -/

/-- Six distinct non-constant `GaussInt` unit-phase families on `Fin 4`
    (all using `{1, -1, i, -i}`). -/
def phiNode0 : Fin 4 → GaussInt
  | ⟨0, _⟩ => gOne | ⟨1, _⟩ => gI | ⟨2, _⟩ => gNegOne | ⟨3, _⟩ => gNegI
def phiNode0Inv : Fin 4 → GaussInt
  | ⟨0, _⟩ => gOne | ⟨1, _⟩ => gNegI | ⟨2, _⟩ => gNegOne | ⟨3, _⟩ => gI

def phiNode1 : Fin 4 → GaussInt
  | ⟨0, _⟩ => gNegOne | ⟨1, _⟩ => gOne | ⟨2, _⟩ => gI | ⟨3, _⟩ => gNegI
def phiNode1Inv : Fin 4 → GaussInt
  | ⟨0, _⟩ => gNegOne | ⟨1, _⟩ => gOne | ⟨2, _⟩ => gNegI | ⟨3, _⟩ => gI

def phiNode2 : Fin 4 → GaussInt
  | ⟨0, _⟩ => gI | ⟨1, _⟩ => gNegI | ⟨2, _⟩ => gOne | ⟨3, _⟩ => gNegOne
def phiNode2Inv : Fin 4 → GaussInt
  | ⟨0, _⟩ => gNegI | ⟨1, _⟩ => gI | ⟨2, _⟩ => gOne | ⟨3, _⟩ => gNegOne

def phiNode3 : Fin 4 → GaussInt
  | ⟨0, _⟩ => gNegI | ⟨1, _⟩ => gNegOne | ⟨2, _⟩ => gI | ⟨3, _⟩ => gOne
def phiNode3Inv : Fin 4 → GaussInt
  | ⟨0, _⟩ => gI | ⟨1, _⟩ => gNegOne | ⟨2, _⟩ => gNegI | ⟨3, _⟩ => gOne

def phiNode4 : Fin 4 → GaussInt
  | ⟨0, _⟩ => gOne | ⟨1, _⟩ => gNegOne | ⟨2, _⟩ => gNegI | ⟨3, _⟩ => gI
def phiNode4Inv : Fin 4 → GaussInt
  | ⟨0, _⟩ => gOne | ⟨1, _⟩ => gNegOne | ⟨2, _⟩ => gI | ⟨3, _⟩ => gNegI

def phiNode5 : Fin 4 → GaussInt
  | ⟨0, _⟩ => gI | ⟨1, _⟩ => gOne | ⟨2, _⟩ => gNegOne | ⟨3, _⟩ => gNegI
def phiNode5Inv : Fin 4 → GaussInt
  | ⟨0, _⟩ => gNegI | ⟨1, _⟩ => gOne | ⟨2, _⟩ => gNegOne | ⟨3, _⟩ => gI

def witnessQLevel : Nat → Nat
  | 0 => 0
  | 1 => 0
  | 2 => 1
  | 3 => 1
  | 4 => 2
  | 5 => 3
  | _ => 0

def witnessQTruth : Nat → Bool
  | 0 => true
  | 1 => false
  | 2 => true
  | 3 => false
  | 4 => true
  | 5 => true
  | _ => false

def witnessQSpec : Nat → QNodeSpec GaussInt 4
  | 0 => .leaf true phiNode0 phiNode0Inv
  | 1 => .leaf false phiNode1 phiNode1Inv
  | 2 => .node 0 1 xor phiNode1 phiNode1Inv phiNode2 phiNode2Inv
  | 3 => .node 0 1 and phiNode2 phiNode2Inv phiNode3 phiNode3Inv
  | 4 => .node 2 3 or phiNode3 phiNode3Inv phiNode4 phiNode4Inv
  | 5 => .node 4 3 xor phiNode0 phiNode0Inv phiNode5 phiNode5Inv
  | _ => .leaf false phiNode0 phiNode0Inv

def witnessQDAG : QuantumCatDAG gaussRing 4 where
  level := witnessQLevel
  truth := witnessQTruth
  spec := witnessQSpec
  spec_valid := by
    intro v
    match v with
    | 0 =>
      refine ⟨rfl, fun t => ?_⟩
      match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
    | 1 =>
      refine ⟨rfl, fun t => ?_⟩
      match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
    | 2 =>
      refine ⟨by decide, by decide, rfl, fun t => ?_, fun t => ?_⟩
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
    | 3 =>
      refine ⟨by decide, by decide, rfl, fun t => ?_, fun t => ?_⟩
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
    | 4 =>
      refine ⟨by decide, by decide, rfl, fun t => ?_, fun t => ?_⟩
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
    | 5 =>
      refine ⟨by decide, by decide, rfl, fun t => ?_, fun t => ?_⟩
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
      · match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl
    | _ + 6 =>
      refine ⟨rfl, fun t => ?_⟩
      match t with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => rfl

/-- **Non-Vacuous Depth-3 Quantum DAG Witness:**
    All 6 node phase families are strictly non-constant, and for EVERY 2-qubit
    Gaussian-integer catalyst superposition `alpha : Fin 4 -> GaussInt` and initial
    bit `b0`, depth-3 coherent evaluation computes root truth `true` and restores
    `alpha` identically with zero phase distortion. -/
theorem witnessQDAG_depth3_exact (b0 : Bool) (alpha : Fin 4 → GaussInt) :
    phiNode0 ⟨0, by decide⟩ ≠ phiNode0 ⟨1, by decide⟩ ∧
    phiNode2 ⟨0, by decide⟩ ≠ phiNode2 ⟨1, by decide⟩ ∧
    phiNode5 ⟨0, by decide⟩ ≠ phiNode5 ⟨2, by decide⟩ ∧
    evalQDAG gaussRing witnessQDAG 3 5 (prodState gaussRing false b0 alpha) =
      prodState gaussRing false (xor b0 true) alpha :=
  ⟨by decide, by decide, by decide,
    ((evalQDAG_exact_and_phase_free gaussRing witnessQDAG 3 5 (Nat.le_refl 3)).2 b0 alpha).2⟩


/-! ==========================================================================
    SECTION 3: BOUNDED-ERROR BQCSPACE AMPLIFICATION BUDGET INVARIANCE &
               EXACT QCSPACE/BQCSPACE PRODUCT AMPLIFICATION THRESHOLD
    ========================================================================== -/

/-- Total log2 call-count exponent across `h` recursion levels when each level makes
    at most `2^{k0 * s_free}` calls: `h * (k0 * s_free) = k0 * (h * s_free)`. -/
theorem bqcspace_call_bound_exponent (h k0 s_free : Nat) :
    h * (k0 * s_free) = k0 * (h * s_free) := by
  rw [← Nat.mul_assoc, Nat.mul_comm h k0, Nat.mul_assoc]

/-- **Bounded-Error Union-Bound Sufficiency:**
    If total calls are `N_calls = 2^E` (`E = k0 * (h * s_free) >= 2`) and each block
    is coherently amplified to error `eps_0 = 2^{-(m * E)}` (`m >= 2`), then
    `3 * N_calls <= 2^{m * E}` (so total error `N_calls * eps_0 <= 1/3`). -/
theorem bqcspace_error_budget_sufficient (h k0 s_free m : Nat)
    (hm : 2 ≤ m) (hE : 2 ≤ k0 * (h * s_free)) :
    3 * (2 ^ (k0 * (h * s_free))) ≤ 2 ^ (m * (k0 * (h * s_free))) := by
  generalize k0 * (h * s_free) = E at hE ⊢
  have h1 : 2 * E ≤ m * E := Nat.mul_le_mul_right E hm
  have h2 : E + 2 ≤ 2 * E := by omega
  have h3 : E + 2 ≤ m * E := Nat.le_trans h2 h1
  have hpow : 2 ^ (E + 2) ≤ 2 ^ (m * E) := Nat.pow_le_pow_right (by decide) h3
  have hsplit : 2 ^ (E + 2) = 4 * 2 ^ E := by
    rw [Nat.pow_add, Nat.mul_comm]
  omega

/-- **Bounded-Error `BQCSPACE` Amplification Budget Invariance Lemma:**
    Amplifying each `BQCSPACE(B^a, B^c)` block down to error `eps_0 = 2^{-m * h * k0 * s_free}`
    adds `m * (h * (k0 * s_free))` clean amplification qubits on top of the `h * s_free`
    recursion stack, yielding total clean space `(1 + m * k0) * (h * s_free)` -- a pure
    constant factor `(1 + m * k0)` multiplying `h * s_free`, preserving the asymptotic
    exponent identically! -/
theorem bqcspace_amplification_budget_invariance (h k0 s_free m : Nat) :
    h * s_free + m * (h * (k0 * s_free)) = (1 + m * k0) * (h * s_free) := by
  have h1 : m * (h * (k0 * s_free)) = (m * k0) * (h * s_free) := by
    rw [bqcspace_call_bound_exponent h k0 s_free, ← Nat.mul_assoc]
  rw [h1, Nat.add_mul, Nat.one_mul]

/-- Legal-block sub-square-root achievability predicate (cleared integer denominators):
    There exists a rational block exponent `beta = p / q` with `0 <= beta <= 1`
    such that BOTH the clean stack exponent `1 - beta + beta*(a/d)` and the
    catalytic register exponent `beta*(c/d)` are strictly below `1/2`. -/
def SubSqrtAchievable (d a c : Nat) : Prop :=
  ∃ p q : Nat, 0 < q ∧ p ≤ q ∧
    2 * ((q - p) * d + p * a) < q * d ∧
    2 * (p * c) < q * d

/-- **Exact & Bounded-Error `QCSPACE`/`BQCSPACE` Product Amplification Threshold:**
    Sub-square-root quantum space (`< T^{1/2}`) with legal block size `B <= T` is
    achievable IF AND ONLY IF BOTH `a < 1/2` (`2 * a < d`) AND `a + c < 1` (`a + c < d`).
    (Because `bqcspace_amplification_budget_invariance` multiplies `h * B^a` by only the
    constant `1 + m * k0`, the identical threshold governs both exact `QCSPACE` and
    bounded-error `BQCSPACE`.) -/
theorem qcspace_amplification_iff (d a c : Nat) (hd : 0 < d) :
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
          q * (2 * a) = 2 * (q * a) := by rw [Nat.mul_left_comm]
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
    · refine ⟨1, 1, by omega, by omega, ?_, ?_⟩
      · simp only [Nat.sub_self, Nat.zero_mul, Nat.zero_add, Nat.one_mul]
        exact h2a
      · simp only [Nat.one_mul]
        omega

/-- Williams / Cook-Mertz hyperbola invariance (`a + c = d` locks optimal exponent at `1/2`). -/
theorem qcspace_williams_hyperbola_locked (d a c : Nat) (hsum : a + c = d) (hca : a ≤ c) :
    2 * c = d - a + c := by
  omega

/-- Concrete `QCSPACE`/`BQCSPACE` Witness 1: `(a = 1/4, c = 5/8)` amplifies to `5/11 < 1/2`. -/
theorem qcspace_witness_quarter_five_eighths :
    let d := 8
    let a := 2
    let c := 5
    let D_opt := d - a + c
    2 * c > d ∧ D_opt = 11 ∧ d ≤ D_opt ∧ 2 * c < D_opt ∧ SubSqrtAchievable d a c := by
  refine ⟨by decide, rfl, by decide, by decide, ?_⟩
  exact (qcspace_amplification_iff 8 2 5 (by decide)).mpr ⟨by decide, by decide⟩

/-- Concrete `QCSPACE`/`BQCSPACE` Witness 2: `(a = 0, c = 9/10)` amplifies to `9/19 < 1/2`. -/
theorem qcspace_witness_zero_nine_tenths :
    let d := 10
    let a := 0
    let c := 9
    let D_opt := d - a + c
    2 * c > d ∧ D_opt = 19 ∧ d ≤ D_opt ∧ 2 * c < D_opt ∧ SubSqrtAchievable d a c := by
  refine ⟨by decide, rfl, by decide, by decide, ?_⟩
  exact (qcspace_amplification_iff 10 0 9 (by decide)).mpr ⟨by decide, by decide⟩

end Wall2N17
