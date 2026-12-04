-- SPDX-License-Identifier: Apache-2.0
import TheoryBridge.CommRing

/-!
# Deliverable 1: Exact Model Audit Formalization (`TheoryBridge.ModelAudit`)

Machine-checks the exact elementary-shear group mechanics of Vinciguerra Def. 2.2
over an arbitrary commutative ring `CRing R` (zero Mathlib, zero `sorry`, zero `native_decide`):

1. `signed_swap_three_shears`: 3 elementary shears implement `(a, b) ↦ (-b, a)`.
2. `diag_scale_four_shears`: 4 elementary shears (Whitehead decomposition) implement
   `diag(c, c⁻¹)` for ANY unit `c * cinv = 1` over ANY `CRing R`.
3. `diag_scale_three_shears_impossible`: NO 3-shear linear product `U(α) L(β) U(γ)` or
   `L(α) U(β) L(γ)` can implement `diag(c, cinv)` unless `c = 1 ∧ cinv = 1`.
4. `bare_swap_impossible_char_ne_two`: every finite product of 2×2 elementary linear shears
   has determinant `1`, so the bare swap `(a, b) ↦ (b, a)` (determinant `-1`) is UNREACHABLE
   whenever `(1 : R) + 1 ≠ 0`.
5. `nonlinear_cycle_degree_obstruction`: ANY directed cycle of polynomial shears whose
   degree product is `≥ 2` reachable from a degree `≥ 1` input-accessed register makes a
   finite-degree polynomial lift in `K[z₁,…,z_{m²}]` impossible (`False`), proving why
   Vinciguerra §4.4 / Thm. 5.2 breaks for nonlinear-cycle tame programs and must fall back
   to `K[z]/(z)^{N+1}` (`Θ(r m^{2N})` scalars).
6. `matrix_lift_scalar_identities`: exact `Nat` binomial register-count identities comparing
   Vinciguerra `r = 3, 4` against the non-triangular weighted-homogeneous `w = (1, 1, 2)` lift.
-/

namespace TheoryBridge

universe u

/-! ## 1. Elementary Linear Shears on 2 Work Registers over Any `CRing R` -/

/-- An elementary linear shear on 2 work registers `(r₁, r₂)`:
  * `shear1 c`: `r₁ ← r₁ + c * r₂` (0 input accesses)
  * `shear2 c`: `r₂ ← r₂ + c * r₁` (0 input accesses) -/
inductive ElemShear2 (R : Type u) where
  | shear1 (c : R) : ElemShear2 R
  | shear2 (c : R) : ElemShear2 R

def ElemShear2.exec {R : Type u} [CRing R] (st : R × R) : ElemShear2 R → R × R
  | .shear1 c => (st.1 + c * st.2, st.2)
  | .shear2 c => (st.1, st.2 + c * st.1)

def execShears2 {R : Type u} [CRing R] : List (ElemShear2 R) → R × R → R × R
  | [], st => st
  | s :: rest, st => execShears2 rest (s.exec st)

/-- 3 elementary shears implement the determinant-+1 signed swap `(a, b) ↦ (-b, a)`. -/
def signedSwapProg {R : Type u} [CRing R] : List (ElemShear2 R) :=
  [.shear1 (-(1 : R)), .shear2 (1 : R), .shear1 (-(1 : R))]

theorem signed_swap_three_shears {R : Type u} [CRing R] (a b : R) :
    execShears2 signedSwapProg (a, b) = (-b, a) := by
  simp only [signedSwapProg, execShears2, ElemShear2.exec]
  have h1 : b + 1 * (a + -(1 : R) * b) = a := by
    rw [CRing.one_mul, CRing.neg_mul, CRing.one_mul, CRing.add_comm a (-b),
        ← CRing.add_assoc, CRing.add_neg, CRing.zero_add]
  have h2 : (a + -(1 : R) * b) + -(1 : R) * (b + 1 * (a + -(1 : R) * b)) = -b := by
    rw [h1, CRing.neg_mul, CRing.one_mul, CRing.neg_mul, CRing.one_mul,
        CRing.add_comm a (-b), CRing.add_assoc, CRing.add_neg, CRing.add_zero]
  exact Prod.ext h2 h1

/-- 4 elementary shears (Whitehead decomposition) implement `diag(c, c⁻¹)` whenever `c * cinv = 1`. -/
def diagScaleProg {R : Type u} [CRing R] (c cinv : R) : List (ElemShear2 R) :=
  [.shear1 (1 + -cinv), .shear2 (-(1 : R)), .shear1 (1 + -c), .shear2 cinv]

theorem diag_scale_four_shears {R : Type u} [CRing R] (c cinv a b : R)
    (hinv : c * cinv = 1) :
    execShears2 (diagScaleProg c cinv) (a, b) = (c * a, cinv * b) := by
  simp only [diagScaleProg, execShears2, ElemShear2.exec]
  -- Step 1: a1 = a + (1 - cinv) * b, b1 = b
  -- Step 2: b2 = b - a1 = -a + cinv * b
  have hb2 : b + -(1 : R) * (a + (1 + -cinv) * b) = -a + cinv * b := by
    rw [CRing.neg_mul, CRing.one_mul, CRing.right_distrib, CRing.one_mul,
        CRing.neg_mul, CRing.neg_add_rev, CRing.neg_add_rev, CRing.neg_neg]
    calc
      b + (-a + (-b + cinv * b))
          = (b + (-b)) + (-a + cinv * b) := by
            rw [← CRing.add_assoc, CRing.add_comm b (-a), CRing.add_assoc (-a) b (-b + cinv * b),
                ← CRing.add_assoc b (-b) (cinv * b), CRing.add_comm (-a) ((b + -b) + cinv * b),
                CRing.add_assoc (b + -b) (cinv * b) (-a), CRing.add_comm (cinv * b) (-a)]
      _ = 0 + (-a + cinv * b) := by rw [CRing.add_neg]
      _ = -a + cinv * b := CRing.zero_add _
  -- Step 3: a3 = a1 + (1 - c) * b2 = c * a
  have ha3 : (a + (1 + -cinv) * b) + (1 + -c) * (-a + cinv * b) = c * a := by
    have hmul : (1 + -c) * (-a + cinv * b) =
        (-a + c * a) + (cinv * b + -(1 : R) * b) := by
      rw [CRing.left_distrib, CRing.right_distrib, CRing.right_distrib,
          CRing.one_mul, CRing.one_mul, CRing.neg_mul, CRing.mul_neg, CRing.neg_neg,
          CRing.neg_mul, ← CRing.mul_assoc, hinv, CRing.neg_mul, CRing.one_mul]
    rw [hmul, CRing.right_distrib, CRing.one_mul, CRing.neg_mul, CRing.neg_mul, CRing.one_mul]
    calc
      (a + (b + -(cinv * b))) + ((-a + c * a) + (cinv * b + -b))
          = ((a + -a) + c * a) + ((b + -b) + (-(cinv * b) + cinv * b)) := by
            -- Flatten and rearrange purely via assoc/comm
            have hA : (a + (b + -(cinv * b))) + ((-a + c * a) + (cinv * b + -b))
                    = (a + (-a + c * a)) + ((b + -(cinv * b)) + (cinv * b + -b)) := by
              rw [CRing.add_assoc a (b + -(cinv * b)),
                  ← CRing.add_assoc (b + -(cinv * b)) (-a + c * a) (cinv * b + -b),
                  CRing.add_comm (b + -(cinv * b)) (-a + c * a),
                  CRing.add_assoc (-a + c * a) (b + -(cinv * b)) (cinv * b + -b),
                  ← CRing.add_assoc a (-a + c * a)]
            have hB : (b + -(cinv * b)) + (cinv * b + -b)
                    = (b + -b) + (-(cinv * b) + cinv * b) := by
              rw [CRing.add_assoc b (-(cinv * b)) (cinv * b + -b),
                  ← CRing.add_assoc (-(cinv * b)) (cinv * b) (-b),
                  CRing.add_comm (-(cinv * b) + cinv * b) (-b),
                  ← CRing.add_assoc b (-b) (-(cinv * b) + cinv * b)]
            rw [hA, hB, ← CRing.add_assoc a (-a) (c * a)]
      _ = (0 + c * a) + (0 + 0) := by
            rw [CRing.add_neg, CRing.add_neg, CRing.neg_add]
      _ = c * a := by rw [CRing.zero_add, CRing.add_zero, CRing.add_zero]
  -- Step 4: b4 = b2 + cinv * a3 = cinv * b
  have hb4 : (-a + cinv * b) + cinv * (c * a) = cinv * b := by
    have hca : cinv * (c * a) = a := by
      rw [← CRing.mul_assoc, CRing.mul_comm cinv c, hinv, CRing.one_mul]
    rw [hca, CRing.add_comm (-a) (cinv * b), CRing.add_assoc, CRing.neg_add, CRing.add_zero]
  rw [hb2, ha3, hb4]

/-! ## 2. 2×2 Matrix Representation, Determinant = 1, & Impossibility Proofs -/

structure Mat2 (R : Type u) where
  a : R
  b : R
  c : R
  d : R

def Mat2.mul {R : Type u} [CRing R] (M N : Mat2 R) : Mat2 R :=
  ⟨M.a * N.a + M.b * N.c, M.a * N.b + M.b * N.d,
   M.c * N.a + M.d * N.c, M.c * N.b + M.d * N.d⟩

def Mat2.det {R : Type u} [CRing R] (M : Mat2 R) : R :=
  M.a * M.d + -(M.b * M.c)

def Mat2.id {R : Type u} [CRing R] : Mat2 R := ⟨1, 0, 0, 1⟩
def Mat2.U {R : Type u} [CRing R] (α : R) : Mat2 R := ⟨1, α, 0, 1⟩
def Mat2.L {R : Type u} [CRing R] (β : R) : Mat2 R := ⟨1, 0, β, 1⟩
def Mat2.diag {R : Type u} [CRing R] (c cinv : R) : Mat2 R := ⟨c, 0, 0, cinv⟩
def Mat2.bareSwap {R : Type u} [CRing R] : Mat2 R := ⟨0, 1, 1, 0⟩

def ElemShear2.toMat {R : Type u} [CRing R] : ElemShear2 R → Mat2 R
  | .shear1 α => Mat2.U α
  | .shear2 β => Mat2.L β

/-- Cumulative 2×2 matrix of a sequence of elementary shears (left-to-right state order). -/
def progMat2 {R : Type u} [CRing R] : List (ElemShear2 R) → Mat2 R
  | [] => Mat2.id
  | s :: rest => Mat2.mul (progMat2 rest) s.toMat

theorem Mat2.det_mul_U {R : Type u} [CRing R] (M : Mat2 R) (α : R) :
    (Mat2.mul M (Mat2.U α)).det = M.det := by
  simp only [Mat2.mul, Mat2.U, Mat2.det, CRing.mul_one, CRing.mul_zero, CRing.add_zero]
  rw [CRing.left_distrib, CRing.right_distrib, CRing.neg_add_rev]
  have hcancel : M.a * (M.c * α) + -(M.a * α * M.c) = 0 := by
    have heq : M.a * (M.c * α) = M.a * α * M.c := by
      rw [CRing.mul_comm M.c α, ← CRing.mul_assoc]
    rw [heq, CRing.add_neg]
  calc
    (M.a * (M.c * α) + M.a * M.d) + (-(M.a * α * M.c) + -(M.b * M.c))
        = (M.a * (M.c * α) + -(M.a * α * M.c)) + (M.a * M.d + -(M.b * M.c)) := by
          rw [CRing.add_assoc (M.a * (M.c * α)) (M.a * M.d),
              ← CRing.add_assoc (M.a * M.d) (-(M.a * α * M.c)) (-(M.b * M.c)),
              CRing.add_comm (M.a * M.d) (-(M.a * α * M.c)),
              CRing.add_assoc (-(M.a * α * M.c)) (M.a * M.d) (-(M.b * M.c)),
              ← CRing.add_assoc]
    _ = 0 + (M.a * M.d + -(M.b * M.c)) := by rw [hcancel]
    _ = M.a * M.d + -(M.b * M.c) := CRing.zero_add _

theorem Mat2.det_mul_L {R : Type u} [CRing R] (M : Mat2 R) (β : R) :
    (Mat2.mul M (Mat2.L β)).det = M.det := by
  simp only [Mat2.mul, Mat2.L, Mat2.det, CRing.mul_one, CRing.mul_zero, CRing.zero_add]
  rw [CRing.right_distrib, CRing.left_distrib, CRing.neg_add_rev]
  have hcancel : M.b * β * M.d + -(M.b * (M.d * β)) = 0 := by
    have heq : M.b * (M.d * β) = M.b * β * M.d := by
      rw [CRing.mul_comm M.d β, ← CRing.mul_assoc]
    rw [heq, CRing.add_neg]
  calc
    (M.a * M.d + M.b * β * M.d) + (-(M.b * M.c) + -(M.b * (M.d * β)))
        = (M.a * M.d + -(M.b * M.c)) + (M.b * β * M.d + -(M.b * (M.d * β))) := by
          rw [CRing.add_assoc (M.a * M.d) (M.b * β * M.d),
              ← CRing.add_assoc (M.b * β * M.d) (-(M.b * M.c)) (-(M.b * (M.d * β))),
              CRing.add_comm (M.b * β * M.d) (-(M.b * M.c)),
              CRing.add_assoc (-(M.b * M.c)) (M.b * β * M.d) (-(M.b * (M.d * β))),
              ← CRing.add_assoc]
    _ = (M.a * M.d + -(M.b * M.c)) + 0 := by rw [hcancel]
    _ = M.a * M.d + -(M.b * M.c) := CRing.add_zero _

/-- Every finite sequence of 2×2 elementary shears has determinant `1`. -/
theorem progMat2_det_eq_one {R : Type u} [CRing R] (prog : List (ElemShear2 R)) :
    (progMat2 prog).det = 1 := by
  induction prog with
  | nil =>
    simp only [progMat2, Mat2.id, Mat2.det, CRing.mul_one, CRing.mul_zero, CRing.neg_zero,
               CRing.add_zero]
  | cons s rest ih =>
    cases s with
    | shear1 α =>
      change (Mat2.mul (progMat2 rest) (Mat2.U α)).det = 1
      rw [Mat2.det_mul_U, ih]
    | shear2 β =>
      change (Mat2.mul (progMat2 rest) (Mat2.L β)).det = 1
      rw [Mat2.det_mul_L, ih]

/-- **Bare Coordinate Swap Impossibility (`char ≠ 2`):**
    No finite sequence of elementary linear shears can produce the bare swap `(a, b) ↦ (b, a)`
    in any commutative ring where `1 + 1 ≠ 0`. -/
theorem bare_swap_impossible_char_ne_two {R : Type u} [CRing R]
    (h2 : (1 : R) + 1 ≠ 0) (prog : List (ElemShear2 R)) :
    progMat2 prog ≠ Mat2.bareSwap := by
  intro heq
  have hdet := congrArg Mat2.det heq
  rw [progMat2_det_eq_one] at hdet
  simp only [Mat2.bareSwap, Mat2.det, CRing.mul_zero, CRing.mul_one, CRing.zero_add] at hdet
  -- Now hdet : 1 = -(1 : R), so 1 + 1 = 0!
  have hzero : (1 : R) + 1 = 0 := by
    calc
      (1 : R) + 1 = (1 : R) + (-(1 : R)) := by rw [← hdet]
      _ = 0 := CRing.add_neg 1
  exact h2 hzero

/-- **3-Shear Diagonal Scaling Impossibility:**
    Neither `U(α) L(β) U(γ)` nor `L(α) U(β) L(γ)` can equal `diag(c, cinv)` unless `c = 1 ∧ cinv = 1`.
    Hence `diag(c, c⁻¹)` for `c ≠ 1` strictly requires ≥ 4 elementary shears (matching `diag_scale_four_shears`). -/
theorem diag_scale_three_shears_impossible {R : Type u} [CRing R] (α β γ c cinv : R) :
    (Mat2.mul (Mat2.mul (Mat2.U α) (Mat2.L β)) (Mat2.U γ) = Mat2.diag c cinv → c = 1 ∧ cinv = 1) ∧
    (Mat2.mul (Mat2.mul (Mat2.L α) (Mat2.U β)) (Mat2.L γ) = Mat2.diag c cinv → c = 1 ∧ cinv = 1) := by
  constructor
  · intro h
    have hc : (Mat2.mul (Mat2.mul (Mat2.U α) (Mat2.L β)) (Mat2.U γ)).c = (Mat2.diag c cinv).c :=
      congrArg Mat2.c h
    have ha : (Mat2.mul (Mat2.mul (Mat2.U α) (Mat2.L β)) (Mat2.U γ)).a = (Mat2.diag c cinv).a :=
      congrArg Mat2.a h
    have hd : (Mat2.mul (Mat2.mul (Mat2.U α) (Mat2.L β)) (Mat2.U γ)).d = (Mat2.diag c cinv).d :=
      congrArg Mat2.d h
    simp only [Mat2.mul, Mat2.U, Mat2.L, Mat2.diag, CRing.one_mul, CRing.mul_one,
               CRing.mul_zero, CRing.add_zero, CRing.zero_add] at hc ha hd
    rw [hc, CRing.mul_zero, CRing.add_zero] at ha
    rw [hc, CRing.zero_mul, CRing.zero_add] at hd
    exact ⟨ha.symm, hd.symm⟩
  · intro h
    have hb : (Mat2.mul (Mat2.mul (Mat2.L α) (Mat2.U β)) (Mat2.L γ)).b = (Mat2.diag c cinv).b :=
      congrArg Mat2.b h
    have ha : (Mat2.mul (Mat2.mul (Mat2.L α) (Mat2.U β)) (Mat2.L γ)).a = (Mat2.diag c cinv).a :=
      congrArg Mat2.a h
    have hd : (Mat2.mul (Mat2.mul (Mat2.L α) (Mat2.U β)) (Mat2.L γ)).d = (Mat2.diag c cinv).d :=
      congrArg Mat2.d h
    simp only [Mat2.mul, Mat2.U, Mat2.L, Mat2.diag, CRing.one_mul, CRing.mul_one,
               CRing.mul_zero, CRing.add_zero, CRing.zero_add] at hb ha hd
    rw [hb, CRing.zero_mul, CRing.add_zero] at ha
    rw [hb, CRing.mul_zero, CRing.zero_add] at hd
    exact ⟨ha.symm, hd.symm⟩

/-! ## 3. Matrix-Lift Obstruction for Nonlinear Shear Cycles & Exact Scalar Counts -/

/-- Auxiliary chain multiplication along a path of shear-degree lower bounds. -/
def prodExps : List Nat → Nat
  | [] => 1
  | e :: rest => e * prodExps rest

theorem prodExps_ge_one (es : List Nat) (hge1 : ∀ e ∈ es, 1 ≤ e) : 1 ≤ prodExps es := by
  induction es with
  | nil => exact Nat.le_refl 1
  | cons e rest ih =>
    have he1 : 1 ≤ e := hge1 e (List.Mem.head _)
    have hr1 : 1 ≤ prodExps rest := ih (fun x hx => hge1 x (List.Mem.tail _ hx))
    have hmul : 1 * 1 ≤ e * prodExps rest := Nat.mul_le_mul he1 hr1
    exact hmul

theorem prodExps_ge_two (es : List Nat) (hge1 : ∀ e ∈ es, 1 ≤ e) (hex2 : ∃ e ∈ es, 2 ≤ e) :
    2 ≤ prodExps es := by
  induction es with
  | nil =>
    rcases hex2 with ⟨_, hmem, _⟩
    cases hmem
  | cons e rest ih =>
    have he1 : 1 ≤ e := hge1 e (List.Mem.head _)
    have hrest1 : ∀ x ∈ rest, 1 ≤ x := fun x hx => hge1 x (List.Mem.tail _ hx)
    rcases hex2 with ⟨x, hmem, hx2⟩
    cases hmem with
    | head =>
      have hr1 : 1 ≤ prodExps rest := prodExps_ge_one rest hrest1
      have hmul : 2 * 1 ≤ e * prodExps rest := Nat.mul_le_mul hx2 hr1
      simpa [prodExps] using hmul
    | tail _ hmem' =>
      have hr2 : 2 ≤ prodExps rest := ih hrest1 ⟨x, hmem', hx2⟩
      have hmul : 1 * 2 ≤ e * prodExps rest := Nat.mul_le_mul he1 hr2
      simpa [prodExps] using hmul

/-- Recursive predicate: a valid directed shear-degree chain starting at `u` and ending at `target`,
    with edge exponents `es` satisfying `d v ≥ e * d u` at every hop. -/
inductive ShearChain {k : Nat} (d : Fin k → Nat) : Fin k → Fin k → List Nat → Prop where
  | nil (u : Fin k) : ShearChain d u u []
  | cons {u v w : Fin k} {e : Nat} {es : List Nat}
      (he : 1 ≤ e) (hstep : e * d u ≤ d v) (hrest : ShearChain d v w es) :
      ShearChain d u w (e :: es)

theorem ShearChain.degree_bound {k : Nat} {d : Fin k → Nat} {u w : Fin k} {es : List Nat}
    (h : ShearChain d u w es) : prodExps es * d u ≤ d w := by
  induction h with
  | nil u => simp [prodExps]
  | @cons u v w e es he hstep _ ih =>
    simp only [prodExps]
    have h1 : prodExps es * (e * d u) ≤ prodExps es * d v := Nat.mul_le_mul_left _ hstep
    have h2 : prodExps es * (e * d u) = (e * prodExps es) * d u := by
      rw [← Nat.mul_assoc, Nat.mul_comm (prodExps es) e]
    rw [h2] at h1
    exact Nat.le_trans h1 ih

theorem ShearChain.exps_ge_one {k : Nat} {d : Fin k → Nat} {u w : Fin k} {es : List Nat}
    (h : ShearChain d u w es) : ∀ e ∈ es, 1 ≤ e := by
  induction h with
  | nil _ => intro _ hm; cases hm
  | cons he _ _ ih =>
    intro x hm
    cases hm with
    | head => exact he
    | tail _ hm' => exact ih x hm'

/-- **Matrix-Lift Degree-Explosion Obstruction (Deliverable 1):**
    If ANY register `u` with lifted `z`-degree `d u ≥ 1` (e.g., reachable from an input access
    `ℓ_A(z)`) lies on a directed shear cycle `ShearChain d u u es` containing at least one
    nonlinear shear `e ≥ 2`, then NO finite degree assignment `d : Fin k → Nat` exists (`False`).
    Hence Vinciguerra's §4.4 polynomial lift in `K[z]` breaks and requires quotient truncation
    `K[z]/(z)^{N+1}` (`Θ(r · m^{2N})` scalar registers). -/
theorem nonlinear_cycle_degree_obstruction {k : Nat} (d : Fin k → Nat) (u : Fin k)
    (es : List Nat) (hpos : 1 ≤ d u) (hcyc : ShearChain d u u es)
    (hnonlin : ∃ e ∈ es, 2 ≤ e) : False := by
  have hprod2 : 2 ≤ prodExps es := prodExps_ge_two es hcyc.exps_ge_one hnonlin
  have hbound : prodExps es * d u ≤ d u := hcyc.degree_bound
  have h2d : 2 * d u ≤ prodExps es * d u := Nat.mul_le_mul_right (d u) hprod2
  have hcontra : 2 * d u ≤ d u := Nat.le_trans h2d hbound
  omega

/-- Exact binomial helper `C(n, 2)` and `C(n, 3)` (pure `Nat`, no Mathlib). -/
def choose2 (n : Nat) : Nat := n * (n - 1) / 2
def choose3 (n : Nat) : Nat := n * (n - 1) * (n - 2) / 6

/-- Exact `Nat` scalar-register identities for Vinciguerra Thm. 5.2 (`r = 3, 4`) and
    our non-triangular `w = (1, 1, 2)` matrix lift (`4b + C(b+1, 2)` strictly smaller than
    Vinciguerra `r = 4` for EVERY matrix size `m ≥ 2`, i.e., `b = m² ≥ 4`). -/
theorem matrix_lift_scalar_identities (b : Nat) :
    (2 * b + choose2 (b + 2) - 1 = 3 * b + choose2 (b + 1)) ∧
    (b ≥ 4 → 4 * b + choose2 (b + 1) < 2 * b + choose3 (b + 3) - 1) := by
  constructor
  · unfold choose2
    have hsub : b + 2 - 1 = b + 1 := by omega
    have hsub1 : b + 1 - 1 = b := by omega
    rw [hsub, hsub1]
    have hnum : (b + 2) * (b + 1) = 2 * (b + 1) + (b + 1) * b := by
      have : (b + 2) * (b + 1) = (2 + b) * (b + 1) := by rw [Nat.add_comm b 2]
      rw [this, Nat.add_mul, Nat.mul_comm b (b + 1)]
    have hdiv : (b + 2) * (b + 1) / 2 = (b + 1) + (b + 1) * b / 2 := by
      rw [hnum, Nat.mul_add_div (by decide : 0 < 2)]
    rw [hdiv]
    omega
  · intro hb4
    unfold choose2 choose3
    have hs1 : b + 1 - 1 = b := by omega
    have hs2 : b + 3 - 1 = b + 2 := by omega
    have hs3 : b + 3 - 2 = b + 1 := by omega
    rw [hs1, hs2, hs3]
    have h2div : 2 * ((b + 1) * b / 2) ≤ (b + 1) * b := Nat.mul_div_le _ 2
    have h6mod : (b + 3) * (b + 2) * (b + 1) % 6 = 0 := by
      have hmod : b % 6 = 0 ∨ b % 6 = 1 ∨ b % 6 = 2 ∨ b % 6 = 3 ∨ b % 6 = 4 ∨ b % 6 = 5 := by omega
      have hmul : (b + 3) * (b + 2) * (b + 1) % 6 =
          (((b % 6 + 3) % 6) * ((b % 6 + 2) % 6) % 6 * ((b % 6 + 1) % 6)) % 6 := by
        simp [Nat.mul_mod, Nat.add_mod]
      rw [hmul]
      rcases hmod with h | h | h | h | h | h <;> simp [h]
    have h6eq : 6 * ((b + 3) * (b + 2) * (b + 1) / 6) = (b + 3) * (b + 2) * (b + 1) := by
      have := Nat.div_add_mod ((b + 3) * (b + 2) * (b + 1)) 6
      rw [h6mod, Nat.add_zero] at this
      exact this
    have hpoly : 12 * b + 3 * ((b + 1) * b) + 12 < (b + 3) * (b + 2) * (b + 1) := by
      have hsub4 : ∃ k, b = k + 4 := ⟨b - 4, by omega⟩
      rcases hsub4 with ⟨k, rfl⟩
      have hL : 12 * (k + 4) + 3 * ((k + 4 + 1) * (k + 4)) + 12 = 3 * (k * k) + 39 * k + 120 := by
        have hsq : (k + 4 + 1) * (k + 4) = k * k + 9 * k + 20 := by
          simp only [Nat.add_mul, Nat.mul_add]
          have : 4 * k = k * 4 := Nat.mul_comm 4 k
          omega
        rw [hsq]; omega
      have hR : (k + 4 + 3) * (k + 4 + 2) * (k + 4 + 1) =
          k * (k * k) + 18 * (k * k) + 107 * k + 210 := by
        have h1 : (k + 4 + 3) * (k + 4 + 2) = k * k + 13 * k + 42 := by
          simp only [Nat.add_mul, Nat.mul_add]
          have : 7 * k = k * 7 := Nat.mul_comm 7 k
          have : 6 * k = k * 6 := Nat.mul_comm 6 k
          omega
        rw [h1]
        have h2 : (k * k + 13 * k + 42) * (k + 5) =
            (k * k) * k + 18 * (k * k) + 107 * k + 210 := by
          simp only [Nat.add_mul, Nat.mul_add]
          have hc1 : (k * k) * 5 = 5 * (k * k) := Nat.mul_comm _ _
          have hc2 : (13 * k) * k = 13 * (k * k) := Nat.mul_assoc 13 k k
          have hc3 : (13 * k) * 5 = 65 * k := by omega
          have hc4 : 42 * k = 42 * k := rfl
          omega
        have hk5 : k + 4 + 1 = k + 5 := by omega
        rw [hk5, h2, Nat.mul_comm (k * k) k]
      rw [hL, hR]
      omega
    have h6L : 6 * (4 * b + (b + 1) * b / 2) + 12 ≤ 24 * b + 3 * ((b + 1) * b) + 12 := by
      have h3 : 6 * ((b + 1) * b / 2) = 3 * (2 * ((b + 1) * b / 2)) := by omega
      have h4 : 3 * (2 * ((b + 1) * b / 2)) ≤ 3 * ((b + 1) * b) := Nat.mul_le_mul_left 3 h2div
      omega
    have h6R : 6 * (2 * b + (b + 3) * (b + 2) * (b + 1) / 6) =
        12 * b + (b + 3) * (b + 2) * (b + 1) := by
      rw [Nat.mul_add, h6eq]
      omega
    omega

end TheoryBridge
