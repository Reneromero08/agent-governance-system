-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.Mat

/-!
# Free Non-Commutative Register Programs (`CatalyticN12.NCProgram`)

Formalizes arbitrary (ungraded, arbitrary-degree, arbitrary-register) non-commutative
register programs over any associative `K`-algebra `A` (`[CRing K] [KAlg K A]`, NO `mul_comm`):
  * `NCPoly K m`: free non-commutative polynomials in `m` register variables with scalar
    coefficients in `K`.
  * `PassInstr K m`: passive-output register programs (`m` work registers + passive output `O`).
  * `GenInstr K m`: general (non-passive!) register programs (`m` registers, all readable/writable).
  * Matrix superdiagonal linearization lemma `evalPoly_superdiag_linear`.
-/

namespace CatalyticN12

universe u v

/-- A non-commutative polynomial over `K` in `m` register variables `Fin m`. -/
abbrev NCPoly (K : Type u) (m : Nat) := List (K × List (Fin m))

namespace NCPoly

variable {K : Type u} [CRing K]

/-- Evaluate a non-commutative word `w` in any non-commutative ring `A` (left-to-right order). -/
def evalWord {A : Type v} [NRing A] {m : Nat} (w : List (Fin m)) (regs : Fin m → A) : A :=
  match w with
  | [] => 1
  | a :: ws => regs a * evalWord ws regs

/-- Evaluate a non-commutative polynomial `p` in any `K`-algebra `A`. -/
def evalPoly {A : Type v} [KAlg K A] {m : Nat} (p : NCPoly K m) (regs : Fin m → A) : A :=
  match p with
  | [] => 0
  | (c, w) :: ps => KAlg.act c (evalWord w regs) + evalPoly ps regs

/-- Register `i` does not appear in any monomial of `p`. -/
def NoVar {m : Nat} (i : Fin m) (p : NCPoly K m) : Prop :=
  ∀ term ∈ p, i ∉ term.2

/-- Scalar evaluation of a word at diagonal scalars `μ : Fin m → K`. -/
def evalWordScalar {m : Nat} (w : List (Fin m)) (μ : Fin m → K) : K :=
  match w with
  | [] => 1
  | a :: ws => μ a * evalWordScalar ws μ

/-- Scalar evaluation of a polynomial at `μ : Fin m → K`. -/
def evalPolyScalar {m : Nat} (p : NCPoly K m) (μ : Fin m → K) : K :=
  match p with
  | [] => 0
  | (c, w) :: ps => c * evalWordScalar w μ + evalPolyScalar ps μ

/-- Formal partial derivative of a word `w` with respect to variable `r` evaluated at `μ`. -/
def derivWord {m : Nat} (r : Fin m) (w : List (Fin m)) (μ : Fin m → K) : K :=
  match w with
  | [] => 0
  | a :: ws => (if a = r then evalWordScalar ws μ else 0) + μ a * derivWord r ws μ

/-- Formal partial derivative of a polynomial `p` with respect to variable `r` evaluated at `μ`. -/
def derivPoly {m : Nat} (r : Fin m) (p : NCPoly K m) (μ : Fin m → K) : K :=
  match p with
  | [] => 0
  | (c, w) :: ps => c * derivWord r w μ + derivPoly r ps μ

theorem derivWord_not_mem {m : Nat} (r : Fin m) (w : List (Fin m)) (μ : Fin m → K)
    (h : r ∉ w) : derivWord r w μ = 0 := by
  induction w with
  | nil => rfl
  | cons a ws ih =>
    have hne : a ≠ r := fun heq => h (by subst heq; exact List.Mem.head ws)
    have hnot : r ∉ ws := fun hmem => h (List.Mem.tail a hmem)
    simp only [derivWord, hne, ↓reduceIte, CRing.zero_add, ih hnot, NRing.mul_zero]

theorem derivPoly_noVar {m : Nat} (r : Fin m) (p : NCPoly K m) (μ : Fin m → K)
    (h : NoVar r p) : derivPoly r p μ = 0 := by
  induction p with
  | nil => rfl
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    have hw : r ∉ w := h (c, w) (List.Mem.head ps)
    have hps : NoVar r ps := fun t ht => h t (List.Mem.tail (c, w) ht)
    simp only [derivPoly, derivWord_not_mem r w μ hw, NRing.mul_zero, CRing.zero_add, ih hps]

-- =========================================================================
-- Matrix algebra evaluation lemmas
-- =========================================================================

theorem evalWord_inCut {m n : Nat} (cut : Nat) (w : List (Fin m)) (regs : Fin m → Mat K n)
    (h : ∀ r, Mat.InCut cut (regs r)) : Mat.InCut cut (evalWord w regs) := by
  induction w with
  | nil => exact Mat.inCut_one cut
  | cons a ws ih => exact Mat.inCut_mul (h a) ih

theorem evalPoly_inCut {m n : Nat} (cut : Nat) (p : NCPoly K m) (regs : Fin m → Mat K n)
    (h : ∀ r, Mat.InCut cut (regs r)) : Mat.InCut cut (evalPoly p regs) := by
  induction p with
  | nil => exact Mat.inCut_zero cut
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    exact Mat.inCut_add (Mat.inCut_smul c (evalWord_inCut cut w regs h)) ih

theorem evalWord_isUpper {m n : Nat} (w : List (Fin m)) (regs : Fin m → Mat K n)
    (h : ∀ r, Mat.IsUpper (regs r)) : Mat.IsUpper (evalWord w regs) := by
  induction w with
  | nil => exact Mat.isUpper_one
  | cons a ws ih => exact Mat.isUpper_mul (h a) ih

theorem evalPoly_isUpper {m n : Nat} (p : NCPoly K m) (regs : Fin m → Mat K n)
    (h : ∀ r, Mat.IsUpper (regs r)) : Mat.IsUpper (evalPoly p regs) := by
  induction p with
  | nil => exact Mat.isUpper_zero
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    exact Mat.isUpper_add (Mat.isUpper_smul c (evalWord_isUpper w regs h)) ih

theorem evalWord_hasScalarDiag {m n : Nat} (w : List (Fin m)) (regs : Fin m → Mat K n)
    (μ : Fin m → K)
    (hu : ∀ r, Mat.IsUpper (regs r)) (hd : ∀ r, Mat.HasScalarDiag (regs r) (μ r)) :
    Mat.HasScalarDiag (evalWord w regs) (evalWordScalar w μ) := by
  induction w with
  | nil => exact Mat.hasScalarDiag_one
  | cons a ws ih =>
    exact Mat.hasScalarDiag_mul (hu a) (evalWord_isUpper ws regs hu) (hd a) ih

theorem evalPoly_hasScalarDiag {m n : Nat} (p : NCPoly K m) (regs : Fin m → Mat K n)
    (μ : Fin m → K)
    (hu : ∀ r, Mat.IsUpper (regs r)) (hd : ∀ r, Mat.HasScalarDiag (regs r) (μ r)) :
    Mat.HasScalarDiag (evalPoly p regs) (evalPolyScalar p μ) := by
  induction p with
  | nil => exact Mat.hasScalarDiag_zero
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    exact Mat.hasScalarDiag_add
      (Mat.hasScalarDiag_smul c (evalWord_hasScalarDiag w regs μ hu hd)) ih

theorem evalWord_agree_lt {m n : Nat} (d : Nat) (w : List (Fin m))
    (regs regs' : Fin m → Mat K n)
    (hu : ∀ r, Mat.IsUpper (regs r)) (hu' : ∀ r, Mat.IsUpper (regs' r))
    (hag : ∀ r (i j : Fin n), j.val < i.val + d → regs r i j = regs' r i j) :
    ∀ i j : Fin n, j.val < i.val + d → evalWord w regs i j = evalWord w regs' i j := by
  induction w with
  | nil => intro _ _ _; rfl
  | cons a ws ih =>
    exact Mat.mul_agree_lt d (hu a) (hu' a)
      (evalWord_isUpper ws regs hu) (evalWord_isUpper ws regs' hu') (hag a) ih

theorem evalPoly_agree_lt {m n : Nat} (d : Nat) (p : NCPoly K m)
    (regs regs' : Fin m → Mat K n)
    (hu : ∀ r, Mat.IsUpper (regs r)) (hu' : ∀ r, Mat.IsUpper (regs' r))
    (hag : ∀ r (i j : Fin n), j.val < i.val + d → regs r i j = regs' r i j) :
    ∀ i j : Fin n, j.val < i.val + d → evalPoly p regs i j = evalPoly p regs' i j := by
  induction p with
  | nil => intro _ _ _; rfl
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    intro i j hij
    simp only [evalPoly, Mat.add_apply, Mat.kalg_smul_apply]
    rw [evalWord_agree_lt d w regs regs' hu hu' hag i j hij, ih i j hij]

theorem truncMat_idem {n : Nat} (d : Nat) (M : Mat K n) :
    Mat.truncMat d (Mat.truncMat d M) = Mat.truncMat d M := by
  apply Mat.ext
  intro i j
  unfold Mat.truncMat
  split <;> simp [*]

/-- Exact superdiagonal-`d` linearization of a non-commutative word (`d ≥ 1`). -/
theorem evalWord_superdiag_linear {m n : Nat} {d : Nat} (hd : 1 ≤ d)
    (w : List (Fin m)) (regs : Fin m → Mat K n) (μ : Fin m → K)
    (hu : ∀ r, Mat.IsUpper (regs r)) (hdiag : ∀ r, Mat.HasScalarDiag (regs r) (μ r))
    {i j : Fin n} (hij : j.val = i.val + d) :
    evalWord w regs i j =
      evalWord w (fun r => Mat.truncMat d (regs r)) i j +
        NRing.finSum (fun r : Fin m => derivWord r w μ * regs r i j) := by
  let tregs : Fin m → Mat K n := fun r => Mat.truncMat d (regs r)
  have htu : ∀ r, Mat.IsUpper (tregs r) := fun r => Mat.truncMat_isUpper d (hu r)
  have htd : ∀ r, Mat.HasScalarDiag (tregs r) (μ r) :=
    fun r => Mat.truncMat_hasScalarDiag hd (hdiag r)
  have hag : ∀ r (x y : Fin n), y.val < x.val + d → regs r x y = tregs r x y := by
    intro r x y hxy
    exact (Mat.truncMat_lt d (regs r) hxy).symm
  induction w with
  | nil =>
    simp only [evalWord, derivWord, NRing.zero_mul]
    rw [NRing.finSum_zero, NRing.add_zero]
  | cons a ws ih =>
    simp only [evalWord]
    have hmul := Mat.mul_superdiag_linear hd (hu a) (evalWord_isUpper ws regs hu)
      (hdiag a) (evalWord_hasScalarDiag ws regs μ hu hdiag) hij
    have hmul_t := Mat.mul_superdiag_linear hd (htu a) (evalWord_isUpper ws tregs htu)
      (htd a) (evalWord_hasScalarDiag ws tregs μ htu htd) hij
    -- tregs a has 0 at (i, j)
    have hta0 : tregs a i j = 0 := Mat.truncMat_ge d (regs a) (by omega)
    -- truncMat d (evalWord ws regs) = truncMat d (evalWord ws tregs)
    have hteq : Mat.truncMat d (evalWord ws regs) = Mat.truncMat d (evalWord ws tregs) := by
      apply Mat.ext
      intro x y
      unfold Mat.truncMat
      split
      · rename_i hlt
        exact evalWord_agree_lt d ws regs tregs hu htu hag x y hlt
      · rfl
    rw [hta0, NRing.zero_mul, NRing.add_zero, truncMat_idem, ← hteq] at hmul_t
    -- Expand finSum of derivWord r (a :: ws) * regs r i j
    have hsum :
        NRing.finSum (fun r : Fin m => derivWord r (a :: ws) μ * regs r i j) =
          regs a i j * evalWordScalar ws μ +
            μ a * NRing.finSum (fun r : Fin m => derivWord r ws μ * regs r i j) := by
      have hterm : ∀ r : Fin m,
          derivWord r (a :: ws) μ * regs r i j =
            (if a = r then evalWordScalar ws μ * regs r i j else 0) +
              μ a * (derivWord r ws μ * regs r i j) := by
        intro r
        simp only [derivWord, NRing.right_distrib, CRing.mul_assoc]
        split
        · rfl
        · rw [NRing.zero_mul]
      rw [NRing.finSum_congr hterm, NRing.finSum_add]
      have h1 : NRing.finSum (fun r : Fin m =>
          if a = r then evalWordScalar ws μ * regs r i j else 0) =
          regs a i j * evalWordScalar ws μ := by
        rw [NRing.finSum_single a]
        · simp only [↓reduceIte, CRing.mul_comm]
        · intro r hr
          have hne : a ≠ r := Ne.symm hr
          simp [hne]
      rw [h1, NRing.finSum_mul_left]
    rw [hmul, ih, CRing.left_distrib, hsum, hmul_t]
    let t1 := (Mat.truncMat d (regs a) * Mat.truncMat d (evalWord ws regs)) i j
    let t2 := μ a * evalWord ws tregs i j
    let t3 := μ a * NRing.finSum (fun r => derivWord r ws μ * regs r i j)
    let t4 := regs a i j * evalWordScalar ws μ
    change (t1 + (t2 + t3)) + t4 = (t1 + t2) + (t4 + t3)
    calc
      (t1 + (t2 + t3)) + t4 = ((t1 + t2) + t3) + t4 := by rw [← CRing.add_assoc t1 t2 t3]
      _ = (t1 + t2) + (t3 + t4) := CRing.add_assoc (t1 + t2) t3 t4
      _ = (t1 + t2) + (t4 + t3) := by rw [CRing.add_comm t3 t4]

/-- Exact superdiagonal-`d` linearization of any non-commutative polynomial (`d ≥ 1`). -/
theorem evalPoly_superdiag_linear {m n : Nat} {d : Nat} (hd : 1 ≤ d)
    (p : NCPoly K m) (regs : Fin m → Mat K n) (μ : Fin m → K)
    (hu : ∀ r, Mat.IsUpper (regs r)) (hdiag : ∀ r, Mat.HasScalarDiag (regs r) (μ r))
    {i j : Fin n} (hij : j.val = i.val + d) :
    evalPoly p regs i j =
      evalPoly p (fun r => Mat.truncMat d (regs r)) i j +
        NRing.finSum (fun r : Fin m => derivPoly r p μ * regs r i j) := by
  induction p with
  | nil =>
    simp only [evalPoly, derivPoly, Mat.zero_apply, NRing.zero_mul]
    rw [NRing.finSum_zero, NRing.add_zero]
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [evalPoly, Mat.add_apply, Mat.kalg_smul_apply]
    rw [evalWord_superdiag_linear hd w regs μ hu hdiag hij, ih]
    rw [CRing.left_distrib]
    have hsum :
        NRing.finSum (fun r : Fin m => derivPoly r ((c, w) :: ps) μ * regs r i j) =
          c * NRing.finSum (fun r : Fin m => derivWord r w μ * regs r i j) +
            NRing.finSum (fun r : Fin m => derivPoly r ps μ * regs r i j) := by
      have hpt : ∀ r : Fin m,
          derivPoly r ((c, w) :: ps) μ * regs r i j =
            c * (derivWord r w μ * regs r i j) + derivPoly r ps μ * regs r i j := by
        intro r
        simp only [derivPoly, NRing.right_distrib, CRing.mul_assoc]
      rw [NRing.finSum_congr hpt, NRing.finSum_add, NRing.finSum_mul_left]
    rw [hsum]
    let s1 := c * evalWord w (fun r => Mat.truncMat d (regs r)) i j
    let s2 := c * NRing.finSum (fun r => derivWord r w μ * regs r i j)
    let s3 := evalPoly ps (fun r => Mat.truncMat d (regs r)) i j
    let s4 := NRing.finSum (fun r => derivPoly r ps μ * regs r i j)
    change (s1 + s2) + (s3 + s4) = (s1 + s3) + (s2 + s4)
    calc
      (s1 + s2) + (s3 + s4) = ((s1 + s2) + s3) + s4 := (CRing.add_assoc (s1 + s2) s3 s4).symm
      _ = (s1 + (s2 + s3)) + s4 := by rw [CRing.add_assoc s1 s2 s3]
      _ = (s1 + (s3 + s2)) + s4 := by rw [CRing.add_comm s2 s3]
      _ = ((s1 + s3) + s2) + s4 := by rw [← CRing.add_assoc s1 s3 s2]
      _ = (s1 + s3) + (s2 + s4) := CRing.add_assoc (s1 + s3) s2 s4

end NCPoly

-- =========================================================================
-- Register Program Syntax & Semantics (General Non-Passive & Passive)
-- =========================================================================

/-- Function update `f[i ↦ v]` on `Fin m → α`. -/
def upd {α : Type v} {m : Nat} (f : Fin m → α) (i : Fin m) (v : α) : Fin m → α :=
  fun j => if j = i then v else f j

@[simp] theorem upd_same {α : Type v} {m : Nat} (f : Fin m → α) (i : Fin m) (v : α) :
    upd f i v i = v := by simp [upd]

@[simp] theorem upd_ne {α : Type v} {m : Nat} (f : Fin m → α) {i j : Fin m} (v : α)
    (h : j ≠ i) : upd f i v j = f j := by simp [upd, h]

/-- General (possibly NON-PASSIVE) non-commutative register instruction on `m` registers. -/
inductive GenInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (p : NCPoly K m) (hNoVar : NCPoly.NoVar i p)
  | access (i : Fin m) (lam : K)

/-- Exact input access count of a general register program. -/
def genAccessCount {K : Type u} {m : Nat} : List (GenInstr K m) → Nat
  | [] => 0
  | GenInstr.shear _ _ _ :: rest => genAccessCount rest
  | GenInstr.access _ _ :: rest => 1 + genAccessCount rest

/-- Execute one general instruction in any `K`-algebra `A`. -/
def execGenInstr {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (ins : GenInstr K m) (X : A) (regs : Fin m → A) : Fin m → A :=
  match ins with
  | GenInstr.shear i p _ => upd regs i (regs i + NCPoly.evalPoly p regs)
  | GenInstr.access i lam => upd regs i (regs i + KAlg.act lam X)

/-- Execute a general register program in any `K`-algebra `A`. -/
def execGenProg {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (prog : List (GenInstr K m)) (X : A) (regs : Fin m → A) : Fin m → A :=
  match prog with
  | [] => regs
  | ins :: rest => execGenProg rest X (execGenInstr ins X regs)

theorem execGenProg_append {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (p1 p2 : List (GenInstr K m)) (X : A) (regs : Fin m → A) :
    execGenProg (p1 ++ p2) X regs = execGenProg p2 X (execGenProg p1 X regs) := by
  induction p1 generalizing regs with
  | nil => rfl
  | cons ins rest ih => exact ih (execGenInstr ins X regs)

theorem genAccessCount_append {K : Type u} {m : Nat}
    (p1 p2 : List (GenInstr K m)) :
    genAccessCount (p1 ++ p2) = genAccessCount p1 + genAccessCount p2 := by
  induction p1 with
  | nil => simp [genAccessCount]
  | cons ins rest ih =>
    cases ins with
    | shear _ _ _ => simpa [genAccessCount] using ih
    | access _ _ => simp [genAccessCount, ih]; omega

/-- Passive-output non-commutative register instruction on `m` work registers + passive output `O`. -/
inductive PassInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (p : NCPoly K m) (hNoVar : NCPoly.NoVar i p)
  | accessWork (i : Fin m) (lam : K)
  | accessOut (lam : K)
  | output (f : NCPoly K m)

/-- Exact input access count of a passive register program (counts both work and output accesses). -/
def passAccessCount {K : Type u} {m : Nat} : List (PassInstr K m) → Nat
  | [] => 0
  | PassInstr.shear _ _ _ :: rest => passAccessCount rest
  | PassInstr.accessWork _ _ :: rest => 1 + passAccessCount rest
  | PassInstr.accessOut _ :: rest => 1 + passAccessCount rest
  | PassInstr.output _ :: rest => passAccessCount rest

/-- Execute one passive instruction in any `K`-algebra `A`. -/
def execPassInstr {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (ins : PassInstr K m) (X : A) (st : (Fin m → A) × A) : (Fin m → A) × A :=
  match ins with
  | PassInstr.shear i p _ => (upd st.1 i (st.1 i + NCPoly.evalPoly p st.1), st.2)
  | PassInstr.accessWork i lam => (upd st.1 i (st.1 i + KAlg.act lam X), st.2)
  | PassInstr.accessOut lam => (st.1, st.2 + KAlg.act lam X)
  | PassInstr.output f => (st.1, st.2 + NCPoly.evalPoly f st.1)

/-- Execute a passive register program in any `K`-algebra `A`. -/
def execPassProg {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (prog : List (PassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) : (Fin m → A) × A :=
  match prog with
  | [] => (R0, O0)
  | ins :: rest =>
    let st' := execPassInstr ins X (R0, O0)
    execPassProg rest X st'.1 st'.2

/-- Extract the underlying work-register `GenInstr` program of a passive program. -/
def passWorkProg {K : Type u} {m : Nat} : List (PassInstr K m) → List (GenInstr K m)
  | [] => []
  | PassInstr.shear i p h :: rest => GenInstr.shear i p h :: passWorkProg rest
  | PassInstr.accessWork i lam :: rest => GenInstr.access i lam :: passWorkProg rest
  | PassInstr.accessOut _ :: rest => passWorkProg rest
  | PassInstr.output _ :: rest => passWorkProg rest

theorem passWorkProg_accessCount_le {K : Type u} {m : Nat} (prog : List (PassInstr K m)) :
    genAccessCount (passWorkProg prog) ≤ passAccessCount prog := by
  induction prog with
  | nil => exact Nat.le_refl 0
  | cons ins rest ih =>
    cases ins <;> simp [passWorkProg, genAccessCount, passAccessCount] <;> omega

theorem execPassProg_work {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (prog : List (PassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) :
    (execPassProg prog X R0 O0).1 = execGenProg (passWorkProg prog) X R0 := by
  induction prog generalizing R0 O0 with
  | nil => rfl
  | cons ins rest ih =>
    cases ins <;> simp [execPassProg, execPassInstr, passWorkProg, execGenProg, execGenInstr, ih]

end CatalyticN12
