-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.Ring

/-!
# Matrices, Cut Subalgebras, Superdiagonal Truncation, and Jordan Shift (`CatalyticN12.Mat`)

Over any commutative unital base ring `K`, defines `Mat K n := Fin n → Fin n → K`
as a (non-commutative for `n ≥ 2`) associative `K`-algebra, together with:
  * `InCut cut M` : upper-right zero block `{0..cut} × {cut+1..n-1}`, proved to be
    a unital `K`-subalgebra of `Mat K n`.
  * `IsUpper M` & `HasScalarDiag M μ` : upper-triangular matrices with scalar diagonal `μ • I`.
  * `truncMat d M` : truncation to superdiagonals `< d` (`j < i + d`), plus the exact
    superdiagonal-`d` linearization lemma for multiplication.
  * `jordanShift K N` : nilpotent shift matrix on `Fin (N + 1)` satisfying
    `(evalUnivar f (jordanShift K N)) 0 N = coeff f N`.
-/

namespace CatalyticN12

universe u

/-- `n × n` matrices over `K`. -/
abbrev Mat (K : Type u) (n : Nat) := Fin n → Fin n → K

namespace Mat

variable {K : Type u} [CRing K]

def zero (n : Nat) : Mat K n := fun _ _ => 0

def one (n : Nat) : Mat K n := fun i j => if i = j then 1 else 0

def add {n : Nat} (A B : Mat K n) : Mat K n := fun i j => A i j + B i j

def neg {n : Nat} (A : Mat K n) : Mat K n := fun i j => -(A i j)

def smul {n : Nat} (k : K) (A : Mat K n) : Mat K n := fun i j => k * A i j

def mul {n : Nat} (A B : Mat K n) : Mat K n :=
  fun i j => NRing.finSum (fun r : Fin n => A i r * B r j)

instance instZero {n : Nat} : Zero (Mat K n) := ⟨zero n⟩
instance instOne {n : Nat} : One (Mat K n) := ⟨one n⟩
instance instAdd {n : Nat} : Add (Mat K n) := ⟨add⟩
instance instNeg {n : Nat} : Neg (Mat K n) := ⟨neg⟩
instance instMul {n : Nat} : Mul (Mat K n) := ⟨mul⟩

@[simp] theorem zero_apply {n : Nat} (i j : Fin n) : (0 : Mat K n) i j = 0 := rfl
@[simp] theorem one_apply {n : Nat} (i j : Fin n) :
    (1 : Mat K n) i j = if i = j then 1 else 0 := rfl
@[simp] theorem add_apply {n : Nat} (A B : Mat K n) (i j : Fin n) :
    (A + B) i j = A i j + B i j := rfl
@[simp] theorem neg_apply {n : Nat} (A : Mat K n) (i j : Fin n) :
    (-A) i j = -(A i j) := rfl
@[simp] theorem smul_apply {n : Nat} (k : K) (A : Mat K n) (i j : Fin n) :
    smul k A i j = k * A i j := rfl
@[simp] theorem mul_apply {n : Nat} (A B : Mat K n) (i j : Fin n) :
    (A * B) i j = NRing.finSum (fun r : Fin n => A i r * B r j) := rfl

omit [CRing K] in
theorem ext {n : Nat} {A B : Mat K n} (h : ∀ i j, A i j = B i j) : A = B := by
  funext i j
  exact h i j

instance instNRing {n : Nat} : NRing (Mat K n) where
  add_assoc := fun A B C => ext fun i j => CRing.add_assoc (A i j) (B i j) (C i j)
  add_comm := fun A B => ext fun i j => CRing.add_comm (A i j) (B i j)
  zero_add := fun A => ext fun i j => CRing.zero_add (A i j)
  add_neg := fun A => ext fun i j => CRing.add_neg (A i j)
  mul_assoc := fun A B C => ext fun i j => by
    simp only [mul_apply]
    calc
      NRing.finSum (fun r => NRing.finSum (fun s => A i s * B s r) * C r j)
          = NRing.finSum (fun r => NRing.finSum (fun s => (A i s * B s r) * C r j)) := by
              apply NRing.finSum_congr
              intro r
              exact NRing.finSum_mul_right _ (C r j)
      _ = NRing.finSum (fun s => NRing.finSum (fun r => (A i s * B s r) * C r j)) :=
              NRing.finSum_swap _
      _ = NRing.finSum (fun s => NRing.finSum (fun r => A i s * (B s r * C r j))) := by
              apply NRing.finSum_congr
              intro s
              apply NRing.finSum_congr
              intro r
              exact CRing.mul_assoc _ _ _
      _ = NRing.finSum (fun s => A i s * NRing.finSum (fun r => B s r * C r j)) := by
              apply NRing.finSum_congr
              intro s
              symm
              exact NRing.finSum_mul_left (A i s) _
  one_mul := fun A => ext fun i j => by
    simp only [mul_apply, one_apply]
    rw [NRing.finSum_single i]
    · simp only [↓reduceIte, CRing.one_mul]
    · intro r hr
      have hne : i ≠ r := Ne.symm hr
      simp only [hne, ↓reduceIte, NRing.zero_mul]
  mul_one := fun A => ext fun i j => by
    simp only [mul_apply, one_apply]
    rw [NRing.finSum_single j]
    · simp only [↓reduceIte, NRing.mul_one]
    · intro r hr
      simp only [hr, ↓reduceIte, NRing.mul_zero]
  left_distrib := fun A B C => ext fun i j => by
    simp only [mul_apply, add_apply]
    rw [← NRing.finSum_add]
    apply NRing.finSum_congr
    intro r
    exact CRing.left_distrib (A i r) (B r j) (C r j)
  right_distrib := fun A B C => ext fun i j => by
    simp only [mul_apply, add_apply]
    rw [← NRing.finSum_add]
    apply NRing.finSum_congr
    intro r
    exact NRing.right_distrib (A i r) (B i r) (C r j)

instance instKAlg {n : Nat} : KAlg K (Mat K n) where
  smul := smul
  smul_zero := fun k => ext fun _ _ => NRing.mul_zero k
  zero_smul := fun A => ext fun i j => NRing.zero_mul (A i j)
  one_smul := fun A => ext fun i j => CRing.one_mul (A i j)
  smul_add := fun k A B => ext fun i j => CRing.left_distrib k (A i j) (B i j)
  add_smul := fun k l A => ext fun i j => NRing.right_distrib k l (A i j)
  mul_smul := fun k l A => ext fun i j => CRing.mul_assoc k l (A i j)
  smul_mul_left := fun k A B => ext fun i j => by
    simp only [mul_apply, smul_apply]
    rw [NRing.finSum_mul_left]
    apply NRing.finSum_congr
    intro r
    exact CRing.mul_assoc k (A i r) (B r j)
  smul_mul_right := fun k A B => ext fun i j => by
    simp only [mul_apply, smul_apply]
    rw [NRing.finSum_mul_left]
    apply NRing.finSum_congr
    intro r
    rw [← CRing.mul_assoc, CRing.mul_comm (A i r) k, CRing.mul_assoc]

@[simp] theorem kalg_smul_apply {n : Nat} (k : K) (A : Mat K n) (i j : Fin n) :
    KAlg.act k A i j = k * A i j := rfl

-- =========================================================================
-- 1. Cut Subalgebra S(cut) = { M : M i j = 0 whenever i ≤ cut < j }
-- =========================================================================

def InCut {n : Nat} (cut : Nat) (M : Mat K n) : Prop :=
  ∀ i j : Fin n, i.val ≤ cut → cut < j.val → M i j = 0

theorem inCut_zero {n : Nat} (cut : Nat) : InCut cut (0 : Mat K n) :=
  fun _ _ _ _ => rfl

theorem inCut_one {n : Nat} (cut : Nat) : InCut cut (1 : Mat K n) := by
  intro i j hi hj
  simp only [one_apply]
  have hne : i ≠ j := fun heq => by subst heq; omega
  simp [hne]

theorem inCut_add {n : Nat} {cut : Nat} {A B : Mat K n}
    (hA : InCut cut A) (hB : InCut cut B) : InCut cut (A + B) := by
  intro i j hi hj
  simp only [add_apply, hA i j hi hj, hB i j hi hj, NRing.add_zero]

theorem inCut_neg {n : Nat} {cut : Nat} {A : Mat K n} (hA : InCut cut A) :
    InCut cut (-A) := by
  intro i j hi hj
  simp only [neg_apply, hA i j hi hj, NRing.neg_zero]

theorem inCut_smul {n : Nat} {cut : Nat} (k : K) {A : Mat K n} (hA : InCut cut A) :
    InCut cut (KAlg.act k A) := by
  intro i j hi hj
  simp only [kalg_smul_apply, hA i j hi hj, NRing.mul_zero]

theorem inCut_mul {n : Nat} {cut : Nat} {A B : Mat K n}
    (hA : InCut cut A) (hB : InCut cut B) : InCut cut (A * B) := by
  intro i j hi hj
  simp only [mul_apply]
  apply NRing.finSum_eq_zero
  intro r
  by_cases hr : r.val ≤ cut
  · rw [hB r j hr hj, NRing.mul_zero]
  · have hr' : cut < r.val := by omega
    rw [hA i r hi hr', NRing.zero_mul]

-- =========================================================================
-- 2. Upper-Triangular Matrices & Scalar Diagonals
-- =========================================================================

def IsUpper {n : Nat} (M : Mat K n) : Prop :=
  ∀ i j : Fin n, j.val < i.val → M i j = 0

def HasScalarDiag {n : Nat} (M : Mat K n) (μ : K) : Prop :=
  ∀ i : Fin n, M i i = μ

theorem isUpper_zero {n : Nat} : IsUpper (0 : Mat K n) := fun _ _ _ => rfl

theorem isUpper_one {n : Nat} : IsUpper (1 : Mat K n) := by
  intro i j hij
  simp only [one_apply]
  have hne : i ≠ j := fun h => by subst h; omega
  simp [hne]

theorem isUpper_add {n : Nat} {A B : Mat K n} (hA : IsUpper A) (hB : IsUpper B) :
    IsUpper (A + B) := by
  intro i j hij
  simp only [add_apply, hA i j hij, hB i j hij, NRing.add_zero]

theorem isUpper_smul {n : Nat} (k : K) {A : Mat K n} (hA : IsUpper A) :
    IsUpper (KAlg.act k A) := by
  intro i j hij
  simp only [kalg_smul_apply, hA i j hij, NRing.mul_zero]

theorem isUpper_mul {n : Nat} {A B : Mat K n} (hA : IsUpper A) (hB : IsUpper B) :
    IsUpper (A * B) := by
  intro i j hij
  simp only [mul_apply]
  apply NRing.finSum_eq_zero
  intro r
  by_cases hri : r.val < i.val
  · rw [hA i r hri, NRing.zero_mul]
  · have hjr : j.val < r.val := by omega
    rw [hB r j hjr, NRing.mul_zero]

theorem hasScalarDiag_zero {n : Nat} : HasScalarDiag (0 : Mat K n) 0 := fun _ => rfl

theorem hasScalarDiag_one {n : Nat} : HasScalarDiag (1 : Mat K n) 1 := by
  intro i; simp [one_apply]

theorem hasScalarDiag_add {n : Nat} {A B : Mat K n} {μA μB : K}
    (hA : HasScalarDiag A μA) (hB : HasScalarDiag B μB) :
    HasScalarDiag (A + B) (μA + μB) := by
  intro i; simp [add_apply, hA i, hB i]

theorem hasScalarDiag_smul {n : Nat} (k : K) {A : Mat K n} {μ : K}
    (hA : HasScalarDiag A μ) : HasScalarDiag (KAlg.act k A) (k * μ) := by
  intro i; simp [kalg_smul_apply, hA i]

theorem hasScalarDiag_mul {n : Nat} {A B : Mat K n} {μA μB : K}
    (hAu : IsUpper A) (hBu : IsUpper B)
    (hAd : HasScalarDiag A μA) (hBd : HasScalarDiag B μB) :
    HasScalarDiag (A * B) (μA * μB) := by
  intro i
  simp only [mul_apply]
  rw [NRing.finSum_single i]
  · rw [hAd i, hBd i]
  · intro r hr
    by_cases hri : r.val < i.val
    · rw [hAu i r hri, NRing.zero_mul]
    · have hir : i.val < r.val := by
        have hne : r.val ≠ i.val := fun h => hr (Fin.ext h)
        omega
      rw [hBu r i hir, NRing.mul_zero]

-- =========================================================================
-- 3. Superdiagonal Truncation & Superdiagonal-d Linearization
-- =========================================================================

/-- Keep entries with `j.val < i.val + d` (superdiagonals `< d`), zeroing `≥ d`. -/
def truncMat {n : Nat} (d : Nat) (M : Mat K n) : Mat K n :=
  fun i j => if j.val < i.val + d then M i j else 0

theorem truncMat_lt {n : Nat} (d : Nat) (M : Mat K n) {i j : Fin n}
    (h : j.val < i.val + d) : truncMat d M i j = M i j := by
  simp [truncMat, h]

theorem truncMat_ge {n : Nat} (d : Nat) (M : Mat K n) {i j : Fin n}
    (h : i.val + d ≤ j.val) : truncMat d M i j = 0 := by
  have hnot : ¬ (j.val < i.val + d) := by omega
  simp [truncMat, hnot]

theorem truncMat_isUpper {n : Nat} (d : Nat) {M : Mat K n} (hM : IsUpper M) :
    IsUpper (truncMat d M) := by
  intro i j hij
  unfold truncMat
  split
  · exact hM i j hij
  · rfl

theorem truncMat_hasScalarDiag {n : Nat} {d : Nat} (hd : 1 ≤ d) {M : Mat K n} {μ : K}
    (hM : HasScalarDiag M μ) : HasScalarDiag (truncMat d M) μ := by
  intro i
  rw [truncMat_lt d M (by omega)]
  exact hM i

/-- Multiplication of upper-triangular matrices modulo superdiagonals `≥ d` depends
    only on superdiagonals `< d`. -/
theorem mul_agree_lt {n : Nat} (d : Nat) {A A' B B' : Mat K n}
    (hAu : IsUpper A) (hA'u : IsUpper A') (hBu : IsUpper B) (hB'u : IsUpper B')
    (hA : ∀ i j : Fin n, j.val < i.val + d → A i j = A' i j)
    (hB : ∀ i j : Fin n, j.val < i.val + d → B i j = B' i j) :
    ∀ i j : Fin n, j.val < i.val + d → (A * B) i j = (A' * B') i j := by
  intro i j hij
  simp only [mul_apply]
  apply NRing.finSum_congr
  intro r
  by_cases hri : r.val < i.val
  · rw [hAu i r hri, hA'u i r hri, NRing.zero_mul, NRing.zero_mul]
  · by_cases hjr : j.val < r.val
    · rw [hBu r j hjr, hB'u r j hjr, NRing.mul_zero, NRing.mul_zero]
    · rw [hA i r (by omega), hB r j (by omega)]

/-- Exact superdiagonal-`d` linearization of matrix multiplication for upper-triangular
    matrices with scalar diagonals (`d ≥ 1`). -/
theorem mul_superdiag_linear {n : Nat} {d : Nat} (hd : 1 ≤ d)
    {A B : Mat K n} {μA μB : K}
    (hAu : IsUpper A) (hBu : IsUpper B)
    (hAd : HasScalarDiag A μA) (hBd : HasScalarDiag B μB)
    {i j : Fin n} (hij : j.val = i.val + d) :
    (A * B) i j =
      (truncMat d A * truncMat d B) i j + μA * B i j + A i j * μB := by
  have hne : i ≠ j := fun h => by subst h; omega
  let termI : Fin n → K := fun r => if r = i then μA * B i j else 0
  let termJ : Fin n → K := fun r => if r = j then A i j * μB else 0
  have hpt : ∀ r : Fin n,
      A i r * B r j = truncMat d A i r * truncMat d B r j + termI r + termJ r := by
    intro r
    by_cases hri : r = i
    · subst hri
      have hne_rj : r ≠ j := hne
      simp only [termI, termJ, ↓reduceIte, hne_rj, NRing.add_zero]
      rw [truncMat_ge d B (by omega), NRing.mul_zero, CRing.zero_add, hAd r]
    · by_cases hrj : r = j
      · subst hrj
        have hne_ri : r ≠ i := Ne.symm hne
        simp only [termI, termJ, ↓reduceIte, hne_ri, NRing.add_zero]
        rw [truncMat_ge d A (by omega), NRing.zero_mul, CRing.zero_add, hBd r]
      · simp only [termI, termJ, hri, hrj, ↓reduceIte, NRing.add_zero]
        by_cases hlt1 : r.val < i.val
        · rw [hAu i r hlt1, truncMat_isUpper d hAu i r hlt1, NRing.zero_mul, NRing.zero_mul]
        · by_cases hlt2 : j.val < r.val
          · rw [hBu r j hlt2, truncMat_isUpper d hBu r j hlt2, NRing.mul_zero, NRing.mul_zero]
          · have hri_lt : i.val < r.val := by
              have hne_v : r.val ≠ i.val := fun hv => hri (Fin.ext hv)
              omega
            have hrj_lt : r.val < j.val := by
              have hne_v : r.val ≠ j.val := fun hv => hrj (Fin.ext hv)
              omega
            rw [truncMat_lt d A (by omega), truncMat_lt d B (by omega)]
  simp only [mul_apply]
  rw [NRing.finSum_congr hpt, NRing.finSum_add, NRing.finSum_add]
  have hSI : NRing.finSum termI = μA * B i j := by
    rw [NRing.finSum_single i termI (fun r hr => by simp [termI, hr])]
    simp [termI]
  have hSJ : NRing.finSum termJ = A i j * μB := by
    rw [NRing.finSum_single j termJ (fun r hr => by simp [termJ, hr])]
    simp [termJ]
  rw [hSI, hSJ]

-- =========================================================================
-- 4. Jordan Shift Matrix J_N in Mat K (N + 1)
-- =========================================================================

def jordanShift (K : Type u) [CRing K] (N : Nat) : Mat K (N + 1) :=
  fun i j => if j.val = i.val + 1 then 1 else 0

theorem jordanShift_isUpper (N : Nat) : IsUpper (jordanShift K N) := by
  intro i j hij
  simp only [jordanShift]
  have hne : ¬ (j.val = i.val + 1) := by omega
  simp [hne]

theorem jordanShift_hasScalarDiag (N : Nat) : HasScalarDiag (jordanShift K N) 0 := by
  intro i
  simp [jordanShift]

theorem jordanShift_mul_apply (N : Nat) (M : Mat K (N + 1)) (i j : Fin (N + 1)) :
    (jordanShift K N * M) i j =
      if h : i.val + 1 < N + 1 then M ⟨i.val + 1, h⟩ j else 0 := by
  simp only [mul_apply, jordanShift]
  split
  · rename_i hlt
    let i1 : Fin (N + 1) := ⟨i.val + 1, hlt⟩
    rw [NRing.finSum_single i1]
    · simp [i1, CRing.one_mul]
    · intro r hr
      have hne : r.val ≠ i.val + 1 := fun hv => hr (Fin.ext hv)
      simp [hne, NRing.zero_mul]
  · rename_i hge
    apply NRing.finSum_eq_zero
    intro r
    have hne : r.val ≠ i.val + 1 := by
      have := r.isLt
      omega
    simp [hne, NRing.zero_mul]

theorem jordanShift_npow_apply (N : Nat) (k : Nat) (i j : Fin (N + 1)) :
    NRing.npow (jordanShift K N) k i j = if j.val = i.val + k then 1 else 0 := by
  induction k generalizing i j with
  | zero =>
    simp only [NRing.npow_zero, one_apply, Nat.add_zero]
    by_cases h : i = j
    · subst h; simp
    · have hv : j.val ≠ i.val := fun hv => h (Fin.ext hv.symm)
      simp [h, hv]
  | succ m ih =>
    -- Use J^{m+1} = J * J^m (prove J^m * J = J * J^m first via direct step)
    -- Actually npow J (m + 1) = npow J m * J, so expand on the right directly!
    simp only [NRing.npow_succ, mul_apply, jordanShift]
    by_cases hj : 0 < j.val
    · let jm1 : Fin (N + 1) := ⟨j.val - 1, by omega⟩
      rw [NRing.finSum_single jm1]
      · have hj1 : j.val = jm1.val + 1 := by simp [jm1]; omega
        rw [ih i jm1]
        simp only [hj1, ↓reduceIte, NRing.mul_one]
        by_cases h1 : jm1.val = i.val + m
        · simp [h1, Nat.add_assoc]
        · have h2 : ¬ (jm1.val + 1 = i.val + (m + 1)) := by omega
          simp [h1, h2]
      · intro r hr
        have hne : ¬ (j.val = r.val + 1) := by
          intro heq
          apply hr
          exact Fin.ext (by simp [jm1]; omega)
        simp [hne, NRing.mul_zero]
    · have hj0 : j.val = 0 := by omega
      have hne_rhs : ¬ (j.val = i.val + (m + 1)) := by omega
      simp only [hne_rhs, ↓reduceIte]
      apply NRing.finSum_eq_zero
      intro r
      have hne : ¬ (j.val = r.val + 1) := by omega
      simp [hne, NRing.mul_zero]

theorem jordanShift_npow_corner (N : Nat) :
    NRing.npow (jordanShift K N) N ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ = 1 := by
  rw [jordanShift_npow_apply]
  simp

theorem jordanShift_evalUnivar_apply (N : Nat) (f : List K) (k : Nat)
    (i j : Fin (N + 1)) (hij : j.val = i.val + k) :
    KAlg.evalUnivar f (jordanShift K N) i j = KAlg.coeff f k := by
  induction f generalizing k i j with
  | nil =>
    simp [KAlg.evalUnivar, KAlg.coeff]
  | cons c cs ih =>
    simp only [KAlg.evalUnivar, add_apply, kalg_smul_apply, one_apply]
    cases k with
    | zero =>
      have heq : i = j := Fin.ext (by omega)
      subst heq
      simp only [↓reduceIte, NRing.mul_one, KAlg.coeff]
      rw [jordanShift_mul_apply]
      split
      · rename_i hlt
        -- Wait: evalUnivar cs J is upper-triangular! So entry (i+1, i) is 0!
        have hup : IsUpper (KAlg.evalUnivar cs (jordanShift K N)) := by
          clear ih
          induction cs with
          | nil => exact isUpper_zero
          | cons c' cs' ihu =>
            exact isUpper_add (isUpper_smul c' isUpper_one)
              (isUpper_mul (jordanShift_isUpper N) ihu)
        rw [hup ⟨i.val + 1, hlt⟩ i (by simp), NRing.add_zero]
      · rw [NRing.add_zero]
    | succ m =>
      have hne : i ≠ j := fun h => by subst h; omega
      simp only [hne, ↓reduceIte, NRing.mul_zero, CRing.zero_add, KAlg.coeff]
      rw [jordanShift_mul_apply]
      have hlt : i.val + 1 < N + 1 := by
        have := j.isLt
        omega
      simp only [hlt, ↓reduceDIte]
      exact ih m ⟨i.val + 1, hlt⟩ j (by simp; omega)

theorem jordanShift_evalUnivar_corner (N : Nat) (f : List K) :
    KAlg.evalUnivar f (jordanShift K N) ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ =
      KAlg.coeff f N :=
  jordanShift_evalUnivar_apply N f N ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ (by simp)

end Mat
end CatalyticN12
