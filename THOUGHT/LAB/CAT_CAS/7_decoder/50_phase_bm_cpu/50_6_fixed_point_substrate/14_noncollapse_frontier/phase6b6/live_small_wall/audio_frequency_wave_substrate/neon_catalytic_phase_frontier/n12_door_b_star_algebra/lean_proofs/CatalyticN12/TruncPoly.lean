-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.Mat
import CatalyticN12.FiniteDiff

/-!
# Truncated Polynomial Ring `K[ε]/(ε^n)` and Matrix Trace (`CatalyticN12.TruncPoly`)

Zero-Mathlib formalization of:
  * `TruncPoly K n` (wrapper structure around `Fin n → K`, preventing any typeclass collision
    with `Mat`) representing `K[ε]/(ε^n)` with exact Cauchy product.
  * `CRing (TruncPoly K n)` and `KAlg K (TruncPoly K n)`.
  * `Mat.instKAlgTrunc`: canonical `K`-algebra structure on `Mat (TruncPoly K n) m`.
  * `IsConstPoly`, `truncPoly`, `truncPolyMat`, and exact degree-`d` linearization lemmas.
  * `Mat.trace` on `Mat R m` (`[CRing R]`) with linearity, cyclicity (`tr(AB) = tr(BA)`),
    and `tr(I_m) = natCastK m`.
-/

namespace CatalyticN12

universe u

-- =========================================================================
-- 1. Helper `sumRange` for Clean Cauchy-Product Proofs
-- =========================================================================

section SumRange

variable {K : Type u} [CRing K]

def sumRange : Nat → (Nat → K) → K
  | 0, _ => 0
  | n + 1, f => sumRange n f + f n

@[simp] theorem sumRange_zero_len (f : Nat → K) : sumRange 0 f = 0 := rfl

theorem sumRange_congr {n : Nat} {f g : Nat → K} (h : ∀ k, k < n → f k = g k) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [sumRange]
    rw [ih (fun k hk => h k (by omega)), h m (Nat.lt_succ_self m)]

theorem sumRange_zero (n : Nat) : sumRange n (fun _ => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [sumRange, ih, NRing.add_zero]

theorem sumRange_eq_zero {n : Nat} {f : Nat → K} (h : ∀ k, k < n → f k = 0) :
    sumRange n f = 0 := by
  rw [sumRange_congr h]
  exact sumRange_zero n

theorem sumRange_add (n : Nat) (f g : Nat → K) :
    sumRange n (fun k => f k + g k) = sumRange n f + sumRange n g := by
  induction n with
  | zero => simp [sumRange]
  | succ m ih =>
    simp only [sumRange, ih]
    let a := sumRange m f; let b := sumRange m g
    let c := f m; let d := g m
    change (a + b) + (c + d) = (a + c) + (b + d)
    calc
      (a + b) + (c + d) = ((a + b) + c) + d := (CRing.add_assoc (a + b) c d).symm
      _ = (a + (b + c)) + d := by rw [CRing.add_assoc a b c]
      _ = (a + (c + b)) + d := by rw [CRing.add_comm b c]
      _ = ((a + c) + b) + d := by rw [← CRing.add_assoc a c b]
      _ = (a + c) + (b + d) := CRing.add_assoc (a + c) b d

theorem sumRange_mul_left (n : Nat) (c : K) (f : Nat → K) :
    c * sumRange n f = sumRange n (fun k => c * f k) := by
  induction n with
  | zero => simp [sumRange]
  | succ m ih => simp only [sumRange, CRing.left_distrib, ih]

theorem sumRange_mul_right (n : Nat) (f : Nat → K) (c : K) :
    sumRange n f * c = sumRange n (fun k => f k * c) := by
  induction n with
  | zero => simp [sumRange]
  | succ m ih => simp only [sumRange, NRing.right_distrib, ih]

theorem sumRange_shift (n : Nat) (f : Nat → K) :
    sumRange (n + 1) f = f 0 + sumRange n (fun k => f (k + 1)) := by
  induction n with
  | zero => simp [sumRange, CRing.zero_add]
  | succ m ih =>
    change sumRange (m + 1) f + f (m + 1) = f 0 + (sumRange m (fun k => f (k + 1)) + f (m + 1))
    rw [ih, CRing.add_assoc]

theorem sumRange_peel (m : Nat) (f : Nat → K) :
    sumRange (m + 2) f = f 0 + sumRange m (fun k => f (k + 1)) + f (m + 1) := by
  change sumRange (m + 1) f + f (m + 1) = _
  rw [sumRange_shift]

theorem sumRange_rev (m : Nat) (f : Nat → K) :
    sumRange (m + 1) (fun k => f (m - k)) = sumRange (m + 1) f := by
  induction m generalizing f with
  | zero => simp [sumRange]
  | succ n ih =>
    rw [sumRange_shift]
    have h0 : n + 1 - 0 = n + 1 := by omega
    rw [h0]
    have hsub : sumRange (n + 1) (fun k => f (n + 1 - (k + 1))) =
        sumRange (n + 1) (fun k => f (n - k)) := by
      apply sumRange_congr
      intro k _
      have : n + 1 - (k + 1) = n - k := by omega
      rw [this]
    rw [hsub, ih f, CRing.add_comm]
    rfl

theorem sumRange_triangle (m : Nat) (f : Nat → Nat → K) :
    sumRange (m + 1) (fun r => sumRange (r + 1) (fun i => f i (r - i))) =
      sumRange (m + 1) (fun i => sumRange (m - i + 1) (fun j => f i j)) := by
  induction m with
  | zero => simp [sumRange]
  | succ n ih =>
    change sumRange (n + 1) (fun r => sumRange (r + 1) (fun i => f i (r - i))) +
        sumRange (n + 2) (fun i => f i (n + 1 - i)) =
      sumRange (n + 1) (fun i => sumRange (n + 1 - i + 1) (fun j => f i j)) +
        sumRange (n + 1 - (n + 1) + 1) (fun j => f (n + 1) j)
    rw [ih]
    have hsplit :
        sumRange (n + 2) (fun i => f i (n + 1 - i)) =
          sumRange (n + 1) (fun i => f i (n + 1 - i)) + f (n + 1) 0 := by
      change sumRange (n + 1) (fun i => f i (n + 1 - i)) + f (n + 1) (n + 1 - (n + 1)) = _
      rw [Nat.sub_self]
    rw [hsplit, ← CRing.add_assoc, ← sumRange_add]
    have hcomb :
        sumRange (n + 1) (fun i =>
            sumRange (n - i + 1) (fun j => f i j) + f i (n + 1 - i)) =
          sumRange (n + 1) (fun i => sumRange (n + 1 - i + 1) (fun j => f i j)) := by
      apply sumRange_congr
      intro i hi
      have heq : n + 1 - i = n - i + 1 := by omega
      rw [heq]
      rfl
    rw [hcomb]
    have hlast : sumRange (n + 1 - (n + 1) + 1) (fun j => f (n + 1) j) = f (n + 1) 0 := by
      simp [sumRange, CRing.zero_add]
    rw [hlast]

theorem sumRange_single (n k : Nat) (hk : k < n) (f : Nat → K)
    (h : ∀ i, i < n → i ≠ k → f i = 0) :
    sumRange n f = f k := by
  induction n with
  | zero => omega
  | succ m ih =>
    simp only [sumRange]
    by_cases hkm : k = m
    · subst hkm
      rw [sumRange_eq_zero (fun i hi => h i (by omega) (by omega)), CRing.zero_add]
    · have hlt : k < m := by omega
      rw [ih hlt (fun i hi hne => h i (by omega) hne),
        h m (Nat.lt_succ_self m) (Ne.symm hkm), NRing.add_zero]

end SumRange

-- =========================================================================
-- 2. Truncated Polynomial Ring `TruncPoly K n` (`K[ε]/(ε^n)`)
-- =========================================================================

/-- Truncated polynomials `K[ε]/(ε^n)` represented as coefficient tuples `Fin n → K`. -/
structure TruncPoly (K : Type u) (n : Nat) where
  coeff : Fin n → K

namespace TruncPoly

variable {K : Type u} [CRing K]

def coeffAt {n : Nat} (a : TruncPoly K n) (k : Nat) : K :=
  if h : k < n then a.coeff ⟨k, h⟩ else 0

@[simp] theorem coeffAt_lt {n : Nat} (a : TruncPoly K n) {k : Nat} (h : k < n) :
    coeffAt a k = a.coeff ⟨k, h⟩ := by
  simp [coeffAt, h]

def zero (n : Nat) : TruncPoly K n := ⟨fun _ => 0⟩

def one (n : Nat) : TruncPoly K n := ⟨fun d => if d.val = 0 then 1 else 0⟩

def add {n : Nat} (a b : TruncPoly K n) : TruncPoly K n := ⟨fun d => a.coeff d + b.coeff d⟩

def neg {n : Nat} (a : TruncPoly K n) : TruncPoly K n := ⟨fun d => -(a.coeff d)⟩

def smul {n : Nat} (c : K) (a : TruncPoly K n) : TruncPoly K n := ⟨fun d => c * a.coeff d⟩

def mul {n : Nat} (a b : TruncPoly K n) : TruncPoly K n :=
  ⟨fun d => sumRange (d.val + 1) (fun k => coeffAt a k * coeffAt b (d.val - k))⟩

def constPoly {n : Nat} (c : K) : TruncPoly K n :=
  ⟨fun d => if d.val = 0 then c else 0⟩

/-- Formal indeterminate `ε` in `TruncPoly K (N + 1)` (nonzero when `1 ≤ N`). -/
def eps (N : Nat) : TruncPoly K (N + 1) :=
  ⟨fun d => if d.val = 1 then 1 else 0⟩

instance instZero {n : Nat} : Zero (TruncPoly K n) := ⟨zero n⟩
instance instOne {n : Nat} : One (TruncPoly K n) := ⟨one n⟩
instance instAdd {n : Nat} : Add (TruncPoly K n) := ⟨add⟩
instance instNeg {n : Nat} : Neg (TruncPoly K n) := ⟨neg⟩
instance instMul {n : Nat} : Mul (TruncPoly K n) := ⟨mul⟩

@[simp] theorem zero_coeff {n : Nat} (d : Fin n) : (0 : TruncPoly K n).coeff d = 0 := rfl
@[simp] theorem one_coeff {n : Nat} (d : Fin n) :
    (1 : TruncPoly K n).coeff d = if d.val = 0 then 1 else 0 := rfl
@[simp] theorem add_coeff {n : Nat} (a b : TruncPoly K n) (d : Fin n) :
    (a + b).coeff d = a.coeff d + b.coeff d := rfl
@[simp] theorem neg_coeff {n : Nat} (a : TruncPoly K n) (d : Fin n) :
    (-a).coeff d = -(a.coeff d) := rfl
@[simp] theorem smul_coeff {n : Nat} (c : K) (a : TruncPoly K n) (d : Fin n) :
    (smul c a).coeff d = c * a.coeff d := rfl
@[simp] theorem mul_coeff {n : Nat} (a b : TruncPoly K n) (d : Fin n) :
    (a * b).coeff d = sumRange (d.val + 1) (fun k => coeffAt a k * coeffAt b (d.val - k)) := rfl

omit [CRing K] in
theorem ext {n : Nat} {a b : TruncPoly K n} (h : ∀ d, a.coeff d = b.coeff d) : a = b := by
  cases a; cases b
  congr
  funext d
  exact h d

instance instCRing {n : Nat} : CRing (TruncPoly K n) where
  add_assoc := fun a b c => ext fun d => CRing.add_assoc (a.coeff d) (b.coeff d) (c.coeff d)
  add_comm := fun a b => ext fun d => CRing.add_comm (a.coeff d) (b.coeff d)
  zero_add := fun a => ext fun d => CRing.zero_add (a.coeff d)
  add_neg := fun a => ext fun d => CRing.add_neg (a.coeff d)
  mul_assoc := fun a b c => ext fun d => by
    simp only [mul_coeff]
    have hL :
        sumRange (d.val + 1) (fun r => coeffAt (a * b) r * coeffAt c (d.val - r)) =
          sumRange (d.val + 1) (fun r =>
            sumRange (r + 1) (fun i => (coeffAt a i * coeffAt b (r - i)) * coeffAt c (d.val - r))) := by
      apply sumRange_congr
      intro r hr
      have hrn : r < n := by have := d.isLt; omega
      rw [coeffAt_lt (a * b) hrn]
      simp only [mul_coeff]
      exact sumRange_mul_right (r + 1) _ _
    have hR :
        sumRange (d.val + 1) (fun i => coeffAt a i * coeffAt (b * c) (d.val - i)) =
          sumRange (d.val + 1) (fun i =>
            sumRange (d.val - i + 1) (fun j => coeffAt a i * (coeffAt b j * coeffAt c (d.val - i - j)))) := by
      apply sumRange_congr
      intro i hi
      have hdn : d.val - i < n := by have := d.isLt; omega
      rw [coeffAt_lt (b * c) hdn]
      simp only [mul_coeff]
      exact sumRange_mul_left (d.val - i + 1) _ _
    rw [hL, hR]
    let g : Nat → Nat → K := fun i j => coeffAt a i * (coeffAt b j * coeffAt c (d.val - i - j))
    have hL2 :
        sumRange (d.val + 1) (fun r =>
          sumRange (r + 1) (fun i => (coeffAt a i * coeffAt b (r - i)) * coeffAt c (d.val - r))) =
        sumRange (d.val + 1) (fun r => sumRange (r + 1) (fun i => g i (r - i))) := by
      apply sumRange_congr
      intro r hr
      apply sumRange_congr
      intro i hi
      dsimp only [g]
      have hsub : d.val - i - (r - i) = d.val - r := by omega
      rw [hsub, CRing.mul_assoc]
    rw [hL2]
    exact sumRange_triangle d.val g
  mul_comm := fun a b => ext fun d => by
    simp only [mul_coeff]
    rw [← sumRange_rev d.val (fun k => coeffAt a k * coeffAt b (d.val - k))]
    apply sumRange_congr
    intro k hk
    have hsub : d.val - (d.val - k) = k := by omega
    rw [hsub, CRing.mul_comm]
  one_mul := fun a => ext fun d => by
    simp only [mul_coeff]
    rw [sumRange_single (d.val + 1) 0 (Nat.zero_lt_succ d.val)]
    · have h0n : 0 < n := by have := d.isLt; omega
      have hdn : d.val - 0 = d.val := Nat.sub_zero d.val
      rw [coeffAt_lt (1 : TruncPoly K n) h0n, hdn, coeffAt_lt a d.isLt]
      simp [CRing.one_mul]
    · intro k hk hne
      have hkn : k < n := by have := d.isLt; omega
      rw [coeffAt_lt (1 : TruncPoly K n) hkn]
      simp [hne, NRing.zero_mul]
  left_distrib := fun a b c => ext fun d => by
    simp only [mul_coeff, add_coeff, ← sumRange_add]
    apply sumRange_congr
    intro k hk
    have hdn : d.val - k < n := by have := d.isLt; omega
    rw [coeffAt_lt (b + c) hdn, coeffAt_lt b hdn, coeffAt_lt c hdn, add_coeff, CRing.left_distrib]

instance instKAlg {n : Nat} : KAlg K (TruncPoly K n) where
  smul := smul
  smul_zero := fun k => ext fun _ => NRing.mul_zero k
  zero_smul := fun a => ext fun d => NRing.zero_mul (a.coeff d)
  one_smul := fun a => ext fun d => CRing.one_mul (a.coeff d)
  smul_add := fun k a b => ext fun d => CRing.left_distrib k (a.coeff d) (b.coeff d)
  add_smul := fun k l a => ext fun d => NRing.right_distrib k l (a.coeff d)
  mul_smul := fun k l a => ext fun d => CRing.mul_assoc k l (a.coeff d)
  smul_mul_left := fun k a b => ext fun d => by
    simp only [mul_coeff, smul_coeff, sumRange_mul_left]
    apply sumRange_congr
    intro r hr
    have hrn : r < n := by have := d.isLt; omega
    rw [coeffAt_lt (smul k a) hrn, coeffAt_lt a hrn, smul_coeff, CRing.mul_assoc]
  smul_mul_right := fun k a b => ext fun d => by
    simp only [mul_coeff, smul_coeff, sumRange_mul_left]
    apply sumRange_congr
    intro r hr
    have hdn : d.val - r < n := by have := d.isLt; omega
    rw [coeffAt_lt (smul k b) hdn, coeffAt_lt b hdn, smul_coeff, ← CRing.mul_assoc,
      CRing.mul_comm (coeffAt a r) k, CRing.mul_assoc]

@[simp] theorem kalg_smul_coeff {n : Nat} (c : K) (a : TruncPoly K n) (d : Fin n) :
    (KAlg.act c a).coeff d = c * a.coeff d := rfl

theorem constPoly_mul {n : Nat} (c : K) (a : TruncPoly K n) :
    constPoly c * a = smul c a := by
  apply ext
  intro d
  simp only [mul_coeff, smul_coeff]
  rw [sumRange_single (d.val + 1) 0 (Nat.zero_lt_succ d.val)]
  · have h0n : 0 < n := by have := d.isLt; omega
    rw [coeffAt_lt (constPoly c) h0n, Nat.sub_zero, coeffAt_lt a d.isLt]
    simp [constPoly]
  · intro k hk hne
    have hkn : k < n := by have := d.isLt; omega
    rw [coeffAt_lt (constPoly c) hkn]
    simp [constPoly, hne, NRing.zero_mul]

/-- Constant-polynomial predicate: all coefficients at degree `≥ 1` vanish. -/
def IsConstPoly {n : Nat} (a : TruncPoly K n) : Prop :=
  ∀ d : Fin n, 1 ≤ d.val → a.coeff d = 0

theorem isConstPoly_zero {n : Nat} : IsConstPoly (0 : TruncPoly K n) := fun _ _ => rfl

theorem isConstPoly_one {n : Nat} : IsConstPoly (1 : TruncPoly K n) := by
  intro d hd
  simp only [one_coeff]
  have hne : d.val ≠ 0 := by omega
  simp [hne]

theorem isConstPoly_add {n : Nat} {a b : TruncPoly K n}
    (ha : IsConstPoly a) (hb : IsConstPoly b) : IsConstPoly (a + b) := by
  intro d hd
  simp only [add_coeff, ha d hd, hb d hd, NRing.add_zero]

theorem isConstPoly_smul {n : Nat} (c : K) {a : TruncPoly K n}
    (ha : IsConstPoly a) : IsConstPoly (KAlg.act c a) := by
  intro d hd
  simp only [kalg_smul_coeff, ha d hd, NRing.mul_zero]

theorem isConstPoly_mul {n : Nat} {a b : TruncPoly K n}
    (ha : IsConstPoly a) (hb : IsConstPoly b) : IsConstPoly (a * b) := by
  intro d hd
  simp only [mul_coeff]
  apply sumRange_eq_zero
  intro k hk
  by_cases hk0 : k = 0
  · subst hk0
    have hdn : d.val - 0 < n := by have := d.isLt; omega
    rw [coeffAt_lt b hdn, hb ⟨d.val - 0, hdn⟩ (by simp; omega), NRing.mul_zero]
  · have hkn : k < n := by have := d.isLt; omega
    rw [coeffAt_lt a hkn, ha ⟨k, hkn⟩ (by simp; omega), NRing.zero_mul]

/-- Truncate a `TruncPoly K n` to degrees `< d`. -/
def truncPoly {n : Nat} (d : Nat) (a : TruncPoly K n) : TruncPoly K n :=
  ⟨fun e => if e.val < d then a.coeff e else 0⟩

theorem truncPoly_lt {n : Nat} (d : Nat) (a : TruncPoly K n) {e : Fin n} (h : e.val < d) :
    (truncPoly d a).coeff e = a.coeff e := by simp [truncPoly, h]

theorem truncPoly_ge {n : Nat} (d : Nat) (a : TruncPoly K n) {e : Fin n} (h : d ≤ e.val) :
    (truncPoly d a).coeff e = 0 := by
  have hnot : ¬ (e.val < d) := by omega
  simp [truncPoly, hnot]

theorem mul_zero_deg {n : Nat} (a b : TruncPoly K n) {d : Fin n} (hd : d.val = 0) :
    (a * b).coeff d = a.coeff d * b.coeff d := by
  simp only [mul_coeff, hd, sumRange, CRing.zero_add, Nat.sub_zero]
  have h0 : 0 < n := by have := d.isLt; omega
  rw [coeffAt_lt a h0, coeffAt_lt b h0]
  have hdeq : (⟨0, h0⟩ : Fin n) = d := Fin.ext hd.symm
  rw [hdeq]

theorem mul_agree_lt {n : Nat} (d : Nat) {a a' b b' : TruncPoly K n}
    (ha : ∀ e : Fin n, e.val < d → a.coeff e = a'.coeff e)
    (hb : ∀ e : Fin n, e.val < d → b.coeff e = b'.coeff e) :
    ∀ e : Fin n, e.val < d → (a * b).coeff e = (a' * b').coeff e := by
  intro e he
  simp only [mul_coeff]
  apply sumRange_congr
  intro k hk
  have hkn : k < n := by have := e.isLt; omega
  have hdn : e.val - k < n := by have := e.isLt; omega
  rw [coeffAt_lt a hkn, coeffAt_lt a' hkn, coeffAt_lt b hdn, coeffAt_lt b' hdn,
    ha ⟨k, hkn⟩ (by simp; omega), hb ⟨e.val - k, hdn⟩ (by simp; omega)]

/-- Exact degree-`d` linearization of Cauchy multiplication in `TruncPoly K n` (`1 ≤ d`). -/
theorem mul_deg_linear {n : Nat} {d : Fin n} (hd : 1 ≤ d.val) (a b : TruncPoly K n) :
    (a * b).coeff d =
      (truncPoly d.val a * truncPoly d.val b).coeff d +
        a.coeff ⟨0, by omega⟩ * b.coeff d + a.coeff d * b.coeff ⟨0, by omega⟩ := by
  have h0n : 0 < n := by omega
  let d0 : Fin n := ⟨0, h0n⟩
  have hd2 : d.val + 1 = (d.val - 1) + 2 := by omega
  have hd1 : (d.val - 1) + 1 = d.val := by omega
  simp only [mul_coeff]
  have hLHS :
      sumRange (d.val + 1) (fun k => coeffAt a k * coeffAt b (d.val - k)) =
        a.coeff d0 * b.coeff d +
          sumRange (d.val - 1) (fun k => coeffAt a (k + 1) * coeffAt b (d.val - (k + 1))) +
            a.coeff d * b.coeff d0 := by
    rw [hd2, sumRange_peel, hd1, Nat.sub_zero, Nat.sub_self,
      coeffAt_lt a h0n, coeffAt_lt b d.isLt, coeffAt_lt a d.isLt, coeffAt_lt b h0n]
  have hTR :
      sumRange (d.val + 1) (fun k => coeffAt (truncPoly d.val a) k * coeffAt (truncPoly d.val b) (d.val - k)) =
        sumRange (d.val - 1) (fun k => coeffAt a (k + 1) * coeffAt b (d.val - (k + 1))) := by
    rw [hd2, sumRange_peel, hd1, Nat.sub_zero, Nat.sub_self,
      coeffAt_lt (truncPoly d.val a) h0n, coeffAt_lt (truncPoly d.val b) d.isLt,
      coeffAt_lt (truncPoly d.val a) d.isLt, coeffAt_lt (truncPoly d.val b) h0n,
      truncPoly_ge d.val b (Nat.le_refl _), truncPoly_ge d.val a (Nat.le_refl _),
      NRing.mul_zero, NRing.zero_mul, CRing.zero_add, NRing.add_zero]
    apply sumRange_congr
    intro k hk
    have hk1n : k + 1 < n := by have := d.isLt; omega
    have hdn : d.val - (k + 1) < n := by have := d.isLt; omega
    rw [coeffAt_lt (truncPoly d.val a) hk1n, coeffAt_lt (truncPoly d.val b) hdn,
      coeffAt_lt a hk1n, coeffAt_lt b hdn,
      truncPoly_lt d.val a (by simp; omega), truncPoly_lt d.val b (by simp; omega)]
  rw [hLHS, hTR]
  let m := sumRange (d.val - 1) (fun k => coeffAt a (k + 1) * coeffAt b (d.val - (k + 1)))
  let x := a.coeff d0 * b.coeff d
  let y := a.coeff d * b.coeff d0
  change (x + m) + y = (m + x) + y
  rw [CRing.add_comm x m]

theorem finSum_coeff {n m : Nat} (f : Fin m → TruncPoly K n) (d : Fin n) :
    (NRing.finSum f).coeff d = NRing.finSum (fun i : Fin m => (f i).coeff d) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [NRing.finSum, add_coeff, ih]

end TruncPoly

-- =========================================================================
-- 3. `K`-Algebra Structure on `Mat (TruncPoly K n) m` & Matrix Trace
-- =========================================================================

namespace Mat

variable {K : Type u} [CRing K]

/-- Scalar `K`-action on `Mat (TruncPoly K n) m`. -/
def smulBase {n m : Nat} (c : K) (A : Mat (TruncPoly K n) m) : Mat (TruncPoly K n) m :=
  fun i j => TruncPoly.smul c (A i j)

/-- `Mat (TruncPoly K n) m` as an associative `K`-algebra (scalars in `K`, entries in `K[ε]/(ε^n)`). -/
instance instKAlgTrunc {n m : Nat} : KAlg K (Mat (TruncPoly K n) m) where
  smul := smulBase
  smul_zero := fun k => ext fun _ _ => TruncPoly.ext fun _ => NRing.mul_zero k
  zero_smul := fun A => ext fun i j => TruncPoly.ext fun d => NRing.zero_mul ((A i j).coeff d)
  one_smul := fun A => ext fun i j => TruncPoly.ext fun d => CRing.one_mul ((A i j).coeff d)
  smul_add := fun k A B => ext fun i j => TruncPoly.ext fun d =>
    CRing.left_distrib k ((A i j).coeff d) ((B i j).coeff d)
  add_smul := fun k l A => ext fun i j => TruncPoly.ext fun d =>
    NRing.right_distrib k l ((A i j).coeff d)
  mul_smul := fun k l A => ext fun i j => TruncPoly.ext fun d =>
    CRing.mul_assoc k l ((A i j).coeff d)
  smul_mul_left := fun k A B => ext fun i j => by
    simp only [mul_apply, smulBase]
    have hsm : ∀ r : Fin m, TruncPoly.smul k (A i r) * B r j =
        KAlg.act k (A i r * B r j) := fun r =>
      @KAlg.smul_mul_left K (TruncPoly K n) _ _ k (A i r) (B r j)
    rw [NRing.finSum_congr hsm, ← KAlg.smul_finSum]
    rfl
  smul_mul_right := fun k A B => ext fun i j => by
    simp only [mul_apply, smulBase]
    have hsm : ∀ r : Fin m, A i r * TruncPoly.smul k (B r j) =
        KAlg.act k (A i r * B r j) := fun r =>
      @KAlg.smul_mul_right K (TruncPoly K n) _ _ k (A i r) (B r j)
    rw [NRing.finSum_congr hsm, ← KAlg.smul_finSum]
    rfl

@[simp] theorem kalgTrunc_smul_coeff {n m : Nat} (c : K) (A : Mat (TruncPoly K n) m)
    (i j : Fin m) (d : Fin n) :
    (KAlg.act c A i j).coeff d = c * (A i j).coeff d := rfl

/-- Truncate every entry of `M : Mat (TruncPoly K n) m` to `ε`-degrees `< d`. -/
def truncPolyMat {n m : Nat} (d : Nat) (M : Mat (TruncPoly K n) m) : Mat (TruncPoly K n) m :=
  fun i j => TruncPoly.truncPoly d (M i j)

theorem truncPolyMat_lt {n m : Nat} (d : Nat) (M : Mat (TruncPoly K n) m)
    (i j : Fin m) {e : Fin n} (h : e.val < d) :
    (truncPolyMat d M i j).coeff e = (M i j).coeff e :=
  TruncPoly.truncPoly_lt d (M i j) h

theorem truncPolyMat_ge {n m : Nat} (d : Nat) (M : Mat (TruncPoly K n) m)
    (i j : Fin m) {e : Fin n} (h : d ≤ e.val) :
    (truncPolyMat d M i j).coeff e = 0 :=
  TruncPoly.truncPoly_ge d (M i j) h

/-- Matrix trace `tr(M) = ∑_i M_{i,i}` over ANY commutative ring `R`. -/
def trace {R : Type u} [CRing R] {m : Nat} (M : Mat R m) : R :=
  NRing.finSum (fun i : Fin m => M i i)

theorem trace_zero {R : Type u} [CRing R] {m : Nat} :
    trace (0 : Mat R m) = 0 :=
  NRing.finSum_zero

theorem trace_add {R : Type u} [CRing R] {m : Nat} (A B : Mat R m) :
    trace (A + B) = trace A + trace B :=
  NRing.finSum_add (fun i => A i i) (fun i => B i i)

theorem trace_smul {R : Type u} [CRing R] {m : Nat} (c : R) (A : Mat R m) :
    trace (Mat.smul c A) = c * trace A := by
  unfold trace
  rw [NRing.finSum_mul_left]
  rfl

theorem trace_smulBase {n m : Nat} (c : K) (A : Mat (TruncPoly K n) m) :
    trace (KAlg.act c A) = KAlg.act c (trace A) := by
  unfold trace
  rw [KAlg.smul_finSum]
  rfl

theorem trace_cyclic {R : Type u} [CRing R] {m : Nat} (A B : Mat R m) :
    trace (A * B) = trace (B * A) := by
  unfold trace
  simp only [mul_apply]
  rw [NRing.finSum_swap]
  apply NRing.finSum_congr
  intro r
  apply NRing.finSum_congr
  intro i
  exact CRing.mul_comm (A i r) (B r i)

theorem finSum_const_one {R : Type u} [CRing R] (m : Nat) :
    NRing.finSum (fun _ : Fin m => (1 : R)) = FiniteDiff.natCastK m := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [NRing.finSum, FiniteDiff.natCastK]
    exact congrArg (· + 1) ih

theorem trace_one {R : Type u} [CRing R] (m : Nat) :
    trace (1 : Mat R m) = FiniteDiff.natCastK m := by
  unfold trace
  rw [NRing.finSum_congr (g := fun _ : Fin m => (1 : R)) (fun i => by simp [one_apply])]
  exact finSum_const_one m

end Mat
end CatalyticN12
