-- SPDX-License-Identifier: Apache-2.0
/-!
# Zero-Mathlib Non-Commutative Rings and Associative K-Algebras (`CatalyticN12.Ring`)

Defines:
  * `CRing K` : commutative unital scalar coefficient ring `K` (e.g., `Int`, `Rat`, `F_p`).
  * `NRing A` : general associative unital ring `A` (**NO `mul_comm`**!).
  * `KAlg K A` : associative unital `K`-algebra (central scalar action `smul : K → A → A`).
  * `finSum` : finite sums over `Fin n` in any `NRing` / `CRing`.
-/

namespace CatalyticN12

universe u v

/-- Commutative unital base ring `K` for scalar coefficients (zero Mathlib). -/
class CRing (K : Type u) extends Add K, Mul K, Neg K, Zero K, One K where
  add_assoc : ∀ a b c : K, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : K, a + b = b + a
  zero_add : ∀ a : K, 0 + a = a
  add_neg : ∀ a : K, a + (-a) = 0
  mul_assoc : ∀ a b c : K, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : K, a * b = b * a
  one_mul : ∀ a : K, 1 * a = a
  left_distrib : ∀ a b c : K, a * (b + c) = a * b + a * c

/-- General (NOT necessarily commutative) associative unital ring `A` (zero Mathlib, NO `mul_comm`). -/
class NRing (A : Type v) extends Add A, Mul A, Neg A, Zero A, One A where
  add_assoc : ∀ a b c : A, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : A, a + b = b + a
  zero_add : ∀ a : A, 0 + a = a
  add_neg : ∀ a : A, a + (-a) = 0
  mul_assoc : ∀ a b c : A, (a * b) * c = a * (b * c)
  one_mul : ∀ a : A, 1 * a = a
  mul_one : ∀ a : A, a * 1 = a
  left_distrib : ∀ a b c : A, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : A, (a + b) * c = a * c + b * c

/-- Associative unital `K`-algebra `A` (NOT necessarily commutative; scalars `K` are central). -/
class KAlg (K : Type u) (A : Type v) [CRing K] extends NRing A where
  smul : K → A → A
  smul_zero : ∀ k : K, smul k 0 = 0
  zero_smul : ∀ a : A, smul 0 a = 0
  one_smul : ∀ a : A, smul 1 a = a
  smul_add : ∀ (k : K) (a b : A), smul k (a + b) = smul k a + smul k b
  add_smul : ∀ (k l : K) (a : A), smul (k + l) a = smul k a + smul l a
  mul_smul : ∀ (k l : K) (a : A), smul (k * l) a = smul k (smul l a)
  smul_mul_left : ∀ (k : K) (a b : A), smul k a * b = smul k (a * b)
  smul_mul_right : ∀ (k : K) (a b : A), a * smul k b = smul k (a * b)

namespace NRing

variable {A : Type v} [NRing A]

@[simp] theorem add_zero (a : A) : a + 0 = a := by
  rw [NRing.add_comm, NRing.zero_add]

@[simp] theorem neg_add (a : A) : (-a) + a = 0 := by
  rw [NRing.add_comm, NRing.add_neg]

theorem add_left_cancel {a b c : A} (h : a + b = a + c) : b = c := by
  have h1 := congrArg ((-a) + ·) h
  rw [← NRing.add_assoc, ← NRing.add_assoc, neg_add, NRing.zero_add, NRing.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : A} (h : b + a = c + a) : b = c := by
  apply add_left_cancel (a := a)
  rw [NRing.add_comm a b, NRing.add_comm a c]
  exact h

@[simp] theorem mul_zero (a : A) : a * 0 = 0 := by
  apply add_left_cancel (a := a * 0)
  rw [← NRing.left_distrib, add_zero, add_zero]

@[simp] theorem zero_mul (a : A) : 0 * a = 0 := by
  apply add_left_cancel (a := 0 * a)
  rw [← NRing.right_distrib, add_zero, add_zero]

theorem neg_eq_of_add_eq_zero {a b : A} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [NRing.add_neg, h]

@[simp] theorem neg_zero : -(0 : A) = 0 :=
  neg_eq_of_add_eq_zero (add_zero 0)

@[simp] theorem neg_neg (a : A) : -(-a) = a :=
  neg_eq_of_add_eq_zero (neg_add a)

theorem neg_add_rev (a b : A) : -(a + b) = (-a) + (-b) := by
  apply neg_eq_of_add_eq_zero
  calc
    (a + b) + ((-a) + (-b))
        = (a + (-a)) + (b + (-b)) := by
            rw [NRing.add_assoc, ← NRing.add_assoc b (-a) (-b),
                NRing.add_comm b (-a), NRing.add_assoc (-a) b (-b), ← NRing.add_assoc]
    _ = 0 + 0 := by rw [NRing.add_neg, NRing.add_neg]
    _ = 0 := add_zero 0

theorem mul_neg (a b : A) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← NRing.left_distrib, NRing.add_neg, mul_zero]

theorem neg_mul (a b : A) : (-a) * b = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← NRing.right_distrib, NRing.add_neg, zero_mul]

/-- Non-commutative natural power `a^k`. -/
def npow (a : A) : Nat → A
  | 0 => 1
  | k + 1 => npow a k * a

@[simp] theorem npow_zero (a : A) : npow a 0 = 1 := rfl
@[simp] theorem npow_succ (a : A) (k : Nat) : npow a (k + 1) = npow a k * a := rfl
@[simp] theorem npow_one (a : A) : npow a 1 = a := NRing.one_mul a

/-- Finite sum `∑_{i : Fin n} f i` in any `NRing A`. -/
def finSum : {n : Nat} → (Fin n → A) → A
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

@[simp] theorem finSum_zero_len (f : Fin 0 → A) : finSum f = 0 := rfl

theorem finSum_congr {n : Nat} {f g : Fin n → A} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_zero {n : Nat} : finSum (fun _ : Fin n => (0 : A)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, add_zero]

theorem finSum_add {n : Nat} (f g : Fin n → A) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    let a := finSum (fun i => f i.castSucc)
    let b := finSum (fun i => g i.castSucc)
    let c := f (Fin.last k)
    let d := g (Fin.last k)
    change (a + b) + (c + d) = (a + c) + (b + d)
    calc
      (a + b) + (c + d) = ((a + b) + c) + d := (NRing.add_assoc (a + b) c d).symm
      _ = (a + (b + c)) + d := by rw [NRing.add_assoc a b c]
      _ = (a + (c + b)) + d := by rw [NRing.add_comm b c]
      _ = ((a + c) + b) + d := by rw [← NRing.add_assoc a c b]
      _ = (a + c) + (b + d) := NRing.add_assoc (a + c) b d

theorem finSum_neg {n : Nat} (f : Fin n → A) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, neg_add_rev]

theorem finSum_mul_left {n : Nat} (c : A) (f : Fin n → A) :
    c * finSum f = finSum (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, NRing.left_distrib, ih]

theorem finSum_mul_right {n : Nat} (f : Fin n → A) (c : A) :
    finSum f * c = finSum (fun i => f i * c) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, NRing.right_distrib, ih]

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → A) :
    finSum (fun i => finSum (fun j => f i j)) =
      finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_zero
  | succ k ih =>
    simp only [finSum]
    rw [ih, ← finSum_add]

theorem finSum_single {n : Nat} (k : Fin n) (f : Fin n → A)
    (h : ∀ i : Fin n, i ≠ k → f i = 0) :
    finSum f = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ m ih =>
    simp only [finSum]
    by_cases hk : k = Fin.last m
    · subst hk
      have h0 : finSum (fun i : Fin m => f i.castSucc) = 0 := by
        rw [finSum_congr (g := fun _ => 0)]
        · exact finSum_zero
        · intro i
          apply h
          intro heq
          have hlt := i.isLt
          have hv := congrArg Fin.val heq
          simp only [Fin.val_castSucc, Fin.val_last] at hv
          omega
      rw [h0, NRing.zero_add]
    · have hlt : k.val < m := by
        have := k.isLt
        have hne : k.val ≠ m := fun hv => hk (Fin.ext hv)
        omega
      let k' : Fin m := ⟨k.val, hlt⟩
      have hk_eq : k'.castSucc = k := Fin.ext rfl
      have hlast : f (Fin.last m) = 0 := h (Fin.last m) (Ne.symm hk)
      rw [hlast, add_zero]
      rw [ih k' (fun i => f i.castSucc) (fun i hi => h i.castSucc (fun heq => hi (Fin.ext (by
        have hv := congrArg Fin.val heq
        simpa [k'] using hv))))]
      rw [hk_eq]

theorem finSum_eq_zero {n : Nat} (f : Fin n → A) (h : ∀ i, f i = 0) :
    finSum f = 0 := by
  rw [finSum_congr h]
  exact finSum_zero

end NRing

/-- Every `CRing K` is canonically an `NRing K`. -/
instance CRing.toNRing (K : Type u) [CRing K] : NRing K where
  add_assoc := CRing.add_assoc
  add_comm := CRing.add_comm
  zero_add := CRing.zero_add
  add_neg := CRing.add_neg
  mul_assoc := CRing.mul_assoc
  one_mul := CRing.one_mul
  mul_one := fun a => by rw [CRing.mul_comm, CRing.one_mul]
  left_distrib := CRing.left_distrib
  right_distrib := fun a b c => by
    rw [CRing.mul_comm, CRing.left_distrib, CRing.mul_comm c a, CRing.mul_comm c b]

/-- Every `CRing K` is canonically a `KAlg K K`. -/
instance CRing.toKAlg (K : Type u) [CRing K] : KAlg K K where
  smul := fun k a => k * a
  smul_zero := fun k => NRing.mul_zero k
  zero_smul := fun a => NRing.zero_mul a
  one_smul := fun a => CRing.one_mul a
  smul_add := fun k a b => CRing.left_distrib k a b
  add_smul := fun k l a => NRing.right_distrib k l a
  mul_smul := fun k l a => CRing.mul_assoc k l a
  smul_mul_left := fun k a b => CRing.mul_assoc k a b
  smul_mul_right := fun k a b => by
    rw [← CRing.mul_assoc, CRing.mul_comm a k, CRing.mul_assoc]

namespace KAlg

/-- Clean scalar-action helper avoiding projection instance-parameter metavariables. -/
abbrev act {K : Type u} {A : Type v} [instK : CRing K] [instA : KAlg K A] (k : K) (a : A) : A :=
  @KAlg.smul K A instK instA k a

variable {K : Type u} {A : Type v} [CRing K] [KAlg K A]

theorem neg_smul (k : K) (a : A) : act (-k) a = -(act k a) := by
  symm
  apply NRing.neg_eq_of_add_eq_zero
  rw [← KAlg.add_smul, CRing.add_neg, KAlg.zero_smul]

theorem smul_neg (k : K) (a : A) : act k (-a) = -(act k a) := by
  symm
  apply NRing.neg_eq_of_add_eq_zero
  rw [← KAlg.smul_add, NRing.add_neg, KAlg.smul_zero]

theorem smul_finSum {n : Nat} (k : K) (f : Fin n → A) :
    act k (NRing.finSum f) = NRing.finSum (fun i => act k (f i)) := by
  induction n with
  | zero => exact KAlg.smul_zero k
  | succ m ih =>
    simp only [NRing.finSum, KAlg.smul_add, ih]

/-- Evaluate a univariate polynomial `f = [c_0, c_1, ..., c_d]` at `X : A`. -/
def evalUnivar (f : List K) (X : A) : A :=
  match f with
  | [] => 0
  | c :: cs => act c (1 : A) + X * evalUnivar cs X

/-- Coefficient of degree `d` in `f : List K`. -/
def coeff (f : List K) (d : Nat) : K :=
  match f, d with
  | [], _ => 0
  | c :: _, 0 => c
  | _ :: cs, k + 1 => coeff cs k

end KAlg

/-- Standard `CRing Int` instance for non-vacuity and concrete witnesses. -/
instance : CRing Int where
  add := Int.add
  mul := Int.mul
  neg := Int.neg
  zero := 0
  one := 1
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_neg := Int.add_right_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add

end CatalyticN12
