-- SPDX-License-Identifier: Apache-2.0
/-!
# Zero-Mathlib Commutative Ring Primitives (`TheoryBridge.CommRing`)

Self-contained zero-Mathlib `CRing` typeclass (matching A. S. Donahue v1.1.0 and
Stage N9-B verbatim), plus `Int` and `ModP` concrete `0 ≠ 1` instances for
non-vacuity certification.
-/

namespace TheoryBridge

universe u

/-- Minimal commutative ring with `1` (zero Mathlib). -/
class CRing (R : Type u) extends Add R, Mul R, Neg R, Zero R, One R where
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, 0 + a = a
  add_neg : ∀ a : R, a + (-a) = 0
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, 1 * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c

namespace CRing

variable {R : Type u} [CRing R]

@[simp] theorem add_zero (a : R) : a + 0 = a := by
  rw [add_comm, zero_add]

@[simp] theorem neg_add (a : R) : (-a) + a = 0 := by
  rw [add_comm, add_neg]

@[simp] theorem mul_one (a : R) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 : (-a) + (a + b) = (-a) + (a + c) := congrArg ((-a) + ·) h
  rw [← add_assoc, ← add_assoc, neg_add, zero_add, zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : b + a = c + a) : b = c := by
  apply add_left_cancel (a := a)
  rw [add_comm a b, add_comm a c]
  exact h

@[simp] theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (a := a * 0)
  rw [← left_distrib, add_zero, add_zero]

@[simp] theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (a := a)
  rw [add_neg, h]

@[simp] theorem neg_zero : -(0 : R) = 0 :=
  neg_eq_of_add_eq_zero (add_zero 0)

@[simp] theorem neg_neg (a : R) : -(-a) = a :=
  neg_eq_of_add_eq_zero (neg_add a)

theorem neg_add_rev (a b : R) : -(a + b) = (-a) + (-b) := by
  apply neg_eq_of_add_eq_zero
  calc
    (a + b) + ((-a) + (-b)) = (a + (-a)) + (b + (-b)) := by
      rw [add_assoc, ← add_assoc b (-a) (-b), add_comm b (-a), add_assoc (-a) b (-b), ← add_assoc]
    _ = 0 + 0 := by rw [add_neg, add_neg]
    _ = 0 := add_zero 0

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_neg, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

def natCast : Nat → R
  | 0 => 0
  | n + 1 => natCast n + 1

def pow (a : R) : Nat → R
  | 0 => 1
  | n + 1 => pow a n * a

@[simp] theorem natCast_zero : (natCast 0 : R) = 0 := rfl
@[simp] theorem natCast_one : (natCast 1 : R) = 1 := zero_add 1

theorem natCast_add (m n : Nat) : (natCast (m + n) : R) = natCast m + natCast n := by
  induction n with
  | zero => simp [natCast]
  | succ k ih =>
    change (natCast ((m + k) + 1) : R) = natCast m + (natCast k + 1)
    simp only [natCast, ih, add_assoc]

theorem natCast_mul (m n : Nat) : (natCast (m * n) : R) = natCast m * natCast n := by
  induction n with
  | zero => simp [natCast]
  | succ k ih =>
    rw [Nat.mul_succ, natCast_add, ih, natCast, left_distrib, mul_one]

/-- Natural-number scalar multiplication `n • a := natCast n * a`. -/
def nsmul (n : Nat) (a : R) : R := natCast n * a

@[simp] theorem nsmul_zero (a : R) : nsmul 0 a = 0 := zero_mul a
@[simp] theorem nsmul_one (a : R) : nsmul 1 a = a := by
  simp only [nsmul, natCast_one, one_mul]
@[simp] theorem nsmul_zero_right (n : Nat) : nsmul n (0 : R) = 0 := mul_zero _

theorem nsmul_add (n : Nat) (a b : R) : nsmul n (a + b) = nsmul n a + nsmul n b :=
  left_distrib (natCast n) a b

theorem nsmul_neg (n : Nat) (a : R) : nsmul n (-a) = -(nsmul n a) :=
  mul_neg (natCast n) a

theorem nsmul_mul_left (n : Nat) (c a : R) : nsmul n (c * a) = c * nsmul n a := by
  simp only [nsmul]
  rw [← mul_assoc, mul_comm (natCast n) c, mul_assoc]

theorem nsmul_nsmul (m n : Nat) (a : R) : nsmul m (nsmul n a) = nsmul (m * n) a := by
  simp only [nsmul, natCast_mul, mul_assoc]

/-- Characteristic-0 / torsion-free predicate on a `CRing`: `n > 0 → n • a = 0 → a = 0`. -/
class CharZeroCRing (R : Type u) [CRing R] : Prop where
  nsmul_eq_zero : ∀ (n : Nat) (a : R), n ≠ 0 → CRing.nsmul n a = 0 → a = 0

end CRing

/-- Concrete `CRing Int` instance (with `CharZeroCRing Int`). -/
instance : CRing Int where
  add := (· + ·)
  mul := (· * ·)
  neg := (- ·)
  zero := 0
  one := 1
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_neg := fun a => by omega
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add

theorem int_natCast_eq (n : Nat) : (CRing.natCast n : Int) = (n : Int) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    change (CRing.natCast k : Int) + 1 = ((k + 1 : Nat) : Int)
    rw [ih]
    omega

instance : CRing.CharZeroCRing Int where
  nsmul_eq_zero := fun n a hn h => by
    change (CRing.natCast n : Int) * a = 0 at h
    rw [int_natCast_eq] at h
    have hnz : (n : Int) ≠ 0 := by omega
    rcases Int.mul_eq_zero.mp h with h1 | h2
    · exact absurd h1 hnz
    · exact h2

/-- Concrete modular ring `Z / m Z` for `m ≥ 2` (for non-vacuity checks). -/
structure ModP (m : Nat) where
  val : Nat
  lt : val < m
deriving DecidableEq

theorem ModP.ext {m : Nat} {a b : ModP m} (h : a.val = b.val) : a = b := by
  cases a; cases b; cases h; rfl

@[instance_reducible]
def instCRingModP (m : Nat) (hm : 0 < m) : CRing (ModP m) where
  add a b := ⟨(a.val + b.val) % m, Nat.mod_lt _ hm⟩
  mul a b := ⟨(a.val * b.val) % m, Nat.mod_lt _ hm⟩
  neg a := ⟨(m - a.val % m) % m, Nat.mod_lt _ hm⟩
  zero := ⟨0, hm⟩
  one := ⟨1 % m, Nat.mod_lt _ hm⟩
  add_assoc a b c := by
    apply ModP.ext
    change ((a.val + b.val) % m + c.val) % m = (a.val + (b.val + c.val) % m) % m
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  add_comm a b := by
    apply ModP.ext
    change (a.val + b.val) % m = (b.val + a.val) % m
    rw [Nat.add_comm]
  zero_add a := by
    apply ModP.ext
    change (0 + a.val) % m = a.val
    rw [Nat.zero_add, Nat.mod_eq_of_lt a.lt]
  add_neg a := by
    apply ModP.ext
    change (a.val + (m - a.val % m) % m) % m = 0
    rw [Nat.add_mod_mod, Nat.mod_eq_of_lt a.lt]
    have hle : a.val ≤ m := Nat.le_of_lt a.lt
    rw [Nat.add_sub_cancel' hle, Nat.mod_self]
  mul_assoc a b c := by
    apply ModP.ext
    change ((a.val * b.val) % m * c.val) % m = (a.val * ((b.val * c.val) % m)) % m
    rw [Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]
  mul_comm a b := by
    apply ModP.ext
    change (a.val * b.val) % m = (b.val * a.val) % m
    rw [Nat.mul_comm]
  one_mul a := by
    apply ModP.ext
    change (1 % m * a.val) % m = a.val
    rw [Nat.mod_mul_mod, Nat.one_mul, Nat.mod_eq_of_lt a.lt]
  left_distrib a b c := by
    apply ModP.ext
    change (a.val * ((b.val + c.val) % m)) % m = ((a.val * b.val) % m + (a.val * c.val) % m) % m
    rw [Nat.mul_mod_mod, Nat.mul_add, Nat.mod_add_mod, Nat.add_mod_mod]

end TheoryBridge
