namespace NestedFM

/-- Minimal zero-Mathlib commutative ring typeclass. -/
class CRing (R : Type) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  add_assoc : ∀ a b c : R, add (add a b) c = add a (add b c)
  add_comm : ∀ a b : R, add a b = add b a
  zero_add : ∀ a : R, add zero a = a
  add_left_neg : ∀ a : R, add (neg a) a = zero
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b : R, mul a b = mul b a
  one_mul : ∀ a : R, mul one a = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)

section CRingBasic
variable {R : Type} [CRing R]

def rzero : R := CRing.zero
def rone : R := CRing.one
def radd (a b : R) : R := CRing.add a b
def rneg (a : R) : R := CRing.neg a
def rsub (a b : R) : R := radd a (rneg b)
def rmul (a b : R) : R := CRing.mul a b

theorem radd_assoc (a b c : R) : radd (radd a b) c = radd a (radd b c) := CRing.add_assoc a b c
theorem radd_comm (a b : R) : radd a b = radd b a := CRing.add_comm a b
theorem rzero_add (a : R) : radd rzero a = a := CRing.zero_add a
theorem radd_left_neg (a : R) : radd (rneg a) a = rzero := CRing.add_left_neg a
theorem rmul_assoc (a b c : R) : rmul (rmul a b) c = rmul a (rmul b c) := CRing.mul_assoc a b c
theorem rmul_comm (a b : R) : rmul a b = rmul b a := CRing.mul_comm a b
theorem rone_mul (a : R) : rmul rone a = a := CRing.one_mul a
theorem rleft_distrib (a b c : R) : rmul a (radd b c) = radd (rmul a b) (rmul a c) := CRing.left_distrib a b c

def rpow (a : R) : Nat → R
  | 0 => rone
  | n + 1 => rmul (rpow a n) a

def rnatCast : Nat → R
  | 0 => rzero
  | n + 1 => radd (rnatCast n) rone

theorem add_zero (a : R) : radd a rzero = a := by
  rw [radd_comm, rzero_add]

theorem add_right_neg (a : R) : radd a (rneg a) = rzero := by
  rw [radd_comm, radd_left_neg]

theorem mul_one (a : R) : rmul a rone = a := by
  rw [rmul_comm, rone_mul]

theorem right_distrib (a b c : R) : rmul (radd a b) c = radd (rmul a c) (rmul b c) := by
  rw [rmul_comm, rleft_distrib, rmul_comm c a, rmul_comm c b]

theorem add_left_cancel {a b c : R} (h : radd a b = radd a c) : b = c := by
  have h1 : radd (rneg a) (radd a b) = radd (rneg a) (radd a c) := congrArg (radd (rneg a)) h
  rw [← radd_assoc, ← radd_assoc, radd_left_neg, rzero_add, rzero_add] at h1
  exact h1

theorem mul_zero (a : R) : rmul a rzero = rzero := by
  have h : radd (rmul a rzero) (rmul a rzero) = radd (rmul a rzero) rzero := by
    rw [← rleft_distrib, rzero_add, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : R) : rmul rzero a = rzero := by
  rw [rmul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : R} (h : radd a b = rzero) : b = rneg a := by
  apply add_left_cancel (a := a)
  rw [h, add_right_neg]

theorem mul_neg (a b : R) : rmul a (rneg b) = rneg (rmul a b) := by
  apply neg_eq_of_add_eq_zero
  rw [← rleft_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : R) : rmul (rneg a) b = rneg (rmul a b) := by
  rw [rmul_comm, mul_neg, rmul_comm]

theorem neg_neg (a : R) : rneg (rneg a) = a := by
  symm
  apply neg_eq_of_add_eq_zero
  exact radd_left_neg a

theorem neg_zero : rneg (rzero : R) = rzero := by
  symm
  apply neg_eq_of_add_eq_zero
  exact rzero_add rzero

theorem neg_add (a b : R) : rneg (radd a b) = radd (rneg a) (rneg b) := by
  symm
  apply neg_eq_of_add_eq_zero
  calc
    radd (radd a b) (radd (rneg a) (rneg b))
        = radd (radd a (rneg a)) (radd b (rneg b)) := by
          rw [radd_assoc, ← radd_assoc b (rneg a) (rneg b),
              radd_comm b (rneg a), radd_assoc (rneg a) b (rneg b),
              ← radd_assoc]
    _ = radd rzero rzero := by rw [add_right_neg, add_right_neg]
    _ = rzero := rzero_add rzero

theorem sub_self (a : R) : rsub a a = rzero := add_right_neg a

theorem sub_add_cancel (a b : R) : radd (rsub a b) b = a := by
  rw [rsub, radd_assoc, radd_left_neg, add_zero]

theorem add_sub_cancel (a b : R) : rsub (radd a b) b = a := by
  rw [rsub, radd_assoc, add_right_neg, add_zero]

theorem sub_eq_zero_iff (a b : R) : rsub a b = rzero ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (fun z => radd z b) h
    simp only [sub_add_cancel, rzero_add] at h1
    exact h1
  · intro h
    subst h
    exact sub_self a

theorem mul_sub (a b c : R) : rmul a (rsub b c) = rsub (rmul a b) (rmul a c) := by
  rw [rsub, rsub, rleft_distrib, mul_neg]

theorem sub_mul (a b c : R) : rmul (rsub a b) c = rsub (rmul a c) (rmul b c) := by
  rw [rsub, rsub, right_distrib, neg_mul]

theorem rpow_zero (a : R) : rpow a 0 = rone := rfl

theorem rpow_succ (a : R) (n : Nat) : rpow a (n + 1) = rmul (rpow a n) a := rfl

theorem rpow_one (a : R) : rpow a 1 = a := by
  simp [rpow, rone_mul]

theorem rpow_add (a : R) (m n : Nat) : rpow a (m + n) = rmul (rpow a m) (rpow a n) := by
  induction n with
  | zero => simp [rpow, mul_one]
  | succ k ih =>
    rw [Nat.add_succ, rpow_succ, ih, rpow_succ, rmul_assoc]

theorem rpow_mul (a : R) (m n : Nat) : rpow a (m * n) = rpow (rpow a m) n := by
  induction n with
  | zero => simp [rpow]
  | succ k ih =>
    rw [Nat.mul_succ, rpow_add, ih, rpow_succ]

theorem rpow_mul_distrib (a b : R) (n : Nat) : rpow (rmul a b) n = rmul (rpow a n) (rpow b n) := by
  induction n with
  | zero => simp [rpow, rone_mul]
  | succ k ih =>
    rw [rpow_succ, ih, rpow_succ, rpow_succ]
    calc
      rmul (rmul (rpow a k) (rpow b k)) (rmul a b)
          = rmul (rpow a k) (rmul (rpow b k) (rmul a b)) := rmul_assoc _ _ _
      _ = rmul (rpow a k) (rmul a (rmul (rpow b k) b)) := by
            rw [← rmul_assoc (rpow b k) a b, rmul_comm (rpow b k) a, rmul_assoc]
      _ = rmul (rmul (rpow a k) a) (rmul (rpow b k) b) := (rmul_assoc _ _ _).symm

theorem rpow_one_base (n : Nat) : rpow (rone : R) n = rone := by
  induction n with
  | zero => rfl
  | succ k ih => rw [rpow_succ, ih, mul_one]

theorem rpow_inv_mul {g gInv : R} (hinv : rmul g gInv = rone) (n : Nat) :
    rmul (rpow g n) (rpow gInv n) = rone := by
  rw [← rpow_mul_distrib, hinv, rpow_one_base]

theorem rpow_inv_mul' {g gInv : R} (hinv : rmul g gInv = rone) (n : Nat) :
    rmul (rpow gInv n) (rpow g n) = rone := by
  rw [rmul_comm, rpow_inv_mul hinv]

/-- Cyclic periodicity: if g^m = 1 then g^(a % m) = g^a. -/
theorem rpow_mod {g : R} {m : Nat} (hm : rpow g m = rone) (a : Nat) :
    rpow g (a % m) = rpow g a := by
  have hdiv : rpow g (m * (a / m) + a % m) = rpow g a := congrArg (rpow g) (Nat.div_add_mod a m)
  rw [rpow_add, rpow_mul, hm, rpow_one_base, rone_mul] at hdiv
  exact hdiv

/-- If g * gInv = 1 and g^m = 1, then gInv^m = 1 as well. -/
theorem rpow_inv_order {g gInv : R} {m : Nat} (hinv : rmul g gInv = rone) (hm : rpow g m = rone) :
    rpow gInv m = rone := by
  have h := rpow_inv_mul hinv m
  rw [hm, rone_mul] at h
  exact h

/-- Finite sum sum_{i=0}^{n-1} f i in a CRing. -/
def rsum (n : Nat) (f : Nat → R) : R :=
  match n with
  | 0 => rzero
  | k + 1 => radd (rsum k f) (f k)

theorem rsum_zero (f : Nat → R) : rsum 0 f = rzero := rfl

theorem rsum_succ (n : Nat) (f : Nat → R) : rsum (n + 1) f = radd (rsum n f) (f n) := rfl

theorem rsum_congr {n : Nat} {f g : Nat → R} (h : ∀ i, i < n → f i = g i) :
    rsum n f = rsum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [rsum_succ, rsum_succ]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem rsum_add (n : Nat) (f g : Nat → R) :
    rsum n (fun i => radd (f i) (g i)) = radd (rsum n f) (rsum n g) := by
  induction n with
  | zero => simp [rsum, rzero_add]
  | succ k ih =>
    rw [rsum_succ, ih, rsum_succ, rsum_succ]
    calc
      radd (radd (rsum k f) (rsum k g)) (radd (f k) (g k))
          = radd (rsum k f) (radd (rsum k g) (radd (f k) (g k))) := radd_assoc _ _ _
      _ = radd (rsum k f) (radd (f k) (radd (rsum k g) (g k))) := by
            rw [← radd_assoc (rsum k g) (f k) (g k),
                radd_comm (rsum k g) (f k), radd_assoc]
      _ = radd (radd (rsum k f) (f k)) (radd (rsum k g) (g k)) := (radd_assoc _ _ _).symm

theorem rsum_mul_left (n : Nat) (c : R) (f : Nat → R) :
    rmul c (rsum n f) = rsum n (fun i => rmul c (f i)) := by
  induction n with
  | zero => simp [rsum, mul_zero]
  | succ k ih =>
    rw [rsum_succ, rleft_distrib, ih, rsum_succ]

theorem rsum_const_one (n : Nat) : rsum n (fun _ => (rone : R)) = rnatCast n := by
  induction n with
  | zero => rfl
  | succ k ih => rw [rsum_succ, ih, rnatCast]

theorem rsum_const (n : Nat) (c : R) : rsum n (fun _ => c) = rmul c (rnatCast n) := by
  have h := rsum_mul_left n c (fun _ => (rone : R))
  rw [rsum_const_one] at h
  rw [h]
  apply rsum_congr
  intro _ _
  exact (mul_one c).symm

theorem rsum_shift_first (n : Nat) (f : Nat → R) :
    rsum (n + 1) f = radd (f 0) (rsum n (fun i => f (i + 1))) := by
  induction n with
  | zero => simp [rsum, rzero_add, add_zero]
  | succ k ih =>
    rw [rsum_succ, ih, rsum_succ, radd_assoc]

/-- Geometric sum identity: (x - 1) * sum_{a=0}^{p-1} x^a = x^p - 1. -/
theorem geom_sum_mul (x : R) (p : Nat) :
    rmul (rsub x rone) (rsum p (fun a => rpow x a)) = rsub (rpow x p) rone := by
  induction p with
  | zero =>
    simp [rsum, rpow, mul_zero, sub_self]
  | succ k ih =>
    rw [rsum_succ, rleft_distrib, ih, rpow_succ, sub_mul, rone_mul]
    rw [rmul_comm x (rpow x k)]
    rw [rsub, rsub, rsub]
    calc
      radd (radd (rpow x k) (rneg rone)) (radd (rmul (rpow x k) x) (rneg (rpow x k)))
          = radd (radd (rpow x k) (rneg (rpow x k))) (radd (rmul (rpow x k) x) (rneg rone)) := by
            rw [radd_comm (rmul (rpow x k) x) (rneg (rpow x k))]
            rw [radd_assoc (rpow x k) (rneg rone) _]
            rw [← radd_assoc (rneg rone) (rneg (rpow x k)) (rmul (rpow x k) x)]
            rw [radd_comm (rneg rone) (rneg (rpow x k))]
            rw [radd_assoc (rneg (rpow x k)) (rneg rone) (rmul (rpow x k) x)]
            rw [← radd_assoc (rpow x k) (rneg (rpow x k)) _]
            rw [radd_comm (rneg rone) (rmul (rpow x k) x)]
      _ = radd rzero (radd (rmul (rpow x k) x) (rneg rone)) := by rw [add_right_neg]
      _ = radd (rmul (rpow x k) x) (rneg rone) := rzero_add _

/-- Character orthogonality in an integral domain:
    If h has exact order p (h^p = 1 and h^u != 1 for 0 < u < p), then
      sum_{a=0}^{p-1} (h^u)^a = if u % p = 0 then rnatCast p else 0. -/
theorem char_orthogonality
    (hdom : ∀ a b : R, rmul a b = rzero → a = rzero ∨ b = rzero)
    {h : R} {p : Nat} (hp : p > 0)
    (hord : rpow h p = rone)
    (hprim : ∀ u : Nat, 0 < u → u < p → rpow h u ≠ rone)
    (u : Nat) :
    rsum p (fun a => rpow (rpow h u) a) = if u % p = 0 then rnatCast p else rzero := by
  by_cases hmod : u % p = 0
  · simp only [hmod, ite_true]
    have h1 : rpow h u = rone := by
      rw [← rpow_mod hord u, hmod, rpow_zero]
    rw [h1]
    have hcongr : rsum p (fun a => rpow (rone : R) a) = rsum p (fun _ => (rone : R)) :=
      rsum_congr (fun a _ => rpow_one_base a)
    rw [hcongr, rsum_const_one]
  · simp only [hmod, ite_false]
    have hpos : 0 < u % p := Nat.pos_of_ne_zero hmod
    have hlt : u % p < p := Nat.mod_lt u hp
    have hne : rpow h u ≠ rone := by
      rw [← rpow_mod hord u]
      exact hprim (u % p) hpos hlt
    have hsub_ne : rsub (rpow h u) rone ≠ rzero := by
      intro heq
      exact hne ((sub_eq_zero_iff (rpow h u) rone).mp heq)
    have hmul : rmul (rsub (rpow h u) rone) (rsum p (fun a => rpow (rpow h u) a)) = rzero := by
      rw [geom_sum_mul]
      rw [← rpow_mul, Nat.mul_comm, rpow_mul, hord, rpow_one_base, sub_self]
    rcases hdom _ _ hmul with hL | hR
    · exact False.elim (hsub_ne hL)
    · exact hR

end CRingBasic

/-- Concrete finite ring Z / n Z represented as Fin n for n > 0. -/
structure ZMod (n : Nat) (hn : n > 0) where
  val : Nat
  isLt : val < n

namespace ZMod

def ofNat {n : Nat} (hn : n > 0) (k : Nat) : ZMod n hn :=
  ⟨k % n, Nat.mod_lt k hn⟩

@[ext]
theorem ext {n : Nat} {hn : n > 0} {a b : ZMod n hn} (h : a.val = b.val) : a = b := by
  cases a
  cases b
  simp only [mk.injEq]
  exact h

instance instDecidableEq {n : Nat} {hn : n > 0} : DecidableEq (ZMod n hn) :=
  fun a b =>
    if h : a.val = b.val then isTrue (ext h)
    else isFalse (fun heq => h (congrArg ZMod.val heq))

instance instCRing (n : Nat) (hn : n > 0) : CRing (ZMod n hn) where
  zero := ⟨0, hn⟩
  one := ⟨1 % n, Nat.mod_lt 1 hn⟩
  add a b := ⟨(a.val + b.val) % n, Nat.mod_lt _ hn⟩
  neg a := ⟨(n - a.val % n) % n, Nat.mod_lt _ hn⟩
  mul a b := ⟨(a.val * b.val) % n, Nat.mod_lt _ hn⟩
  add_assoc a b c := by
    apply ext; simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  add_comm a b := by
    apply ext; simp only [Nat.add_comm]
  zero_add a := by
    apply ext; simp only [Nat.zero_add, Nat.mod_eq_of_lt a.isLt]
  add_left_neg a := by
    apply ext
    show (((n - a.val % n) % n) + a.val) % n = 0
    have hlt : a.val < n := a.isLt
    have hmod : a.val % n = a.val := Nat.mod_eq_of_lt hlt
    rw [hmod, Nat.mod_add_mod]
    by_cases h0 : a.val = 0
    · simp [h0]
    · have hle : a.val ≤ n := Nat.le_of_lt hlt
      rw [Nat.sub_add_cancel hle, Nat.mod_self]
  mul_assoc a b c := by
    apply ext
    simp only [Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]
  mul_comm a b := by
    apply ext; simp only [Nat.mul_comm]
  one_mul a := by
    apply ext
    simp only [Nat.mod_mul_mod, Nat.one_mul, Nat.mod_eq_of_lt a.isLt]
  left_distrib a b c := by
    apply ext
    simp only [Nat.mul_mod_mod, Nat.add_mod_mod, Nat.mod_add_mod]
    rw [Nat.mul_add]

theorem val_rpow {n : Nat} {hn : n > 0} (a : ZMod n hn) (k : Nat) :
    (rpow a k).val = (a.val ^ k) % n := by
  induction k with
  | zero => rfl
  | succ m ih =>
    change ((rpow a m).val * a.val) % n = (a.val ^ (m + 1)) % n
    rw [ih, Nat.mod_mul_mod, Nat.pow_succ]

theorem val_rnatCast {n : Nat} {hn : n > 0} (k : Nat) :
    (rnatCast (R := ZMod n hn) k).val = k % n := by
  induction k with
  | zero => rfl
  | succ m ih =>
    change ((rnatCast (R := ZMod n hn) m).val + (1 % n)) % n = (m + 1) % n
    rw [ih, Nat.mod_add_mod, Nat.add_mod_mod]

end ZMod

end NestedFM
