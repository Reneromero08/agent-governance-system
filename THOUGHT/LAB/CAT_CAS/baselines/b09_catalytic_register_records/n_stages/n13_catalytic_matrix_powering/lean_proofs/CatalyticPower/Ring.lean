-- SPDX-License-Identifier: Apache-2.0
/-!
# Zero-Mathlib Ring, Non-Commutative Algebra, Modular Ring, and Matrix Foundations
(`CatalyticPower.Ring`)

Self-contained algebraic structures for Stage N13-A:
- `CRing K`: commutative unital ring
- `NRing R`: associative unital ring (NO `mul_comm`!)
- `KAlg K R`: associative unital `K`-algebra
- `ModP p hp`: constructive modular ring `Z / pZ`
- `Mat n K`: `n x n` matrices over `CRing K`, with `NRing` and `KAlg` instances
- Concrete non-commutativity witnesses on `Mat n K` (including `Mat 2 (ModP 2 _)`).

100% pure 7-bit ASCII. ZERO Mathlib.
-/

namespace CatalyticPower

universe u v

/-- Associative unital ring (non-commutative: NO `mul_comm`). -/
class NRing (R : Type u) extends Add R, Mul R, Neg R, Zero R, One R where
  add_assoc : forall a b c : R, (a + b) + c = a + (b + c)
  add_comm : forall a b : R, a + b = b + a
  zero_add : forall a : R, 0 + a = a
  add_neg : forall a : R, a + (-a) = 0
  mul_assoc : forall a b c : R, (a * b) * c = a * (b * c)
  one_mul : forall a : R, 1 * a = a
  mul_one : forall a : R, a * 1 = a
  left_distrib : forall a b c : R, a * (b + c) = a * b + a * c
  right_distrib : forall a b c : R, (a + b) * c = a * c + b * c

/-- Commutative unital ring. -/
class CRing (K : Type u) extends NRing K where
  mul_comm : forall a b : K, a * b = b * a

/-- Associative unital `K`-algebra (scalar action central and bilinear). -/
class KAlg (K : Type u) (R : Type v) [CRing K] extends NRing R where
  smul : K -> R -> R
  one_smul : forall x : R, smul 1 x = x
  mul_smul : forall a b : K, forall x : R, smul (a * b) x = smul a (smul b x)
  add_smul : forall a b : K, forall x : R, smul (a + b) x = smul a x + smul b x
  smul_add : forall a : K, forall x y : R, smul a (x + y) = smul a x + smul a y
  smul_mul_left : forall a : K, forall x y : R, smul a x * y = smul a (x * y)
  smul_mul_right : forall a : K, forall x y : R, x * smul a y = smul a (x * y)

namespace NRing

variable {R : Type u} [NRing R]

theorem add_zero (a : R) : a + 0 = a := by
  rw [NRing.add_comm, NRing.zero_add]

theorem neg_add (a : R) : (-a) + a = 0 := by
  rw [NRing.add_comm, NRing.add_neg]

theorem add_left_cancel {a b c : R} (h : a + b = a + c) : b = c := by
  have h1 := congrArg (fun x => (-a) + x) h
  simp only [<- NRing.add_assoc, neg_add, NRing.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : b + a = c + a) : b = c := by
  rw [NRing.add_comm b a, NRing.add_comm c a] at h
  exact add_left_cancel h

theorem neg_unique {a b : R} (h : a + b = 0) : b = -a := by
  apply add_left_cancel (a := a)
  rw [h, NRing.add_neg]

theorem neg_zero : -(0 : R) = 0 :=
  (neg_unique (NRing.zero_add (0 : R))).symm

theorem neg_neg (a : R) : -(-a) = a :=
  (neg_unique (neg_add a)).symm

theorem neg_add_rev (a b : R) : -(a + b) = (-a) + (-b) := by
  symm
  apply neg_unique
  rw [NRing.add_assoc, <- NRing.add_assoc b (-a) (-b), NRing.add_comm b (-a),
      NRing.add_assoc (-a) b (-b), NRing.add_neg, add_zero, NRing.add_neg]

theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (a := a * 0)
  rw [<- NRing.left_distrib, add_zero, add_zero]

theorem zero_mul (a : R) : 0 * a = 0 := by
  apply add_left_cancel (a := 0 * a)
  rw [<- NRing.right_distrib, add_zero, add_zero]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  apply neg_unique
  rw [<- NRing.left_distrib, NRing.add_neg, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  apply neg_unique
  rw [<- NRing.right_distrib, NRing.add_neg, zero_mul]

/-- Right-recursive natural-number power `x^k`. -/
def npow (x : R) : Nat -> R
  | 0 => 1
  | n + 1 => npow x n * x

theorem npow_zero (x : R) : npow x 0 = 1 := rfl
theorem npow_succ (x : R) (n : Nat) : npow x (n + 1) = npow x n * x := rfl
theorem npow_one (x : R) : npow x 1 = x := NRing.one_mul x

theorem npow_add (x : R) (m n : Nat) : npow x (m + n) = npow x m * npow x n := by
  induction n with
  | zero => rw [Nat.add_zero, npow_zero, NRing.mul_one]
  | succ k ih =>
    rw [Nat.add_succ, npow_succ, ih, npow_succ, NRing.mul_assoc]

theorem npow_mul (x : R) (m n : Nat) : npow x (m * n) = npow (npow x m) n := by
  induction n with
  | zero => rw [Nat.mul_zero, npow_zero, npow_zero]
  | succ k ih =>
    rw [Nat.mul_succ, npow_add, ih, npow_succ]

end NRing

namespace KAlg

variable {K : Type u} {R : Type v} [CRing K] [KAlg K R]

theorem zero_smul (x : R) : KAlg.smul (0 : K) x = 0 := by
  apply NRing.add_left_cancel (a := KAlg.smul (0 : K) x)
  rw [<- KAlg.add_smul, NRing.add_zero, NRing.add_zero]

theorem smul_zero (a : K) : KAlg.smul a (0 : R) = 0 := by
  apply NRing.add_left_cancel (a := KAlg.smul a (0 : R))
  rw [<- KAlg.smul_add, NRing.add_zero, NRing.add_zero]

theorem neg_smul (a : K) (x : R) : KAlg.smul (-a) x = -(KAlg.smul a x) := by
  apply NRing.neg_unique
  rw [<- KAlg.add_smul, NRing.add_neg, zero_smul]

theorem smul_neg (a : K) (x : R) : KAlg.smul a (-x) = -(KAlg.smul a x) := by
  apply NRing.neg_unique
  rw [<- KAlg.smul_add, NRing.add_neg, smul_zero]

end KAlg

/-- Canonical ring homomorphism `Nat -> K`. -/
def natCastK {K : Type u} [CRing K] : Nat -> K
  | 0 => 0
  | n + 1 => natCastK n + 1

/-- Canonical ring homomorphism `Int -> K`. -/
def intCastK {K : Type u} [CRing K] : Int -> K
  | Int.ofNat n => natCastK n
  | Int.negSucc n => -(natCastK (n + 1))

theorem natCastK_zero {K : Type u} [CRing K] : (natCastK 0 : K) = 0 := rfl
theorem natCastK_one {K : Type u} [CRing K] : (natCastK 1 : K) = 1 := NRing.zero_add 1

theorem natCastK_add {K : Type u} [CRing K] (m n : Nat) :
    (natCastK (m + n) : K) = natCastK m + natCastK n := by
  induction n with
  | zero => rw [Nat.add_zero, natCastK_zero, NRing.add_zero]
  | succ k ih =>
    rw [Nat.add_succ]
    change (natCastK (m + k) : K) + 1 = natCastK m + (natCastK k + 1)
    rw [ih, NRing.add_assoc]

theorem natCastK_mul {K : Type u} [CRing K] (m n : Nat) :
    (natCastK (m * n) : K) = natCastK m * natCastK n := by
  induction n with
  | zero => rw [Nat.mul_zero, natCastK_zero, NRing.mul_zero]
  | succ k ih =>
    rw [Nat.mul_succ, natCastK_add, ih]
    change natCastK m * natCastK k + natCastK m = natCastK m * (natCastK k + 1)
    rw [NRing.left_distrib, NRing.mul_one]

theorem intCastK_zero {K : Type u} [CRing K] : (intCastK 0 : K) = 0 := rfl
theorem intCastK_one {K : Type u} [CRing K] : (intCastK 1 : K) = 1 := NRing.zero_add 1

theorem intCastK_neg {K : Type u} [CRing K] (a : Int) :
    (intCastK (-a) : K) = -(intCastK a) := by
  cases a with
  | ofNat n =>
    cases n with
    | zero => exact (NRing.neg_zero).symm
    | succ k => rfl
  | negSucc n =>
    change (natCastK (n + 1) : K) = -(-(natCastK (n + 1)))
    exact (NRing.neg_neg _).symm

theorem intCastK_ofNat_sub {K : Type u} [CRing K] (m n : Nat) :
    (intCastK ((m : Int) - (n : Int)) : K) = natCastK m + -(natCastK n) := by
  by_cases h : n <= m
  . have hm : m = (m - n) + n := (Nat.sub_add_cancel h).symm
    have hsub : (m : Int) - (n : Int) = ((m - n : Nat) : Int) := by omega
    rw [hsub]
    change (natCastK (m - n) : K) = natCastK m + -(natCastK n)
    apply NRing.add_right_cancel (a := natCastK n)
    rw [NRing.add_assoc, NRing.neg_add, NRing.add_zero, <- natCastK_add, <- hm]
  . let d := n - m - 1
    have hn : n = m + (d + 1) := by dsimp [d]; omega
    have hsub : (m : Int) - (n : Int) = Int.negSucc d := by
      have : Int.negSucc d = -((d + 1 : Nat) : Int) := rfl
      omega
    rw [hsub]
    change -(natCastK (d + 1) : K) = natCastK m + -(natCastK n)
    apply NRing.add_right_cancel (a := natCastK n)
    rw [NRing.add_assoc, NRing.neg_add, NRing.add_zero]
    rw [hn, natCastK_add m (d + 1), NRing.add_comm (natCastK m) (natCastK (d + 1)),
        <- NRing.add_assoc, NRing.neg_add, NRing.zero_add]

theorem intCastK_add {K : Type u} [CRing K] (a b : Int) :
    (intCastK (a + b) : K) = intCastK a + intCastK b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => exact natCastK_add m n
    | negSucc n =>
      have heq : (Int.ofNat m) + (Int.negSucc n) = (m : Int) - ((n + 1 : Nat) : Int) := by
        change (m : Int) + -((n + 1 : Nat) : Int) = (m : Int) - ((n + 1 : Nat) : Int)
        omega
      rw [heq, intCastK_ofNat_sub m (n + 1)]; rfl
  | negSucc m =>
    cases b with
    | ofNat n =>
      have heq : (Int.negSucc m) + (Int.ofNat n) = (n : Int) - ((m + 1 : Nat) : Int) := by
        change -((m + 1 : Nat) : Int) + (n : Int) = (n : Int) - ((m + 1 : Nat) : Int)
        omega
      rw [heq, intCastK_ofNat_sub n (m + 1), NRing.add_comm]; rfl
    | negSucc n =>
      have heq : (Int.negSucc m) + (Int.negSucc n) = Int.negSucc (m + n + 1) := by
        change -((m + 1 : Nat) : Int) + -((n + 1 : Nat) : Int) = -((m + n + 2 : Nat) : Int)
        omega
      rw [heq]
      change -(natCastK (m + n + 2) : K) = -(natCastK (m + 1)) + -(natCastK (n + 1))
      have hmn : m + n + 2 = (m + 1) + (n + 1) := by omega
      rw [hmn, natCastK_add, NRing.neg_add_rev]

theorem intCastK_mul {K : Type u} [CRing K] (a b : Int) :
    (intCastK (a * b) : K) = intCastK a * intCastK b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => exact natCastK_mul m n
    | negSucc n =>
      have heq : (Int.ofNat m) * (Int.negSucc n) = -((m * (n + 1) : Nat) : Int) := by
        change (m : Int) * -((n + 1 : Nat) : Int) = -((m * (n + 1) : Nat) : Int)
        rw [Int.mul_neg, Int.natCast_mul]
      rw [heq, intCastK_neg]
      change -(natCastK (m * (n + 1)) : K) = natCastK m * -(natCastK (n + 1))
      rw [natCastK_mul, NRing.mul_neg]
  | negSucc m =>
    cases b with
    | ofNat n =>
      have heq : (Int.negSucc m) * (Int.ofNat n) = -(((m + 1) * n : Nat) : Int) := by
        change -((m + 1 : Nat) : Int) * (n : Int) = -(((m + 1) * n : Nat) : Int)
        rw [Int.neg_mul, Int.natCast_mul]
      rw [heq, intCastK_neg]
      change -(natCastK ((m + 1) * n) : K) = -(natCastK (m + 1)) * natCastK n
      rw [natCastK_mul, NRing.neg_mul]
    | negSucc n =>
      have heq : (Int.negSucc m) * (Int.negSucc n) = (((m + 1) * (n + 1) : Nat) : Int) := by
        change -((m + 1 : Nat) : Int) * -((n + 1 : Nat) : Int) = (((m + 1) * (n + 1) : Nat) : Int)
        rw [Int.neg_mul_neg, Int.natCast_mul]
      rw [heq]
      change (natCastK ((m + 1) * (n + 1)) : K) = -(natCastK (m + 1)) * -(natCastK (n + 1))
      rw [natCastK_mul, NRing.neg_mul, NRing.mul_neg, NRing.neg_neg]

theorem intCastK_npow {K : Type u} [CRing K] (a : Int) (n : Nat) :
    (intCastK (K := K) (a ^ n) : K) = NRing.npow (intCastK (K := K) a) n := by
  induction n with
  | zero => rw [Int.pow_zero, NRing.npow_zero]; exact intCastK_one (K := K)
  | succ k ih =>
    rw [Int.pow_succ, intCastK_mul, ih, NRing.npow_succ]

-- ---------------------------------------------------------------------------
-- Finite modular ring `ModP p hp` (`Z / pZ`)
-- ---------------------------------------------------------------------------

structure ModP (p : Nat) (hp : 0 < p) where
  val : Nat
  lt : val < p

namespace ModP

def mkMod {p : Nat} (hp : 0 < p) (n : Nat) : ModP p hp :=
  ModP.mk (n % p) (Nat.mod_lt n hp)

theorem ext {p : Nat} {hp : 0 < p} {a b : ModP p hp} (h : a.val = b.val) : a = b := by
  cases a with
  | mk av alt =>
    cases b with
    | mk bv blt =>
      dsimp only at h
      subst h
      rfl

instance instDecidableEq (p : Nat) (hp : 0 < p) : DecidableEq (ModP p hp) :=
  fun a b =>
    if h : a.val = b.val then isTrue (ext h)
    else isFalse (fun heq => h (congrArg ModP.val heq))

instance instCRing (p : Nat) (hp : 0 < p) : CRing (ModP p hp) where
  zero := mkMod hp 0
  one := mkMod hp 1
  add a b := mkMod hp (a.val + b.val)
  mul a b := mkMod hp (a.val * b.val)
  neg a := mkMod hp (p - a.val)
  add_assoc a b c := by
    apply ext
    change ((a.val + b.val) % p + c.val) % p = (a.val + (b.val + c.val) % p) % p
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  add_comm a b := by
    apply ext
    change (a.val + b.val) % p = (b.val + a.val) % p
    rw [Nat.add_comm]
  zero_add a := by
    apply ext
    change (0 % p + a.val) % p = a.val
    rw [Nat.zero_mod, Nat.zero_add, Nat.mod_eq_of_lt a.lt]
  add_neg a := by
    apply ext
    change (a.val + (p - a.val) % p) % p = 0 % p
    rw [Nat.add_mod_mod, Nat.add_sub_of_le (Nat.le_of_lt a.lt), Nat.mod_self, Nat.zero_mod]
  mul_assoc a b c := by
    apply ext
    change (((a.val * b.val) % p) * c.val) % p = (a.val * ((b.val * c.val) % p)) % p
    rw [Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]
  one_mul a := by
    apply ext
    change ((1 % p) * a.val) % p = a.val
    rw [Nat.mod_mul_mod, Nat.one_mul, Nat.mod_eq_of_lt a.lt]
  mul_one a := by
    apply ext
    change (a.val * (1 % p)) % p = a.val
    rw [Nat.mul_mod_mod, Nat.mul_one, Nat.mod_eq_of_lt a.lt]
  left_distrib a b c := by
    apply ext
    change (a.val * ((b.val + c.val) % p)) % p = ((a.val * b.val) % p + (a.val * c.val) % p) % p
    rw [Nat.mul_mod_mod, Nat.mul_add, Nat.add_mod_mod, Nat.mod_add_mod]
  right_distrib a b c := by
    apply ext
    change (((a.val + b.val) % p) * c.val) % p = ((a.val * c.val) % p + (b.val * c.val) % p) % p
    rw [Nat.mod_mul_mod, Nat.add_mul, Nat.add_mod_mod, Nat.mod_add_mod]
  mul_comm a b := by
    apply ext
    change (a.val * b.val) % p = (b.val * a.val) % p
    rw [Nat.mul_comm]

theorem val_natCastK {p : Nat} {hp : 0 < p} (n : Nat) :
    (natCastK (K := ModP p hp) n).val = n % p := by
  induction n with
  | zero => exact Nat.zero_mod p
  | succ k ih =>
    change ((natCastK (K := ModP p hp) k).val + 1 % p) % p = (k + 1) % p
    rw [ih, Nat.mod_add_mod, Nat.add_mod_mod]

theorem one_ne_zero {p : Nat} (hp : 1 < p) :
    Ne (1 : ModP p (Nat.lt_trans Nat.zero_lt_one hp)) (0 : ModP p (Nat.lt_trans Nat.zero_lt_one hp)) := by
  intro h
  have hv := congrArg ModP.val h
  change 1 % p = 0 % p at hv
  rw [Nat.mod_eq_of_lt hp, Nat.zero_mod] at hv
  omega

end ModP

-- ---------------------------------------------------------------------------
-- Finite sums over `Fin n` (zero-Mathlib)
-- ---------------------------------------------------------------------------

def finSum {R : Type u} [NRing R] : {n : Nat} -> (Fin n -> R) -> R
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem finSum_zero {R : Type u} [NRing R] {n : Nat} :
    finSum (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum, ih, NRing.add_zero]

theorem finSum_add {R : Type u} [NRing R] {n : Nat} (f g : Fin n -> R) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => exact (NRing.add_zero 0).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [NRing.add_assoc,
        <- NRing.add_assoc (finSum (fun i => g i.castSucc)) (f (Fin.last k)) (g (Fin.last k)),
        NRing.add_comm (finSum (fun i => g i.castSucc)) (f (Fin.last k)),
        NRing.add_assoc (f (Fin.last k)) (finSum (fun i => g i.castSucc)) (g (Fin.last k)),
        <- NRing.add_assoc]

theorem finSum_neg {R : Type u} [NRing R] {n : Nat} (f : Fin n -> R) :
    finSum (fun i => -(f i)) = -(finSum f) := by
  induction n with
  | zero => exact NRing.neg_zero.symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), NRing.neg_add_rev]

theorem finSum_mul_left {R : Type u} [NRing R] {n : Nat} (a : R) (f : Fin n -> R) :
    a * finSum f = finSum (fun i => a * f i) := by
  induction n with
  | zero => exact NRing.mul_zero a
  | succ k ih =>
    simp only [finSum, NRing.left_distrib, ih]

theorem finSum_mul_right {R : Type u} [NRing R] {n : Nat} (f : Fin n -> R) (b : R) :
    finSum f * b = finSum (fun i => f i * b) := by
  induction n with
  | zero => exact NRing.zero_mul b
  | succ k ih =>
    simp only [finSum, NRing.right_distrib, ih]

theorem finSum_smul {K : Type u} {R : Type v} [CRing K] [KAlg K R] {n : Nat}
    (a : K) (f : Fin n -> R) :
    KAlg.smul a (finSum f) = finSum (fun i => KAlg.smul a (f i)) := by
  induction n with
  | zero => exact KAlg.smul_zero a
  | succ k ih =>
    simp only [finSum, KAlg.smul_add, ih]

theorem finSum_swap {R : Type u} [NRing R] {m n : Nat} (f : Fin m -> Fin n -> R) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero => simp only [finSum, finSum_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), <- finSum_add]

theorem finSum_congr {R : Type u} [NRing R] {n : Nat} {f g : Fin n -> R}
    (h : forall i, f i = g i) : finSum f = finSum g := by
  have hfun : f = g := funext h
  rw [hfun]

theorem finSum_delta_left {K : Type u} [CRing K] {n : Nat} (i0 : Fin n) (g : Fin n -> K) :
    finSum (fun j : Fin n => (if i0 = j then (1 : K) else 0) * g j) = g i0 := by
  induction n with
  | zero => exact Fin.elim0 i0
  | succ k ih =>
    simp only [finSum]
    by_cases hlast : i0 = Fin.last k
    . subst hlast
      have hzero : finSum (fun j : Fin k => (if Fin.last k = j.castSucc then (1 : K) else 0) * g j.castSucc) = 0 := by
        rw [finSum_congr (g := fun _ => (0 : K))]
        . exact finSum_zero
        . intro j
          have hne : Ne (Fin.last k) j.castSucc := by
            intro heq
            have hv := congrArg Fin.val heq
            simp only [Fin.val_last, Fin.val_castSucc] at hv
            omega
          simp only [hne, ite_false, NRing.zero_mul]
      rw [hzero, NRing.zero_add]
      simp only [ite_true, NRing.one_mul]
    . have hlt : i0.val < k := by
        have hlt2 := i0.isLt
        have hne : Ne i0.val k := fun hv => hlast (Fin.ext hv)
        omega
      let i0' : Fin k := Fin.mk i0.val hlt
      have hi0 : i0 = i0'.castSucc := Fin.ext rfl
      rw [hi0]
      have hlast_ne : Ne i0'.castSucc (Fin.last k) := by
        intro heq
        have hv := congrArg Fin.val heq
        simp only [Fin.val_castSucc, Fin.val_last] at hv
        omega
      simp only [hlast_ne, ite_false, NRing.zero_mul, NRing.add_zero]
      have hcast : forall j : Fin k, (i0'.castSucc = j.castSucc) <-> (i0' = j) := by
        intro j
        constructor
        . intro heq
          have hv : i0'.castSucc.val = j.castSucc.val := congrArg Fin.val heq
          exact Fin.ext hv
        . intro heq; rw [heq]
      rw [finSum_congr (g := fun j : Fin k => (if i0' = j then (1 : K) else 0) * g j.castSucc)]
      . exact ih i0' (fun j => g j.castSucc)
      . intro j
        by_cases hj : i0' = j
        . simp only [hj, ite_true]
        . have hj2 : Ne i0'.castSucc j.castSucc := fun hc => hj ((hcast j).1 hc)
          simp only [hj, hj2, ite_false]

theorem finSum_delta_right {K : Type u} [CRing K] {n : Nat} (j0 : Fin n) (f : Fin n -> K) :
    finSum (fun i : Fin n => f i * (if i = j0 then (1 : K) else 0)) = f j0 := by
  have h1 : finSum (fun i : Fin n => f i * (if i = j0 then (1 : K) else 0)) =
      finSum (fun i : Fin n => (if j0 = i then (1 : K) else 0) * f i) := by
    apply finSum_congr
    intro i
    rw [CRing.mul_comm]
    by_cases h : i = j0
    . subst h; simp only [ite_true]
    . have h2 : Ne j0 i := fun heq => h heq.symm
      simp only [h, h2, ite_false]
  rw [h1]
  exact finSum_delta_left j0 f

-- ---------------------------------------------------------------------------
-- Matrices `Mat n K` over any `CRing K` (associative non-commutative `K`-algebra)
-- ---------------------------------------------------------------------------

def Mat (n : Nat) (K : Type u) := Fin n -> Fin n -> K

namespace Mat

def zero {n : Nat} {K : Type u} [CRing K] : Mat n K := fun _ _ => 0
def one {n : Nat} {K : Type u} [CRing K] : Mat n K := fun i j => if i = j then 1 else 0
def add {n : Nat} {K : Type u} [CRing K] (A B : Mat n K) : Mat n K := fun i j => A i j + B i j
def neg {n : Nat} {K : Type u} [CRing K] (A : Mat n K) : Mat n K := fun i j => -(A i j)
def mul {n : Nat} {K : Type u} [CRing K] (A B : Mat n K) : Mat n K :=
  fun i j => finSum (fun k : Fin n => A i k * B k j)
def smul {n : Nat} {K : Type u} [CRing K] (c : K) (A : Mat n K) : Mat n K :=
  fun i j => c * A i j

instance instNRing (n : Nat) (K : Type u) [CRing K] : NRing (Mat n K) where
  zero := Mat.zero
  one := Mat.one
  add := Mat.add
  neg := Mat.neg
  mul := Mat.mul
  add_assoc A B C := by funext i j; exact NRing.add_assoc (A i j) (B i j) (C i j)
  add_comm A B := by funext i j; exact NRing.add_comm (A i j) (B i j)
  zero_add A := by funext i j; exact NRing.zero_add (A i j)
  add_neg A := by funext i j; exact NRing.add_neg (A i j)
  mul_assoc A B C := by
    funext i j
    change finSum (fun k => finSum (fun l => A i l * B l k) * C k j) =
           finSum (fun l => A i l * finSum (fun k => B l k * C k j))
    rw [finSum_congr (g := fun k => finSum (fun l => (A i l * B l k) * C k j))]
    . rw [finSum_swap]
      apply finSum_congr
      intro l
      rw [finSum_mul_left]
      apply finSum_congr
      intro k
      exact NRing.mul_assoc (A i l) (B l k) (C k j)
    . intro k
      exact finSum_mul_right (fun l => A i l * B l k) (C k j)
  one_mul A := by
    funext i j
    exact finSum_delta_left i (fun k => A k j)
  mul_one A := by
    funext i j
    exact finSum_delta_right j (fun k => A i k)
  left_distrib A B C := by
    funext i j
    change finSum (fun k => A i k * (B k j + C k j)) =
           finSum (fun k => A i k * B k j) + finSum (fun k => A i k * C k j)
    rw [<- finSum_add]
    apply finSum_congr
    intro k
    exact NRing.left_distrib (A i k) (B k j) (C k j)
  right_distrib A B C := by
    funext i j
    change finSum (fun k => (A i k + B i k) * C k j) =
           finSum (fun k => A i k * C k j) + finSum (fun k => B i k * C k j)
    rw [<- finSum_add]
    apply finSum_congr
    intro k
    exact NRing.right_distrib (A i k) (B i k) (C k j)

instance instKAlg (n : Nat) (K : Type u) [CRing K] : KAlg K (Mat n K) where
  smul := Mat.smul
  one_smul A := by funext i j; exact NRing.one_mul (A i j)
  mul_smul a b A := by funext i j; exact NRing.mul_assoc a b (A i j)
  add_smul a b A := by funext i j; exact NRing.right_distrib a b (A i j)
  smul_add a A B := by funext i j; exact NRing.left_distrib a (A i j) (B i j)
  smul_mul_left a A B := by
    funext i j
    change finSum (fun k => (a * A i k) * B k j) = a * finSum (fun k => A i k * B k j)
    rw [finSum_mul_left]
    apply finSum_congr
    intro k
    exact NRing.mul_assoc a (A i k) (B k j)
  smul_mul_right a A B := by
    funext i j
    change finSum (fun k => A i k * (a * B k j)) = a * finSum (fun k => A i k * B k j)
    rw [finSum_mul_left]
    apply finSum_congr
    intro k
    rw [<- NRing.mul_assoc (A i k) a (B k j), CRing.mul_comm (A i k) a, NRing.mul_assoc]

/-- Elementary matrix unit `E_{r,c}` over `CRing K`. -/
def elemUnit {n : Nat} {K : Type u} [CRing K] (r c : Fin n) : Mat n K :=
  fun i j => if i = r /\ j = c then 1 else 0

theorem elemUnit_mul {n : Nat} {K : Type u} [CRing K] (a b c d : Fin n) :
    (elemUnit a b : Mat n K) * elemUnit c d =
      if b = c then elemUnit a d else (0 : Mat n K) := by
  funext i j
  change finSum (fun k : Fin n =>
    (if i = a /\ k = b then (1 : K) else 0) * (if k = c /\ j = d then (1 : K) else 0)) = _
  by_cases hbc : b = c
  . subst hbc
    simp only [ite_true]
    by_cases hia : i = a
    . subst hia
      by_cases hjd : j = d
      . subst hjd
        have heq : finSum (fun k : Fin n =>
            (if i = i /\ k = b then (1 : K) else 0) * (if k = b /\ j = j then (1 : K) else 0)) =
            finSum (fun k : Fin n => (if b = k then (1 : K) else 0) * (1 : K)) := by
          apply finSum_congr
          intro k
          by_cases hkb : k = b
          . subst hkb; simp only [ite_true, and_self]
          . have hbk : Ne b k := fun h => hkb h.symm
            simp only [hkb, hbk, and_false, ite_false, NRing.zero_mul]
        rw [heq, finSum_delta_left b (fun _ => (1 : K))]
        simp only [elemUnit, and_self, ite_true]
      . have hzero : finSum (fun k : Fin n =>
            (if i = i /\ k = b then (1 : K) else 0) * (if k = b /\ j = d then (1 : K) else 0)) = 0 := by
          rw [finSum_congr (g := fun _ => (0 : K))]
          . exact finSum_zero
          . intro k; simp only [hjd, and_false, ite_false, NRing.mul_zero]
        rw [hzero]
        simp only [elemUnit, hjd, and_false, ite_false]
    . have hzero : finSum (fun k : Fin n =>
          (if i = a /\ k = b then (1 : K) else 0) * (if k = b /\ j = d then (1 : K) else 0)) = 0 := by
        rw [finSum_congr (g := fun _ => (0 : K))]
        . exact finSum_zero
        . intro k; simp only [hia, false_and, ite_false, NRing.zero_mul]
      rw [hzero]
      simp only [elemUnit, hia, false_and, ite_false]
  . simp only [hbc, ite_false]
    have hzero : finSum (fun k : Fin n =>
        (if i = a /\ k = b then (1 : K) else 0) * (if k = c /\ j = d then (1 : K) else 0)) = 0 := by
      rw [finSum_congr (g := fun _ => (0 : K))]
      . exact finSum_zero
      . intro k
        by_cases hkb : k = b
        . subst hkb
          simp only [hbc, false_and, ite_false, NRing.mul_zero]
        . simp only [hkb, and_false, ite_false, NRing.zero_mul]
    exact hzero

/-- Non-commutativity + nonzero anticommutator witness in `Mat n K` for any `n >= 2`
    whenever `Ne (1 : K) (0 : K)`. Works EVEN in characteristic 2 (`ModP 2`)! -/
theorem elemUnit_anticomm_nonzero {n : Nat} {K : Type u} [CRing K]
    (hn : 2 <= n) (h01 : Ne (1 : K) (0 : K)) :
    let e00 : Mat n K := elemUnit (Fin.mk 0 (by omega)) (Fin.mk 0 (by omega))
    let e01 : Mat n K := elemUnit (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega))
    Ne (e00 * e01 + e01 * e00) (0 : Mat n K) /\ Ne (e00 * e01) (e01 * e00) := by
  dsimp only
  have h1 : (elemUnit (K := K) (Fin.mk 0 (by omega)) (Fin.mk 0 (by omega)) : Mat n K) *
      elemUnit (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega)) =
      elemUnit (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega)) := by
    rw [elemUnit_mul]; simp only [ite_true]
  have h2 : (elemUnit (K := K) (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega)) : Mat n K) *
      elemUnit (Fin.mk 0 (by omega)) (Fin.mk 0 (by omega)) = (0 : Mat n K) := by
    rw [elemUnit_mul]
    have hne : Ne (Fin.mk 1 (by omega) : Fin n) (Fin.mk 0 (by omega)) := by
      intro hc
      have hv : (1 : Nat) = (0 : Nat) := congrArg Fin.val hc
      omega
    simp only [hne, ite_false]
  rw [h1, h2, NRing.add_zero]
  have hne0 : Ne (elemUnit (K := K) (Fin.mk 0 (by omega)) (Fin.mk 1 (by omega)) : Mat n K) (0 : Mat n K) := by
    intro hc
    have hentry := congrFun (congrFun hc (Fin.mk 0 (by omega))) (Fin.mk 1 (by omega))
    simp only [elemUnit, and_self, ite_true] at hentry
    exact h01 hentry
  exact And.intro hne0 hne0

end Mat

end CatalyticPower
