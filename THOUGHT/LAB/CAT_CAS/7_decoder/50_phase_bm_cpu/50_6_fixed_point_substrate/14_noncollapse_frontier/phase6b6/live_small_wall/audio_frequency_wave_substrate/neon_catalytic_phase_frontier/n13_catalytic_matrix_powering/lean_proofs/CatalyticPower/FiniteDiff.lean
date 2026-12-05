-- SPDX-License-Identifier: Apache-2.0
import CatalyticPower.Ring

/-!
# Exact Non-Commutative `r`-ary Finite-Difference Catalytic Powering
(`CatalyticPower.FiniteDiff`)

Proves over EVERY commutative unital ring `K` and EVERY associative
(non-commutative, NO `mul_comm`) `K`-algebra `R`:
1. `nc_finitediff_identity`:
   `sum_{k=0}^r (-1)^{r-k} * C(r, k) * (W + k * A)^r = (r! : K) * A^r`
2. `fd1_unnormalized_correct` and `fd1_catalytic_correct`:
   An explicit 1-level catalytic machine `execFD1` making EXACTLY `r + 1`
   oracle accesses to `A` (`r` forward additions + `1` conjugated restoring
   addition via `invNegR`), cleanly restoring ANY arbitrary dirty register
   `W : R`, and outputting `O + A^r` (when `r!` and `-r` are units in `K`).

100% pure 7-bit ASCII. ZERO Mathlib.
-/

namespace CatalyticPower

universe u v

namespace FiniteDiff

-- ---------------------------------------------------------------------------
-- Exact integer binomial coefficients, factorials, and forward differences
-- ---------------------------------------------------------------------------

def choose : Nat -> Nat -> Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

def fact : Nat -> Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

def signPow (n : Nat) : Int :=
  if n % 2 = 0 then 1 else -1

def fdWeight (r k : Nat) : Int :=
  signPow (r - k) * (choose r k : Int)

theorem signPow_zero : signPow 0 = 1 := rfl

theorem signPow_succ (n : Nat) : signPow (n + 1) = -(signPow n) := by
  unfold signPow
  by_cases h : n % 2 = 0
  . have hne : Ne ((n + 1) % 2) 0 := by omega
    simp only [h, ite_true, hne, ite_false]
  . have h2 : (n + 1) % 2 = 0 := by omega
    simp only [h, ite_false, h2, ite_true]
    rfl

theorem choose_eq_zero_of_lt {n k : Nat} (h : n < k) : choose n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ _ => rfl
  | succ n' ih =>
    cases k with
    | zero => omega
    | succ k' =>
      have h1 : n' < k' := by omega
      have h2 : n' < k' + 1 := by omega
      simp only [choose, ih h1, ih h2]

theorem choose_self (n : Nat) : choose n n = 1 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [choose, ih, choose_eq_zero_of_lt (Nat.lt_succ_self k)]

theorem choose_succ_self (n : Nat) : choose (n + 1) n = n + 1 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [choose, ih, choose_self, choose_eq_zero_of_lt (Nat.lt_succ_self k)]

/-- Iterated forward difference `(Delta^r f)(x)` over `Int`. -/
def fwdDiff : Nat -> (Int -> Int) -> Int -> Int
  | 0, f, x => f x
  | r + 1, f, x => fwdDiff r f (x + 1) - fwdDiff r f x

theorem fwdDiff_add (r : Nat) (f g : Int -> Int) (x : Int) :
    fwdDiff r (fun t => f t + g t) x = fwdDiff r f x + fwdDiff r g x := by
  induction r generalizing x with
  | zero => rfl
  | succ k ih =>
    simp only [fwdDiff, ih]
    omega

theorem fwdDiff_const_mul (r : Nat) (c : Int) (f : Int -> Int) (x : Int) :
    fwdDiff r (fun t => c * f t) x = c * fwdDiff r f x := by
  induction r generalizing x with
  | zero => rfl
  | succ k ih =>
    simp only [fwdDiff, ih]
    rw [Int.mul_sub]

theorem fwdDiff_const_zero (r : Nat) (c : Int) (x : Int) (hr : 0 < r) :
    fwdDiff r (fun _ => c) x = 0 := by
  cases r with
  | zero => omega
  | succ k =>
    induction k generalizing x with
    | zero =>
      change c - c = 0
      omega
    | succ m ih =>
      change fwdDiff (m + 1) (fun _ => c) (x + 1) - fwdDiff (m + 1) (fun _ => c) x = 0
      rw [ih (x + 1) (Nat.zero_lt_succ m), ih x (Nat.zero_lt_succ m)]
      rfl

theorem fwdDiff_congr (r : Nat) {f g : Int -> Int} (h : forall t, f t = g t) (x : Int) :
    fwdDiff r f x = fwdDiff r g x := by
  induction r generalizing x with
  | zero => exact h x
  | succ k ih => simp only [fwdDiff, ih]

/-- Helper sum `sum_{j=0}^m f(j)` over `Int`. -/
def intSumFin : Nat -> (Nat -> Int) -> Int
  | 0, f => f 0
  | m + 1, f => intSumFin m f + f (m + 1)

theorem intSumFin_add (m : Nat) (f g : Nat -> Int) :
    intSumFin m (fun j => f j + g j) = intSumFin m f + intSumFin m g := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [intSumFin, ih]
    omega

theorem intSumFin_neg (m : Nat) (f : Nat -> Int) :
    intSumFin m (fun j => -(f j)) = -(intSumFin m f) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [intSumFin, ih]
    omega

theorem intSumFin_congr (m : Nat) {f g : Nat -> Int}
    (h : forall j, j <= m -> f j = g j) :
    intSumFin m f = intSumFin m g := by
  induction m with
  | zero => exact h 0 (Nat.le_refl 0)
  | succ k ih =>
    simp only [intSumFin]
    rw [ih (fun j hj => h j (Nat.le_trans hj (Nat.le_succ k))),
        h (k + 1) (Nat.le_refl (k + 1))]

theorem intSumFin_shift (m : Nat) (f : Nat -> Int) :
    intSumFin (m + 1) f = f 0 + intSumFin m (fun j => f (j + 1)) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    change intSumFin (k + 1) f + f (k + 2) = f 0 + (intSumFin k (fun j => f (j + 1)) + f (k + 2))
    rw [ih]
    omega

/-- Binomial expansion of `(x + 1)^m` over `Int` using `intSumFin`. -/
theorem int_binom_succ (m : Nat) (x : Int) :
    (x + 1) ^ m = intSumFin m (fun j => (choose m j : Int) * x ^ j) := by
  induction m with
  | zero =>
    simp only [Int.pow_zero, intSumFin, choose, Int.mul_one]
    rfl
  | succ k ih =>
    rw [Int.pow_succ, ih]
    have hmul : forall s : Int, s * (x + 1) = s * x + s := by
      intro s; rw [Int.mul_add, Int.mul_one]
    rw [hmul]
    have hmul_sum : forall (n : Nat) (g : Nat -> Int),
        intSumFin n g * x = intSumFin n (fun j => g j * x) := by
      intro n g
      induction n with
      | zero => rfl
      | succ t iht =>
        simp only [intSumFin, Int.add_mul, iht]
    rw [hmul_sum]
    cases k with
    | zero =>
      simp only [intSumFin, choose, Int.pow_zero, Int.pow_succ]
      omega
    | succ k' =>
      rw [intSumFin_shift (k' + 1)]
      change intSumFin (k' + 1) (fun j => (choose (k' + 1) j : Int) * x ^ j * x) +
             intSumFin (k' + 1) (fun j => (choose (k' + 1) j : Int) * x ^ j) =
             (choose (k' + 2) 0 : Int) * x ^ 0 +
             (intSumFin k' (fun j => (choose (k' + 2) (j + 1) : Int) * x ^ (j + 1)) +
              (choose (k' + 2) (k' + 2) : Int) * x ^ (k' + 2))
      have h1 : intSumFin (k' + 1) (fun j => (choose (k' + 1) j : Int) * x ^ j * x) =
          intSumFin k' (fun j => (choose (k' + 1) j : Int) * x ^ (j + 1)) +
          (choose (k' + 1) (k' + 1) : Int) * x ^ (k' + 2) := by
        simp only [intSumFin]
        have hstep : forall j, (choose (k' + 1) j : Int) * x ^ j * x =
            (choose (k' + 1) j : Int) * x ^ (j + 1) := by
          intro j; rw [Int.mul_assoc, Int.pow_succ]
        rw [intSumFin_congr k' (fun j _ => hstep j), hstep (k' + 1)]
      have h2 : intSumFin (k' + 1) (fun j => (choose (k' + 1) j : Int) * x ^ j) =
          (choose (k' + 1) 0 : Int) * x ^ 0 +
          intSumFin k' (fun j => (choose (k' + 1) (j + 1) : Int) * x ^ (j + 1)) := by
        exact intSumFin_shift k' (fun j => (choose (k' + 1) j : Int) * x ^ j)
      have hmid :
          intSumFin k' (fun j => (choose (k' + 1) j : Int) * x ^ (j + 1)) +
          intSumFin k' (fun j => (choose (k' + 1) (j + 1) : Int) * x ^ (j + 1)) =
          intSumFin k' (fun j => (choose (k' + 2) (j + 1) : Int) * x ^ (j + 1)) := by
        rw [<- intSumFin_add]
        apply intSumFin_congr
        intro j _
        have hpasc : choose (k' + 2) (j + 1) = choose (k' + 1) j + choose (k' + 1) (j + 1) := rfl
        rw [hpasc, Int.natCast_add, Int.add_mul]
      have h0a : choose (k' + 1) 0 = 1 := rfl
      have h0b : choose (k' + 2) 0 = 1 := rfl
      rw [h1, h2, choose_self (k' + 1), choose_self (k' + 2), h0a, h0b, <- hmid]
      omega

/-- Exact closed form of `fwdDiff r f x` as alternating binomial sum. -/
def fdSum (r : Nat) (f : Int -> Int) (x : Int) : Int :=
  intSumFin r (fun k => fdWeight r k * f (x + (k : Int)))

theorem fdWeight_pascal (m k : Nat) (hk : k <= m) :
    fdWeight (m + 1) k - fdWeight (m + 1) (k + 1) = fdWeight (m + 2) (k + 1) := by
  unfold fdWeight
  have hsub1 : m + 2 - (k + 1) = m + 1 - k := by omega
  have hsub2 : m + 1 - k = (m + 1 - (k + 1)) + 1 := by omega
  have hpasc : choose (m + 2) (k + 1) = choose (m + 1) k + choose (m + 1) (k + 1) := rfl
  rw [hsub1, hpasc, hsub2, signPow_succ, Int.natCast_add, Int.mul_add, Int.neg_mul, Int.neg_mul]
  omega

theorem fwdDiff_eq_fdSum (r : Nat) (f : Int -> Int) (x : Int) :
    fwdDiff r f x = fdSum r f x := by
  induction r generalizing x with
  | zero =>
    change f x = (if 0 % 2 = 0 then (1 : Int) else -1) * (1 : Int) * f (x + 0)
    rw [Int.add_zero]
    simp only [ite_true, Int.one_mul]
  | succ n ih =>
    simp only [fwdDiff, ih]
    unfold fdSum
    cases n with
    | zero =>
      change (1 : Int) * (1 : Int) * f (x + 1 + 0) - (1 : Int) * (1 : Int) * f (x + 0) =
             (-1 : Int) * (1 : Int) * f (x + 0) + (1 : Int) * (1 : Int) * f (x + 1)
      have h1 : x + 1 + 0 = x + 1 := by omega
      have h0 : x + 0 = x := by omega
      rw [h1, h0]
      omega
    | succ m =>
      have hA : intSumFin (m + 1) (fun k => fdWeight (m + 1) k * f (x + 1 + (k : Int))) =
          intSumFin m (fun k => fdWeight (m + 1) k * f (x + ((k + 1 : Nat) : Int))) +
          fdWeight (m + 1) (m + 1) * f (x + ((m + 2 : Nat) : Int)) := by
        simp only [intSumFin]
        have hcongr : intSumFin m (fun k => fdWeight (m + 1) k * f (x + 1 + (k : Int))) =
            intSumFin m (fun k => fdWeight (m + 1) k * f (x + ((k + 1 : Nat) : Int))) := by
          apply intSumFin_congr
          intro j _
          have harg : x + 1 + (j : Int) = x + ((j + 1 : Nat) : Int) := by omega
          rw [harg]
        have hlast : x + 1 + ((m + 1 : Nat) : Int) = x + ((m + 2 : Nat) : Int) := by omega
        rw [hcongr, hlast]
      have hB : intSumFin (m + 1) (fun k => fdWeight (m + 1) k * f (x + (k : Int))) =
          fdWeight (m + 1) 0 * f (x + (0 : Int)) +
          intSumFin m (fun k => fdWeight (m + 1) (k + 1) * f (x + ((k + 1 : Nat) : Int))) := by
        exact intSumFin_shift m (fun k => fdWeight (m + 1) k * f (x + (k : Int)))
      have hR : intSumFin (m + 2) (fun k => fdWeight (m + 2) k * f (x + (k : Int))) =
          fdWeight (m + 2) 0 * f (x + (0 : Int)) +
          (intSumFin m (fun k => fdWeight (m + 2) (k + 1) * f (x + ((k + 1 : Nat) : Int))) +
           fdWeight (m + 2) (m + 2) * f (x + ((m + 2 : Nat) : Int))) := by
        rw [intSumFin_shift (m + 1)]
        rfl
      have hmid :
          intSumFin m (fun k => fdWeight (m + 1) k * f (x + ((k + 1 : Nat) : Int))) -
          intSumFin m (fun k => fdWeight (m + 1) (k + 1) * f (x + ((k + 1 : Nat) : Int))) =
          intSumFin m (fun k => fdWeight (m + 2) (k + 1) * f (x + ((k + 1 : Nat) : Int))) := by
        have hsub : forall a b : Int, a - b = a + (-b) := fun _ _ => rfl
        rw [hsub, <- intSumFin_neg, <- intSumFin_add]
        apply intSumFin_congr
        intro k hk
        rw [<- Int.neg_mul, <- Int.add_mul, <- hsub, fdWeight_pascal m k hk]
      have h0 : -(fdWeight (m + 1) 0) = fdWeight (m + 2) 0 := by
        unfold fdWeight
        have hc1 : choose (m + 1) 0 = 1 := rfl
        have hc2 : choose (m + 2) 0 = 1 := rfl
        rw [Nat.sub_zero, Nat.sub_zero, hc1, hc2, signPow_succ (m + 1), Int.neg_mul]
      have htop : fdWeight (m + 1) (m + 1) = fdWeight (m + 2) (m + 2) := by
        unfold fdWeight
        simp only [Nat.sub_self, choose_self]
      rw [hA, hB, hR, <- htop, <- h0, <- hmid, Int.neg_mul]
      omega

/-- Key finite-difference theorem over `Int`:
    `(Delta^r (t -> t^m))(x) = if m = r then r! else 0` for all `m <= r`. -/
theorem fwdDiff_pow_le (r m : Nat) (hle : m <= r) (x : Int) :
    fwdDiff r (fun t => t ^ m) x = if m = r then (fact r : Int) else 0 := by
  induction r generalizing m x with
  | zero =>
    have hm : m = 0 := by omega
    subst hm
    simp only [fwdDiff, Int.pow_zero, ite_true, fact]
    rfl
  | succ k ih =>
    cases m with
    | zero =>
      have hne : Ne (0 : Nat) (k + 1) := by omega
      simp only [hne, ite_false]
      rw [fwdDiff_congr (k + 1) (g := fun _ => (1 : Int)) (fun _ => Int.pow_zero _)]
      exact fwdDiff_const_zero (k + 1) 1 x (Nat.zero_lt_succ k)
    | succ m' =>
      have hstep : fwdDiff (k + 1) (fun t => t ^ (m' + 1)) x =
          fwdDiff k (fun t => (t + 1) ^ (m' + 1) - t ^ (m' + 1)) x := by
        have hshift : forall (n : Nat) (g : Int -> Int) (y : Int),
            fwdDiff n (fun t => g (t + 1)) y = fwdDiff n g (y + 1) := by
          intro n g
          induction n with
          | zero => intro y; rfl
          | succ d ihd => intro y; simp only [fwdDiff, ihd]
        have hsub : forall (n : Nat) (f g : Int -> Int) (y : Int),
            fwdDiff n (fun t => f t - g t) y = fwdDiff n f y - fwdDiff n g y := by
          intro n f g
          induction n with
          | zero => intro y; rfl
          | succ d ihd => intro y; simp only [fwdDiff, ihd]; omega
        rw [hsub, hshift k (fun t => t ^ (m' + 1)) x]
        rfl
      rw [hstep]
      have hexp : forall t : Int,
          (t + 1) ^ (m' + 1) - t ^ (m' + 1) =
            intSumFin m' (fun j => (choose (m' + 1) j : Int) * t ^ j) := by
        intro t
        rw [int_binom_succ (m' + 1) t]
        simp only [intSumFin, choose_self]
        change intSumFin m' (fun j => (choose (m' + 1) j : Int) * t ^ j) +
               1 * t ^ (m' + 1) - t ^ (m' + 1) = _
        omega
      rw [fwdDiff_congr k hexp]
      have hlin : forall (n : Nat) (c : Nat -> Int),
          fwdDiff k (fun t => intSumFin n (fun j => c j * t ^ j)) x =
            intSumFin n (fun j => c j * fwdDiff k (fun t => t ^ j) x) := by
        intro n c
        induction n with
        | zero =>
          simp only [intSumFin]
          exact fwdDiff_const_mul k (c 0) (fun t => t ^ 0) x
        | succ d ihd =>
          simp only [intSumFin]
          rw [fwdDiff_add, ihd, fwdDiff_const_mul]
      rw [hlin]
      by_cases hmk : m' = k
      . subst hmk
        simp only [ite_true]
        have hzero_lt : forall (d : Nat), d < m' ->
            intSumFin d (fun j => (choose (m' + 1) j : Int) * fwdDiff m' (fun t => t ^ j) x) = 0 := by
          intro d hd
          induction d with
          | zero =>
            simp only [intSumFin]
            rw [ih 0 (by omega) x]
            have hne : Ne (0 : Nat) m' := by omega
            simp only [hne, ite_false, Int.mul_zero]
          | succ d' ihd =>
            simp only [intSumFin, ihd (by omega)]
            rw [ih (d' + 1) (by omega) x]
            have hne : Ne (d' + 1) m' := by omega
            simp only [hne, ite_false, Int.mul_zero, Int.add_zero]
        cases m' with
        | zero =>
          simp only [intSumFin, choose, fact, ih 0 (Nat.le_refl 0) x, ite_true]
          rfl
        | succ s =>
          simp only [intSumFin]
          rw [hzero_lt s (Nat.lt_succ_self s), Int.zero_add,
              ih (s + 1) (Nat.le_refl (s + 1)) x]
          simp only [ite_true, choose_succ_self (s + 1), fact, Int.natCast_mul]
      . have hne : Ne (m' + 1) (k + 1) := by omega
        simp only [hne, ite_false]
        have hall0 : forall d, d <= m' ->
            intSumFin d (fun j => (choose (m' + 1) j : Int) * fwdDiff k (fun t => t ^ j) x) = 0 := by
          intro d hd
          induction d with
          | zero =>
            simp only [intSumFin, ih 0 (by omega) x]
            have hne0 : Ne (0 : Nat) k := by omega
            simp only [hne0, ite_false, Int.mul_zero]
          | succ d' ihd =>
            simp only [intSumFin, ihd (by omega), ih (d' + 1) (by omega) x]
            have hne1 : Ne (d' + 1) k := by omega
            simp only [hne1, ite_false, Int.mul_zero, Int.add_zero]
        exact hall0 m' (Nat.le_refl m')

-- ---------------------------------------------------------------------------
-- Non-commutative binomial expansion over ANY associative `K`-algebra `R`
-- ---------------------------------------------------------------------------

def listSum {R : Type v} [NRing R] : List R -> R
  | [] => 0
  | x :: xs => x + listSum xs

theorem listSum_append {R : Type v} [NRing R] (xs ys : List R) :
    listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => exact (NRing.zero_add _).symm
  | cons x rest ih =>
    simp only [List.cons_append, listSum, ih, NRing.add_assoc]

theorem listSum_mul_right {R : Type v} [NRing R] (xs : List R) (b : R) :
    listSum xs * b = listSum (xs.map (fun x => x * b)) := by
  induction xs with
  | nil => exact NRing.zero_mul b
  | cons x rest ih =>
    simp only [listSum, List.map_cons, NRing.right_distrib, ih]

theorem listSum_smul {K : Type u} {R : Type v} [CRing K] [KAlg K R] (c : K) (xs : List R) :
    KAlg.smul c (listSum xs) = listSum (xs.map (fun x => KAlg.smul c x)) := by
  induction xs with
  | nil => exact KAlg.smul_zero c
  | cons x rest ih =>
    simp only [listSum, List.map_cons, KAlg.smul_add, ih]

theorem listSum_map_add {R : Type v} [NRing R] {alpha : Type} (xs : List alpha)
    (f g : alpha -> R) :
    listSum (xs.map (fun a => f a + g a)) = listSum (xs.map f) + listSum (xs.map g) := by
  induction xs with
  | nil => exact (NRing.add_zero 0).symm
  | cons a rest ih =>
    simp only [List.map_cons, listSum, ih]
    rw [NRing.add_assoc,
        <- NRing.add_assoc (g a) (listSum (rest.map f)) (listSum (rest.map g)),
        NRing.add_comm (g a) (listSum (rest.map f)),
        NRing.add_assoc (listSum (rest.map f)) (g a) (listSum (rest.map g)),
        <- NRing.add_assoc]

/-- Pure-ASCII list membership predicate. -/
def inList {alpha : Type} (x : alpha) : List alpha -> Prop
  | [] => False
  | a :: rest => x = a \/ inList x rest

theorem inList_append {alpha : Type} {x : alpha} {xs ys : List alpha} :
    inList x (xs ++ ys) -> inList x xs \/ inList x ys := by
  induction xs with
  | nil => intro h; exact Or.inr h
  | cons a rest ih =>
    intro h
    cases h with
    | inl heq => exact Or.inl (Or.inl heq)
    | inr hrest =>
      cases ih hrest with
      | inl hl => exact Or.inl (Or.inr hl)
      | inr hr => exact Or.inr hr

theorem inList_map {alpha beta : Type} {f : alpha -> beta} {y : beta} {xs : List alpha} :
    inList y (xs.map f) -> Exists (fun a => inList a xs /\ f a = y) := by
  induction xs with
  | nil => intro h; exact False.elim h
  | cons a rest ih =>
    intro h
    cases h with
    | inl heq => exact Exists.intro a (And.intro (Or.inl rfl) heq.symm)
    | inr hrest =>
      cases ih hrest with
      | intro b hb => exact Exists.intro b (And.intro (Or.inr hb.1) hb.2)

theorem listSum_map_congr {R : Type v} [NRing R] {alpha : Type} (xs : List alpha)
    {f g : alpha -> R} (h : forall a, inList a xs -> f a = g a) :
    listSum (xs.map f) = listSum (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.map_cons, listSum]
    rw [h a (Or.inl rfl), ih (fun b hb => h b (Or.inr hb))]

/-- All length-`r` Boolean words representing non-commutative monomials in `(W, A)`. -/
def boolWords : Nat -> List (List Bool)
  | 0 => [[]]
  | n + 1 => (boolWords n).map (fun w => w ++ [false]) ++
             (boolWords n).map (fun w => w ++ [true])

def countTrue : List Bool -> Nat
  | [] => 0
  | false :: rest => countTrue rest
  | true :: rest => countTrue rest + 1

theorem countTrue_append (w1 w2 : List Bool) :
    countTrue (w1 ++ w2) = countTrue w1 + countTrue w2 := by
  induction w1 with
  | nil => simp only [List.nil_append, countTrue, Nat.zero_add]
  | cons b rest ih =>
    cases b with
    | false => simp only [List.cons_append, countTrue, ih]
    | true => simp only [List.cons_append, countTrue, ih]; omega

/-- Non-commutative word evaluation: `false |-> W`, `true |-> A`. -/
def evalBoolWord {R : Type v} [NRing R] (W A : R) : List Bool -> R
  | [] => 1
  | false :: rest => W * evalBoolWord W A rest
  | true :: rest => A * evalBoolWord W A rest

theorem evalBoolWord_append {R : Type v} [NRing R] (W A : R) (w1 w2 : List Bool) :
    evalBoolWord W A (w1 ++ w2) = evalBoolWord W A w1 * evalBoolWord W A w2 := by
  induction w1 with
  | nil => simp only [List.nil_append, evalBoolWord, NRing.one_mul]
  | cons b rest ih =>
    cases b with
    | false => simp only [List.cons_append, evalBoolWord, ih, NRing.mul_assoc]
    | true => simp only [List.cons_append, evalBoolWord, ih, NRing.mul_assoc]

theorem boolWords_countTrue_le (r : Nat) :
    forall w, inList w (boolWords r) -> countTrue w <= r := by
  induction r with
  | zero =>
    intro w hw
    cases hw with
    | inl heq => subst heq; exact Nat.le_refl 0
    | inr hf => exact False.elim hf
  | succ k ih =>
    intro w hw
    cases inList_append hw with
    | inl hl =>
      cases inList_map hl with
      | intro u hu =>
        rw [<- hu.2, countTrue_append]
        have hle := ih u hu.1
        change countTrue u + 0 <= k + 1
        omega
    | inr hr =>
      cases inList_map hr with
      | intro u hu =>
        rw [<- hu.2, countTrue_append]
        have hle := ih u hu.1
        change countTrue u + 1 <= k + 1
        omega

/-- Non-commutative binomial expansion:
    `(W + c * A)^r = sum_{w in boolWords r} c^{countTrue w} * evalBoolWord W A w`. -/
theorem nc_binomial_expand {K : Type u} {R : Type v} [CRing K] [KAlg K R]
    (W A : R) (c : K) (r : Nat) :
    NRing.npow (W + KAlg.smul c A) r =
      listSum ((boolWords r).map (fun w =>
        KAlg.smul (NRing.npow c (countTrue w)) (evalBoolWord W A w))) := by
  induction r with
  | zero =>
    simp only [NRing.npow, boolWords, List.map_cons, List.map_nil, listSum, countTrue,
      evalBoolWord, KAlg.one_smul, NRing.add_zero]
  | succ k ih =>
    rw [NRing.npow_succ, ih, NRing.left_distrib]
    simp only [boolWords, List.map_append, listSum_append, List.map_map]
    rw [listSum_mul_right, listSum_mul_right, List.map_map, List.map_map]
    congr 1
    . apply listSum_map_congr
      intro w _
      simp only [Function.comp_apply, countTrue_append, evalBoolWord_append]
      change KAlg.smul (NRing.npow c (countTrue w)) (evalBoolWord W A w) * W =
             KAlg.smul (NRing.npow c (countTrue w + 0)) (evalBoolWord W A w * (W * 1))
      rw [Nat.add_zero, NRing.mul_one, KAlg.smul_mul_left]
    . apply listSum_map_congr
      intro w _
      simp only [Function.comp_apply, countTrue_append, evalBoolWord_append]
      change KAlg.smul (NRing.npow c (countTrue w)) (evalBoolWord W A w) * KAlg.smul c A =
             KAlg.smul (NRing.npow c (countTrue w + 1)) (evalBoolWord W A w * (A * 1))
      rw [NRing.mul_one, NRing.npow_succ, KAlg.smul_mul_left, KAlg.smul_mul_right,
          <- KAlg.mul_smul]

theorem listSum_boolWords_allTrue {K : Type u} {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (W A : R) (s : K) :
    listSum ((boolWords r).map (fun w =>
      if countTrue w = r then KAlg.smul s (evalBoolWord W A w) else 0)) =
      KAlg.smul s (NRing.npow A r) := by
  induction r with
  | zero =>
    simp only [boolWords, List.map_cons, List.map_nil, listSum, countTrue, ite_true,
      evalBoolWord, NRing.npow_zero, NRing.add_zero]
  | succ k ih =>
    simp only [boolWords, List.map_append, listSum_append, List.map_map]
    have hleft :
        listSum ((boolWords k).map
          (Function.comp (fun w => if countTrue w = k + 1 then KAlg.smul s (evalBoolWord W A w) else 0)
           (fun w => w ++ [false]))) = 0 := by
      have hz : listSum ((boolWords k).map (fun _ => (0 : R))) = 0 := by
        induction (boolWords k) with
        | nil => rfl
        | cons _ rest ihr => simp only [List.map_cons, listSum, ihr, NRing.add_zero]
      have h1 :
          listSum ((boolWords k).map
            (Function.comp (fun w => if countTrue w = k + 1 then KAlg.smul s (evalBoolWord W A w) else 0)
             (fun w => w ++ [false]))) =
          listSum ((boolWords k).map (fun _ => (0 : R))) := by
        apply listSum_map_congr
        intro u hu
        simp only [Function.comp_apply]
        have hle := boolWords_countTrue_le k u hu
        have hct : countTrue (u ++ [false]) = countTrue u := by
          rw [countTrue_append]; exact Nat.add_zero _
        have hne : Ne (countTrue (u ++ [false])) (k + 1) := by omega
        simp only [hne, ite_false]
      rw [h1, hz]
    have hright :
        listSum ((boolWords k).map
          (Function.comp (fun w => if countTrue w = k + 1 then KAlg.smul s (evalBoolWord W A w) else 0)
           (fun w => w ++ [true]))) =
        listSum ((boolWords k).map (fun u =>
          (if countTrue u = k then KAlg.smul s (evalBoolWord W A u) else 0) * A)) := by
      apply listSum_map_congr
      intro u _
      simp only [Function.comp_apply]
      have hct : countTrue (u ++ [true]) = countTrue u + 1 := by
        rw [countTrue_append]; rfl
      rw [hct, evalBoolWord_append]
      change (if countTrue u + 1 = k + 1 then KAlg.smul s (evalBoolWord W A u * (A * 1)) else 0) =
             (if countTrue u = k then KAlg.smul s (evalBoolWord W A u) else 0) * A
      by_cases hu : countTrue u = k
      . simp only [hu, ite_true, NRing.mul_one, KAlg.smul_mul_left]
      . have hu2 : Ne (countTrue u + 1) (k + 1) := by omega
        simp only [hu, hu2, ite_false, NRing.zero_mul]
    have hmulR :
        listSum ((boolWords k).map (fun u =>
          (if countTrue u = k then KAlg.smul s (evalBoolWord W A u) else 0) * A)) =
        listSum ((boolWords k).map (fun u =>
          if countTrue u = k then KAlg.smul s (evalBoolWord W A u) else 0)) * A := by
      rw [listSum_mul_right, List.map_map]
      rfl
    rw [hleft, NRing.zero_add, hright, hmulR, ih, KAlg.smul_mul_left, NRing.npow_succ]

-- ---------------------------------------------------------------------------
-- Theorem 1: Exact non-commutative `r`-ary FiniteDiff identity
-- ---------------------------------------------------------------------------

/-- Partial finite-difference accumulator `sum_{k=0}^j fdWeight(r, k) * (W + k * A)^r`. -/
def fdAccum (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (W A : R) : Nat -> R
  | 0 => KAlg.smul (intCastK (K := K) (fdWeight r 0)) (NRing.npow W r)
  | j + 1 =>
    fdAccum K r W A j +
      KAlg.smul (intCastK (K := K) (fdWeight r (j + 1)))
        (NRing.npow (W + KAlg.smul (natCastK (K := K) (j + 1)) A) r)

theorem fdAccum_eq_wordSum (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (W A : R) (j : Nat) :
    fdAccum K r W A j =
      listSum ((boolWords r).map (fun w =>
        KAlg.smul (intCastK (K := K) (intSumFin j (fun k => fdWeight r k * ((k : Int) ^ countTrue w))))
          (evalBoolWord W A w))) := by
  induction j with
  | zero =>
    simp only [fdAccum, intSumFin]
    have hW : W = W + KAlg.smul (intCastK (K := K) 0) A := by
      rw [intCastK_zero, KAlg.zero_smul, NRing.add_zero]
    have hexp := nc_binomial_expand (K := K) W A (intCastK (K := K) 0) r
    rw [<- hW] at hexp
    rw [hexp, listSum_smul, List.map_map]
    apply listSum_map_congr
    intro w _
    simp only [Function.comp_apply, <- KAlg.mul_smul, <- intCastK_npow, <- intCastK_mul]
    rfl
  | succ m ih =>
    simp only [fdAccum, ih, intSumFin]
    have hcast : (natCastK (K := K) (m + 1)) = intCastK (K := K) ((m + 1 : Nat) : Int) := rfl
    rw [hcast, nc_binomial_expand (K := K) W A (intCastK (K := K) ((m + 1 : Nat) : Int)) r,
        listSum_smul, List.map_map, <- listSum_map_add]
    apply listSum_map_congr
    intro w _
    simp only [Function.comp_apply, <- KAlg.mul_smul, <- KAlg.add_smul,
               <- intCastK_npow, <- intCastK_mul, <- intCastK_add]

/-- **THEOREM 1 (Exact Non-Commutative `r`-ary FiniteDiff Identity):**
    For EVERY `CRing K`, EVERY associative (non-commutative!) `K`-algebra `R`,
    EVERY `r : Nat`, and ALL `W A : R`:
      `sum_{k=0}^r (-1)^{r-k} * C(r, k) * (W + k * A)^r = (r! : K) * A^r`. -/
theorem nc_finitediff_identity (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (W A : R) :
    fdAccum K r W A r = KAlg.smul (natCastK (K := K) (fact r)) (NRing.npow A r) := by
  rw [fdAccum_eq_wordSum K r W A r]
  have hcongr :
      listSum ((boolWords r).map (fun w =>
        KAlg.smul (intCastK (K := K) (intSumFin r (fun k => fdWeight r k * ((k : Int) ^ countTrue w))))
          (evalBoolWord W A w))) =
      listSum ((boolWords r).map (fun w =>
        if countTrue w = r
        then KAlg.smul (natCastK (K := K) (fact r)) (evalBoolWord W A w)
        else 0)) := by
    apply listSum_map_congr
    intro w hw
    have hle := boolWords_countTrue_le r w hw
    have hfd : intSumFin r (fun k => fdWeight r k * ((k : Int) ^ countTrue w)) =
        if countTrue w = r then (fact r : Int) else 0 := by
      have h0 : intSumFin r (fun k => fdWeight r k * ((k : Int) ^ countTrue w)) =
          fdSum r (fun t => t ^ countTrue w) 0 := by
        unfold fdSum
        apply intSumFin_congr
        intro k _
        rw [Int.zero_add]
      rw [h0, <- fwdDiff_eq_fdSum]
      exact fwdDiff_pow_le r (countTrue w) hle 0
    rw [hfd]
    by_cases hct : countTrue w = r
    . simp only [hct, ite_true]
      rfl
    . simp only [hct, ite_false, intCastK_zero, KAlg.zero_smul]
  rw [hcongr, listSum_boolWords_allTrue r W A (natCastK (K := K) (fact r))]

-- ---------------------------------------------------------------------------
-- Executable 1-Level Catalytic `r`-ary FiniteDiff Machine (r + 1 Oracle Calls)
-- ---------------------------------------------------------------------------

structure FD1State (R : Type v) where
  W : R
  O : R
  calls : Nat

/-- Loop executing `j` oracle additions `W <- W + A` and accumulating `fdWeight(r, k) * W^r`. -/
def fd1Loop (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (oracle : R -> R) : Nat -> FD1State R -> FD1State R
  | 0, st =>
    let term := KAlg.smul (intCastK (K := K) (fdWeight r 0)) (NRing.npow st.W r)
    FD1State.mk st.W (st.O + term) st.calls
  | j + 1, st =>
    let st1 := fd1Loop K r oracle j st
    let w' := oracle st1.W
    let term := KAlg.smul (intCastK (K := K) (fdWeight r (j + 1))) (NRing.npow w' r)
    FD1State.mk w' (st1.O + term) (st1.calls + 1)

theorem fd1Loop_spec (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r j : Nat) (A W0 O0 : R) (c0 : Nat) :
    fd1Loop K r (fun X => X + A) j (FD1State.mk W0 O0 c0) =
      FD1State.mk
        (W0 + KAlg.smul (natCastK (K := K) j) A)
        (O0 + fdAccum K r W0 A j)
        (c0 + j) := by
  induction j with
  | zero =>
    simp only [fd1Loop, fdAccum, natCastK_zero, KAlg.zero_smul, NRing.add_zero, Nat.add_zero]
  | succ m ih =>
    simp only [fd1Loop, ih, fdAccum]
    have hW : (W0 + KAlg.smul (natCastK (K := K) m) A) + A =
        W0 + KAlg.smul (natCastK (K := K) (m + 1)) A := by
      change (W0 + KAlg.smul (natCastK (K := K) m) A) + A =
             W0 + KAlg.smul (natCastK (K := K) m + 1) A
      rw [KAlg.add_smul, KAlg.one_smul, NRing.add_assoc]
    rw [hW, NRing.add_assoc, Nat.add_assoc]

/-- Complete 1-level catalytic `r`-ary FiniteDiff machine (unnormalized):
    makes `r` forward oracle calls plus `1` conjugated restoring call (`invNegR`),
    leaving `W` restored and `O = O0 + (r! : K) * A^r`, with `r + 1` total calls. -/
def execFD1Unnorm (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (invNegR : K) (oracle : R -> R) (W0 O0 : R) : FD1State R :=
  let st1 := fd1Loop K r oracle r (FD1State.mk W0 O0 0)
  let negR : K := -(natCastK (K := K) r)
  let wScaled := KAlg.smul invNegR st1.W
  let wCalled := oracle wScaled
  let wRestored := KAlg.smul negR wCalled
  FD1State.mk wRestored st1.O (st1.calls + 1)

/-- Normalized 1-level catalytic `r`-ary FiniteDiff machine (`O <- O + A^r`) using `invFactR`. -/
def execFD1 (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (invNegR invFactR : K) (oracle : R -> R) (W0 O0 : R) : FD1State R :=
  let factR : K := natCastK (K := K) (fact r)
  let st := execFD1Unnorm K r invNegR oracle W0 (KAlg.smul factR O0)
  FD1State.mk st.W (KAlg.smul invFactR st.O) st.calls

theorem fd1_unnormalized_correct (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (invNegR : K)
    (hNegR : (-(natCastK (K := K) r)) * invNegR = 1)
    (A W0 O0 : R) :
    let st := execFD1Unnorm K r invNegR (fun X => X + A) W0 O0
    st.W = W0 /\
    st.O = O0 + KAlg.smul (natCastK (K := K) (fact r)) (NRing.npow A r) /\
    st.calls = r + 1 := by
  dsimp only [execFD1Unnorm]
  rw [fd1Loop_spec K r r A W0 O0 0, Nat.zero_add]
  refine And.intro ?_ (And.intro ?_ rfl)
  . rw [KAlg.smul_add, <- KAlg.mul_smul, hNegR, KAlg.one_smul, NRing.add_assoc,
        <- KAlg.add_smul, NRing.add_neg, KAlg.zero_smul, NRing.add_zero]
  . exact congrArg (fun x => O0 + x) (nc_finitediff_identity K r W0 A)

/-- **THEOREM 1B (Exact Normalized 1-Level Catalytic Powering Machine):**
    Cleanly restores arbitrary dirty `W0`, adds `A^r` into `O0`, and makes `r + 1` calls. -/
theorem fd1_catalytic_correct (K : Type u) {R : Type v} [CRing K] [KAlg K R]
    (r : Nat) (invNegR invFactR : K)
    (hNegR : (-(natCastK (K := K) r)) * invNegR = 1)
    (hFactR : invFactR * natCastK (K := K) (fact r) = 1)
    (A W0 O0 : R) :
    let st := execFD1 K r invNegR invFactR (fun X => X + A) W0 O0
    st.W = W0 /\ st.O = O0 + NRing.npow A r /\ st.calls = r + 1 := by
  dsimp only [execFD1]
  have hu := fd1_unnormalized_correct K r invNegR hNegR A W0
    (KAlg.smul (natCastK (K := K) (fact r)) O0)
  refine And.intro hu.1 (And.intro ?_ hu.2.2)
  rw [hu.2.1, KAlg.smul_add, <- KAlg.mul_smul, <- KAlg.mul_smul, hFactR,
      KAlg.one_smul, KAlg.one_smul]

end FiniteDiff

end CatalyticPower
