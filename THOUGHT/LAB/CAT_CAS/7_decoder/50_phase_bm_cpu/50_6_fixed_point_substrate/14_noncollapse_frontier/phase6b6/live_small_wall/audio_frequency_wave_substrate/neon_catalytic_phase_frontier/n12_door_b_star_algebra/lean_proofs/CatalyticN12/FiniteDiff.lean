-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.NCProgram

/-!
# Sharp Matching Upper Bound: Non-Commutative Finite Differences (`CatalyticN12.FiniteDiff`)

Proves that for EVERY `k : Nat` (in particular `k ≥ 1`, giving `t = k + 1 ≥ 2` accesses),
there is an explicit 1-work-register clean passive non-commutative register program
`fdProg K k : List (PassInstr K 1)` with `passAccessCount (fdProg K k) = k + 1` that
cleanly restores its single work register `u` and computes `O ← O + (k! : K) • X^k` over
EVERY associative (non-commutative!) `K`-algebra `A` (`NO mul_comm`!).

Together with `Barrier.passive_nc_barrier`, this establishes the exact sharp frontier
`D^{pass}_{nc}(t) = t - 1` for all `t ≥ 2`.
-/

namespace CatalyticN12

universe u v w

namespace FiniteDiff

/-- Canonical ring homomorphism `Nat → K` for any `CRing K`. -/
def natCastK {K : Type u} [CRing K] : Nat → K
  | 0 => 0
  | n + 1 => natCastK n + 1

/-- Canonical ring homomorphism `Int → K` for any `CRing K`. -/
def intCastK {K : Type u} [CRing K] : Int → K
  | Int.ofNat n => natCastK n
  | Int.negSucc n => -(natCastK (n + 1))

theorem natCastK_add {K : Type u} [CRing K] (m n : Nat) :
    (natCastK (m + n) : K) = natCastK m + natCastK n := by
  induction n with
  | zero => simp [natCastK]
  | succ k ih =>
    change (natCastK ((m + k) + 1) : K) = natCastK m + (natCastK k + 1)
    simp only [natCastK, ih, CRing.add_assoc]

theorem natCastK_mul {K : Type u} [CRing K] (m n : Nat) :
    (natCastK (m * n) : K) = natCastK m * natCastK n := by
  induction n with
  | zero => simp [natCastK]
  | succ k ih =>
    rw [Nat.mul_succ, natCastK_add, ih, natCastK, CRing.left_distrib, NRing.mul_one]

theorem intCastK_zero {K : Type u} [CRing K] : (intCastK 0 : K) = 0 := rfl
theorem intCastK_one {K : Type u} [CRing K] : (intCastK 1 : K) = 1 := CRing.zero_add 1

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
  by_cases h : n ≤ m
  · have hm : m = (m - n) + n := (Nat.sub_add_cancel h).symm
    have hsub : (m : Int) - (n : Int) = ((m - n : Nat) : Int) := by omega
    rw [hsub]
    change (natCastK (m - n) : K) = natCastK m + -(natCastK n)
    apply NRing.add_right_cancel (a := natCastK n)
    rw [CRing.add_assoc, NRing.neg_add, NRing.add_zero, ← natCastK_add, ← hm]
  · let d := n - m - 1
    have hn : n = m + (d + 1) := by dsimp [d]; omega
    have hsub : (m : Int) - (n : Int) = Int.negSucc d := by
      have : Int.negSucc d = -((d + 1 : Nat) : Int) := rfl
      omega
    rw [hsub]
    change -(natCastK (d + 1) : K) = natCastK m + -(natCastK n)
    apply NRing.add_right_cancel (a := natCastK n)
    rw [CRing.add_assoc, NRing.neg_add, NRing.add_zero]
    rw [hn, natCastK_add m (d + 1), CRing.add_comm (natCastK m) (natCastK (d + 1)),
        ← CRing.add_assoc, NRing.neg_add, CRing.zero_add]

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
      rw [heq, intCastK_ofNat_sub n (m + 1), CRing.add_comm]; rfl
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

theorem intCastK_npow {K : Type u} [CRing K] (a : Int) (r : Nat) :
    (intCastK (a ^ r) : K) = NRing.npow (intCastK (K := K) a) r := by
  induction r with
  | zero =>
    simp only [Int.pow_zero, NRing.npow_zero]
    exact intCastK_one (K := K)
  | succ m ih =>
    rw [Int.pow_succ, intCastK_mul, ih, NRing.npow_succ]

-- =========================================================================
-- 1. Binomial Coefficients & Scalar Finite-Difference Identity in `Int`
-- =========================================================================

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

def binom : Nat → Nat → Int
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_gt_zero (n k : Nat) (h : n < k) : binom n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k' => rfl
  | succ m ih =>
    cases k with
    | zero => omega
    | succ k' =>
      simp only [binom, ih k' (by omega), ih (k' + 1) (by omega)]
      rfl

theorem binom_self (n : Nat) : binom n n = 1 := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [binom, ih, binom_gt_zero m (m + 1) (by omega)]
    rfl

theorem binom_pred (n : Nat) : binom (n + 1) n = (n + 1 : Int) := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [binom, ih, binom_self]
    have h0 : binom m (m + 1) = 0 := binom_gt_zero m (m + 1) (by omega)
    rw [h0]
    omega

def fdWeight (k j : Nat) : Int :=
  if (k - j) % 2 = 0 then binom k j else -(binom k j)

theorem fdWeight_top (k : Nat) : fdWeight k k = 1 := by
  simp [fdWeight, binom_self]

theorem fdWeight_zero (k : Nat) : fdWeight (k + 1) 0 = -(fdWeight k 0) := by
  unfold fdWeight
  simp only [Nat.sub_zero, binom]
  split
  · rename_i h
    have h2 : ¬ (k % 2 = 0) := by omega
    simp [h2]
  · rename_i h
    have h2 : k % 2 = 0 := by omega
    simp [h2]

theorem fdWeight_pascal (k j : Nat) (hj : j ≤ k) :
    fdWeight (k + 1) (j + 1) = fdWeight k j - fdWeight k (j + 1) := by
  unfold fdWeight
  have h1 : k + 1 - (j + 1) = k - j := by omega
  rw [h1]
  by_cases hlt : j < k
  · simp only [binom]
    split
    · rename_i hev
      have hodd : ¬ ((k - (j + 1)) % 2 = 0) := by omega
      simp only [hodd, ↓reduceIte]
      omega
    · rename_i hodd
      have hev : (k - (j + 1)) % 2 = 0 := by omega
      simp only [hev, ↓reduceIte]
      omega
  · have heq : j = k := by omega
    subst heq
    simp [binom, binom_gt_zero j (j + 1) (by omega)]

def fwdDiff : Nat → (Int → Int) → Int → Int
  | 0, f, a => f a
  | k + 1, f, a => fwdDiff k f (a + 1) - fwdDiff k f a

def fdSumGo (k : Nat) (f : Int → Int) (a : Int) : Nat → Int
  | 0 => fdWeight k 0 * f a
  | m + 1 => fdSumGo k f a m + fdWeight k (m + 1) * f (a + ((m + 1 : Nat) : Int))

def fdSumFin (k : Nat) (f : Int → Int) (a : Int) : Int :=
  fdSumGo k f a k

theorem fwdDiff_eq_fdSumFin (k : Nat) (f : Int → Int) (a : Int) :
    fwdDiff k f a = fdSumFin k f a := by
  induction k generalizing a with
  | zero =>
    simp [fwdDiff, fdSumFin, fdSumGo, fdWeight, binom]
  | succ m ih =>
    simp only [fwdDiff, ih]
    have hgo : ∀ j, j ≤ m →
        fdSumGo (m + 1) f a j =
          (if j = 0 then 0 else fdSumGo m f (a + 1) (j - 1)) - fdSumGo m f a j := by
      intro j hj
      induction j with
      | zero =>
        simp only [fdSumGo, ↓reduceIte, fdWeight_zero, Int.neg_mul]
        omega
      | succ r ihr =>
        simp only [fdSumGo, ihr (by omega), Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
        rw [fdWeight_pascal m r (by omega), Int.sub_mul]
        cases r with
        | zero =>
          simp only [↓reduceIte, fdSumGo]
          have ha1 : a + ((0 + 1 : Nat) : Int) = a + 1 := by omega
          rw [ha1]
          omega
        | succ r' =>
          simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, fdSumGo]
          have ha2 : a + ((r' + 1 + 1 : Nat) : Int) = (a + 1) + ((r' + 1 : Nat) : Int) := by omega
          rw [ha2]
          omega
    unfold fdSumFin
    simp only [fdSumGo, hgo m (Nat.le_refl m), fdWeight_top]
    cases m with
    | zero =>
      simp only [↓reduceIte, fdSumGo, fdWeight_top]
      have ha1 : a + ((0 + 1 : Nat) : Int) = a + 1 := by omega
      rw [ha1]
      omega
    | succ m' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, fdSumGo, fdWeight_top]
      have ha3 : a + ((m' + 1 + 1 : Nat) : Int) = (a + 1) + ((m' + 1 : Nat) : Int) := by omega
      rw [ha3]
      omega

theorem fwdDiff_add (k : Nat) (f g : Int → Int) (a : Int) :
    fwdDiff k (fun x => f x + g x) a = fwdDiff k f a + fwdDiff k g a := by
  induction k generalizing a with
  | zero => rfl
  | succ m ih => simp only [fwdDiff, ih]; omega

theorem fwdDiff_const_mul (k : Nat) (c : Int) (f : Int → Int) (a : Int) :
    fwdDiff k (fun x => c * f x) a = c * fwdDiff k f a := by
  induction k generalizing a with
  | zero => rfl
  | succ m ih => simp only [fwdDiff, ih, Int.mul_sub]

theorem fwdDiff_shift_step (k : Nat) (f : Int → Int) (a : Int) :
    fwdDiff (k + 1) f a = fwdDiff k (fun x => f (x + 1) - f x) a := by
  induction k generalizing a with
  | zero => rfl
  | succ m ih =>
    change fwdDiff (m + 1) f (a + 1) - fwdDiff (m + 1) f a =
      fwdDiff m (fun x => f (x + 1) - f x) (a + 1) - fwdDiff m (fun x => f (x + 1) - f x) a
    rw [ih (a + 1), ih a]

def binomPolySum (n : Nat) (x : Int) : Nat → Int
  | 0 => binom n 0 * x ^ 0
  | j + 1 => binomPolySum n x j + binom n (j + 1) * x ^ (j + 1)

theorem int_binomial_plus_one (n : Nat) (x : Int) :
    (x + 1) ^ n = binomPolySum n x n := by
  induction n with
  | zero => simp [binomPolySum, binom]
  | succ m ihm =>
    rw [Int.pow_succ, ihm, Int.mul_add, Int.mul_one]
    have hrec : ∀ j, j ≤ m →
        binomPolySum (m + 1) x j =
          (if j = 0 then 0 else binomPolySum m x (j - 1) * x) + binomPolySum m x j := by
      intro j hj
      induction j with
      | zero => simp [binomPolySum, binom]
      | succ u ihu =>
        simp only [binomPolySum, ihu (by omega), Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
        cases u with
        | zero =>
          simp only [↓reduceIte, Int.zero_add, binomPolySum, binom, Int.pow_zero, Int.pow_succ]
          rw [Int.add_mul, Int.mul_assoc]
          omega
        | succ u' =>
          simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, binomPolySum, binom]
          have hp : x ^ (u' + 1 + 1) = x ^ (u' + 1) * x := Int.pow_succ x (u' + 1)
          rw [hp, Int.add_mul, Int.add_mul, Int.mul_assoc]
          omega
    have hm := hrec m (Nat.le_refl m)
    cases m with
    | zero =>
      simp only [binomPolySum, binom, Int.pow_zero, Int.pow_succ, Int.one_mul, Int.mul_one]
      omega
    | succ m' =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel] at hm
      change binomPolySum (m' + 1) x (m' + 1) * x + binomPolySum (m' + 1) x (m' + 1) =
        binomPolySum (m' + 1 + 1) x (m' + 1) + binom (m' + 1 + 1) (m' + 1 + 1) * x ^ (m' + 1 + 1)
      rw [hm]
      change (binomPolySum (m' + 1) x m' + binom (m' + 1) (m' + 1) * x ^ (m' + 1)) * x +
          binomPolySum (m' + 1) x (m' + 1) =
        binomPolySum (m' + 1) x m' * x + binomPolySum (m' + 1) x (m' + 1) +
          binom (m' + 1 + 1) (m' + 1 + 1) * x ^ (m' + 1 + 1)
      rw [binom_self, binom_self, Int.one_mul, Int.one_mul, Int.add_mul, Int.pow_succ x (m' + 1)]
      omega

theorem fwdDiff_pow_le (k : Nat) :
    ∀ r, r ≤ k → ∀ a : Int,
      fwdDiff k (fun x => x ^ r) a = if r = k then (fact k : Int) else 0 := by
  induction k with
  | zero =>
    intro r hr a
    have hr0 : r = 0 := by omega
    subst hr0
    simp [fwdDiff, fact]
  | succ m ih =>
    intro r hr a
    cases r with
    | zero =>
      simp only [Nat.zero_ne_add_one, ↓reduceIte]
      rw [fwdDiff_shift_step]
      have hz : (fun x : Int => (x + 1) ^ 0 - x ^ 0) = (fun _ => 0) := by
        funext x; simp
      rw [hz]
      have hf0 : ∀ n b, fwdDiff n (fun _ => 0) b = 0 := by
        intro n; induction n with
        | zero => intro _; rfl
        | succ q ihq => intro b; simp only [fwdDiff, ihq]; omega
      exact hf0 m a
    | succ r' =>
      rw [fwdDiff_shift_step]
      have hsub : (fun x : Int => (x + 1) ^ (r' + 1) - x ^ (r' + 1)) =
          (fun x : Int => binomPolySum (r' + 1) x r') := by
        funext x
        have h1 := int_binomial_plus_one (r' + 1) x
        simp only [binomPolySum, binom_self, Int.one_mul] at h1
        omega
      rw [hsub]
      have hsum : ∀ j, j ≤ r' →
          fwdDiff m (fun x => binomPolySum (r' + 1) x j) a =
            if j = m then binom (r' + 1) m * (fact m : Int) else 0 := by
        intro j hj
        induction j with
        | zero =>
          simp only [binomPolySum]
          rw [fwdDiff_const_mul, ih 0 (Nat.zero_le m) a]
          by_cases hm0 : 0 = m
          · subst hm0; simp
          · simp [hm0]
        | succ u ihu =>
          simp only [binomPolySum]
          rw [fwdDiff_add, ihu (by omega), fwdDiff_const_mul, ih (u + 1) (by omega) a]
          have hune : ¬ (u = m) := by omega
          simp only [hune, ↓reduceIte, Int.zero_add]
          by_cases hum : u + 1 = m
          · simp [hum]
          · simp [hum]
      rw [hsum r' (Nat.le_refl r')]
      by_cases hrm : r' = m
      · subst hrm
        simp only [↓reduceIte, binom_pred, fact]
        rw [Int.natCast_mul]
        simp
      · simp [hrm]

-- =========================================================================
-- 2. Non-Commutative Binomial Word Expansion in ANY `K`-Algebra `A`
-- =========================================================================

def boolWords : Nat → List (List Bool)
  | 0 => [[]]
  | d + 1 =>
    (boolWords d).map (fun w => w ++ [false]) ++ (boolWords d).map (fun w => w ++ [true])

def countTrue : List Bool → Nat
  | [] => 0
  | false :: ws => countTrue ws
  | true :: ws => 1 + countTrue ws

theorem countTrue_append (w1 w2 : List Bool) :
    countTrue (w1 ++ w2) = countTrue w1 + countTrue w2 := by
  induction w1 with
  | nil => simp [countTrue]
  | cons b ws ih => cases b <;> simp [countTrue, ih] <;> omega

def evalBoolWord {A : Type v} [NRing A] (u X : A) : List Bool → A
  | [] => 1
  | false :: ws => u * evalBoolWord u X ws
  | true :: ws => X * evalBoolWord u X ws

theorem evalBoolWord_append {A : Type v} [NRing A] (u X : A) (w1 w2 : List Bool) :
    evalBoolWord u X (w1 ++ w2) = evalBoolWord u X w1 * evalBoolWord u X w2 := by
  induction w1 with
  | nil => simp [evalBoolWord, NRing.one_mul]
  | cons b ws ih =>
    cases b <;> simp [evalBoolWord, ih, NRing.mul_assoc]

def listSum {A : Type v} [NRing A] : List A → A
  | [] => 0
  | x :: xs => x + listSum xs

theorem listSum_append {A : Type v} [NRing A] (l1 l2 : List A) :
    listSum (l1 ++ l2) = listSum l1 + listSum l2 := by
  induction l1 with
  | nil => simp [listSum, NRing.zero_add]
  | cons x xs ih => simp [listSum, ih, NRing.add_assoc]

theorem listSum_mul_right {A : Type v} [NRing A] (l : List A) (c : A) :
    listSum l * c = listSum (l.map (· * c)) := by
  induction l with
  | nil => simp [listSum]
  | cons x xs ih => simp [listSum, NRing.right_distrib, ih]

theorem listSum_map_add {α : Type w} {A : Type v} [NRing A]
    (l : List α) (f g : α → A) :
    listSum (l.map (fun x => f x + g x)) = listSum (l.map f) + listSum (l.map g) := by
  induction l with
  | nil => simp [listSum]
  | cons x xs ih =>
    simp only [List.map_cons, listSum, ih]
    let a := f x; let b := g x
    let c := listSum (xs.map f); let d := listSum (xs.map g)
    change (a + b) + (c + d) = (a + c) + (b + d)
    calc
      (a + b) + (c + d) = ((a + b) + c) + d := (NRing.add_assoc (a + b) c d).symm
      _ = (a + (b + c)) + d := by rw [NRing.add_assoc a b c]
      _ = (a + (c + b)) + d := by rw [NRing.add_comm b c]
      _ = ((a + c) + b) + d := by rw [← NRing.add_assoc a c b]
      _ = (a + c) + (b + d) := NRing.add_assoc (a + c) b d

theorem listSum_smul {K : Type u} {A : Type v} [CRing K] [KAlg K A]
    (c : K) (l : List A) :
    KAlg.act c (listSum l) = listSum (l.map (KAlg.act c)) := by
  induction l with
  | nil => exact KAlg.smul_zero c
  | cons x xs ih => simp only [listSum, List.map_cons, KAlg.smul_add, ih]

theorem listSum_map_congr {α : Type w} {A : Type v} [NRing A]
    (l : List α) {f g : α → A} (h : ∀ x ∈ l, f x = g x) :
    listSum (l.map f) = listSum (l.map g) := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, listSum]
    rw [h x (List.Mem.head xs), ih (fun y hy => h y (List.Mem.tail x hy))]

theorem listSum_map_zero {α : Type w} {A : Type v} [NRing A] (l : List α) :
    listSum (l.map (fun _ => (0 : A))) = 0 := by
  induction l with
  | nil => rfl
  | cons _ xs ih => simp [listSum, ih]

/-- Non-commutative expansion of `(u + a • X)^d` in ANY `K`-algebra `A` (NO `mul_comm`!). -/
theorem nc_binomial_expand {K : Type u} {A : Type v} [CRing K] [KAlg K A]
    (u X : A) (a : K) (d : Nat) :
    NRing.npow (u + KAlg.act a X) d =
      listSum ((boolWords d).map (fun w =>
        KAlg.act (NRing.npow a (countTrue w)) (evalBoolWord u X w))) := by
  induction d with
  | zero =>
    simp [boolWords, listSum, countTrue, evalBoolWord, KAlg.one_smul]
  | succ m ih =>
    rw [NRing.npow_succ, ih, NRing.left_distrib]
    rw [listSum_mul_right, listSum_mul_right]
    simp only [boolWords, List.map_append, listSum_append, List.map_map]
    congr 1
    · apply listSum_map_congr
      intro w _
      simp only [Function.comp_apply, countTrue_append, countTrue, Nat.add_zero,
        evalBoolWord_append, evalBoolWord, NRing.mul_one, KAlg.smul_mul_left]
    · apply listSum_map_congr
      intro w _
      simp only [Function.comp_apply, countTrue_append, countTrue,
        evalBoolWord_append, evalBoolWord, NRing.mul_one,
        KAlg.smul_mul_left, KAlg.smul_mul_right, ← KAlg.mul_smul,
        NRing.npow_succ, CRing.mul_comm]

theorem boolWords_countTrue_le (d : Nat) :
    ∀ w ∈ boolWords d, countTrue w ≤ d := by
  induction d with
  | zero =>
    intro w hw
    simp [boolWords] at hw
    subst hw; exact Nat.le_refl 0
  | succ m ih =>
    intro w hw
    simp only [boolWords, List.mem_append, List.mem_map] at hw
    rcases hw with ⟨w', hw', rfl⟩ | ⟨w', hw', rfl⟩
    · have := ih w' hw'; rw [countTrue_append]; simp [countTrue]; omega
    · have := ih w' hw'; rw [countTrue_append]; simp [countTrue]; omega

theorem listSum_boolWords_allTrue {K : Type u} {A : Type v} [CRing K] [KAlg K A]
    (d : Nat) (u X : A) (s : K) :
    listSum ((boolWords d).map (fun w =>
      if countTrue w = d then KAlg.act s (evalBoolWord u X w) else 0)) =
    KAlg.act s (NRing.npow X d) := by
  induction d with
  | zero =>
    simp [boolWords, listSum, countTrue, evalBoolWord]
  | succ m ih =>
    simp only [boolWords, List.map_append, listSum_append, List.map_map]
    have hleft : listSum ((boolWords m).map
        ((fun w => if countTrue w = m + 1 then KAlg.act s (evalBoolWord u X w) else 0) ∘
          fun w => w ++ [false])) = 0 := by
      rw [listSum_map_congr (boolWords m) (g := fun _ => 0)]
      · exact listSum_map_zero _
      · intro w hw
        simp only [Function.comp_apply]
        have hle := boolWords_countTrue_le m w hw
        have hne : ¬ (countTrue (w ++ [false]) = m + 1) := by
          rw [countTrue_append]; simp [countTrue]; omega
        simp [hne]
    rw [hleft, NRing.zero_add]
    have hright :
        listSum ((boolWords m).map
          ((fun w => if countTrue w = m + 1 then KAlg.act s (evalBoolWord u X w) else 0) ∘
            fun w => w ++ [true])) =
        listSum ((boolWords m).map (fun w =>
          if countTrue w = m then KAlg.act s (evalBoolWord u X w) else 0)) * X := by
      rw [listSum_mul_right, List.map_map]
      apply listSum_map_congr
      intro w _
      simp only [Function.comp_apply, countTrue_append, countTrue, evalBoolWord_append,
        evalBoolWord, NRing.mul_one]
      by_cases h : countTrue w = m
      · simp only [h, ↓reduceIte, KAlg.smul_mul_left]
      · have h1 : ¬ (countTrue w + 1 = m + 1) := by omega
        simp only [h, h1, ↓reduceIte, NRing.zero_mul]
    rw [hright, ih, KAlg.smul_mul_left, ← NRing.npow_succ]

-- =========================================================================
-- 3. Explicit 1-Work-Register Clean Passive NC Program `fdProg K k`
-- =========================================================================

def wordU : Nat → List (Fin 1)
  | 0 => []
  | k + 1 => (0 : Fin 1) :: wordU k

theorem evalWord_wordU {A : Type v} [NRing A] (k : Nat) (regs : Fin 1 → A) :
    NCPoly.evalWord (wordU k) regs = NRing.npow (regs 0) k := by
  induction k with
  | zero => rfl
  | succ m ih =>
    have hcomm : ∀ n (a : A), a * NRing.npow a n = NRing.npow a n * a := by
      intro n a
      induction n with
      | zero => simp [NRing.one_mul, NRing.mul_one]
      | succ q ihq => rw [NRing.npow_succ, ← NRing.mul_assoc, ihq]
    simp only [wordU, NCPoly.evalWord, ih, NRing.npow_succ]
    exact hcomm m (regs 0)

def polyCU {K : Type u} (c : K) (k : Nat) : NCPoly K 1 := [(c, wordU k)]

def fdPrefix (K : Type u) [CRing K] (k : Nat) : Nat → List (PassInstr K 1)
  | 0 => [PassInstr.output (polyCU (intCastK (fdWeight k 0)) k)]
  | j + 1 =>
    fdPrefix K k j ++
      [PassInstr.accessWork 0 1,
       PassInstr.output (polyCU (intCastK (fdWeight k (j + 1))) k)]

def fdProg (K : Type u) [CRing K] (k : Nat) : List (PassInstr K 1) :=
  fdPrefix K k k ++ [PassInstr.accessWork 0 (intCastK (-(k : Int)))]

theorem passAccessCount_append {K : Type u} {m : Nat} (p1 p2 : List (PassInstr K m)) :
    passAccessCount (p1 ++ p2) = passAccessCount p1 + passAccessCount p2 := by
  induction p1 with
  | nil => simp [passAccessCount]
  | cons ins rest ih =>
    cases ins <;> simp [passAccessCount, ih] <;> omega

theorem execPassProg_append {K : Type u} {A : Type v} [CRing K] [KAlg K A] {m : Nat}
    (p1 p2 : List (PassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) :
    execPassProg (p1 ++ p2) X R0 O0 =
      let st1 := execPassProg p1 X R0 O0
      execPassProg p2 X st1.1 st1.2 := by
  induction p1 generalizing R0 O0 with
  | nil => rfl
  | cons ins rest ih =>
    simp only [List.cons_append, execPassProg]
    exact ih _ _

theorem fdPrefix_accessCount (K : Type u) [CRing K] (k j : Nat) :
    passAccessCount (fdPrefix K k j) = j := by
  induction j with
  | zero => rfl
  | succ m ih =>
    simp only [fdPrefix, passAccessCount_append, ih, passAccessCount]

/-- Exact access count of `fdProg K k` is `k + 1`. -/
theorem fdProg_accessCount (K : Type u) [CRing K] (k : Nat) :
    passAccessCount (fdProg K k) = k + 1 := by
  simp only [fdProg, passAccessCount_append, fdPrefix_accessCount, passAccessCount]

def fdAccum (K : Type u) {A : Type v} [CRing K] [KAlg K A]
    (k : Nat) (u X : A) : Nat → A
  | 0 => KAlg.act (intCastK (K := K) (fdWeight k 0)) (NRing.npow u k)
  | j + 1 =>
    fdAccum K k u X j +
      KAlg.act (intCastK (K := K) (fdWeight k (j + 1)))
        (NRing.npow (u + KAlg.act (natCastK (K := K) (j + 1)) X) k)

theorem exec_fdPrefix (K : Type u) {A : Type v} [CRing K] [KAlg K A]
    (k j : Nat) (X : A) (R0 : Fin 1 → A) (O0 : A) :
    execPassProg (fdPrefix K k j) X R0 O0 =
      (upd R0 0 (R0 0 + KAlg.act (natCastK (K := K) j) X), O0 + fdAccum K k (R0 0) X j) := by
  induction j with
  | zero =>
    simp only [fdPrefix, execPassProg, execPassInstr, polyCU, NCPoly.evalPoly,
      evalWord_wordU, NRing.add_zero, fdAccum, natCastK, KAlg.zero_smul]
    congr 1
    funext i
    have hi : i = 0 := Fin.ext (by omega)
    subst hi
    simp [upd_same]
  | succ m ih =>
    simp only [fdPrefix, execPassProg_append, ih, execPassProg, execPassInstr,
      polyCU, NCPoly.evalPoly, evalWord_wordU, NRing.add_zero, fdAccum]
    have hreg : upd (upd R0 0 (R0 0 + KAlg.act (natCastK (K := K) m) X)) 0
        ((upd R0 0 (R0 0 + KAlg.act (natCastK (K := K) m) X)) 0 + KAlg.act (1 : K) X) =
        upd R0 0 (R0 0 + KAlg.act (natCastK (K := K) (m + 1)) X) := by
      funext i
      have hi : i = 0 := Fin.ext (by omega)
      subst hi
      simp only [upd_same, natCastK, KAlg.add_smul, NRing.add_assoc]
    rw [hreg, upd_same, NRing.add_assoc]

theorem fdAccum_eq_wordSum (K : Type u) {A : Type v} [CRing K] [KAlg K A]
    (k : Nat) (u X : A) (j : Nat) :
    fdAccum K k u X j =
      listSum ((boolWords k).map (fun w =>
        KAlg.act (intCastK (K := K) (fdSumGo k (fun x => x ^ (countTrue w)) 0 j))
          (evalBoolWord u X w))) := by
  induction j with
  | zero =>
    simp only [fdAccum, fdSumGo]
    have hu : u = u + KAlg.act (intCastK (K := K) 0) X := by
      rw [intCastK_zero]
      dsimp only [KAlg.act]
      rw [KAlg.zero_smul, NRing.add_zero]
    have hexp := nc_binomial_expand (K := K) u X (intCastK (K := K) 0) k
    rw [← hu] at hexp
    rw [hexp, listSum_smul, List.map_map]
    apply listSum_map_congr
    intro w _
    simp only [Function.comp_apply, ← KAlg.mul_smul, ← intCastK_npow, ← intCastK_mul]
  | succ m ih =>
    simp only [fdAccum, ih, fdSumGo]
    have hcast : (natCastK (K := K) (m + 1)) = intCastK (K := K) ((m + 1 : Nat) : Int) := rfl
    rw [hcast, nc_binomial_expand (K := K) u X (intCastK (K := K) ((m + 1 : Nat) : Int)) k,
      listSum_smul, List.map_map, ← listSum_map_add]
    apply listSum_map_congr
    intro w _
    simp only [Function.comp_apply, ← KAlg.mul_smul, ← KAlg.add_smul,
      ← intCastK_npow, ← intCastK_mul, ← intCastK_add, Int.zero_add]

/-- **MATCHING UPPER BOUND (Non-Commutative Finite Differences, ALL `k : Nat`).**
    For EVERY commutative base ring `K`, EVERY associative (non-commutative!) `K`-algebra `A`
    (`NO mul_comm`!), and EVERY `k : Nat`, the 1-work-register passive NC program `fdProg K k`
    uses `k + 1` input accesses, cleanly restores its work register `R0`, and adds
    `(k! : K) • X^k` to the passive output register `O0`. -/
theorem fdProg_correct {K : Type u} {A : Type v} [CRing K] [KAlg K A]
    (k : Nat) (X : A) (R0 : Fin 1 → A) (O0 : A) :
    (execPassProg (fdProg K k) X R0 O0).1 = R0 ∧
    (execPassProg (fdProg K k) X R0 O0).2 =
      O0 + KAlg.act (natCastK (K := K) (fact k)) (NRing.npow X k) := by
  simp only [fdProg, execPassProg_append, exec_fdPrefix, execPassProg, execPassInstr]
  constructor
  · funext i
    have hi : i = 0 := Fin.ext (by omega)
    subst hi
    simp only [upd_same, NRing.add_assoc, ← KAlg.add_smul]
    have hneg : (natCastK (K := K) k) + intCastK (K := K) (-(k : Int)) = 0 := by
      have h1 : (natCastK (K := K) k) = intCastK (K := K) (k : Int) := rfl
      rw [h1, intCastK_neg, CRing.add_neg]
    rw [hneg, KAlg.zero_smul, NRing.add_zero]
  · rw [fdAccum_eq_wordSum K k (R0 0) X k]
    have hcongr :
        listSum ((boolWords k).map (fun w =>
          KAlg.act (intCastK (K := K) (fdSumGo k (fun x => x ^ (countTrue w)) 0 k))
            (evalBoolWord (R0 0) X w))) =
        listSum ((boolWords k).map (fun w =>
          if countTrue w = k then KAlg.act (natCastK (K := K) (fact k)) (evalBoolWord (R0 0) X w) else 0)) := by
      apply listSum_map_congr
      intro w hw
      have hle := boolWords_countTrue_le k w hw
      have hfd : fdSumGo k (fun x => x ^ (countTrue w)) 0 k =
          if countTrue w = k then (fact k : Int) else 0 := by
        change fdSumFin k (fun x => x ^ (countTrue w)) 0 = _
        rw [← fwdDiff_eq_fdSumFin]
        exact fwdDiff_pow_le k (countTrue w) hle 0
      rw [hfd]
      split
      · rfl
      · rw [intCastK_zero]
        exact KAlg.zero_smul _
    rw [hcongr, listSum_boolWords_allTrue k (R0 0) X (natCastK (K := K) (fact k))]

end FiniteDiff
end CatalyticN12
