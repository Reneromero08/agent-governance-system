/-
  CatOS v4.34: Pure Zero-Mathlib Lean 4.37.1 All-m Analytical Proofs for
  GL_m(F_2) Derangements, Pairwise Anti-Correlation Decay, and the Exponential
  2-Body Multi-Synergy Barrier:

    1. Euler's Finite q-Binomial Identity at q = 1/2 (for ALL m : Nat):
         p_m = sum_{k=0}^m (-1)^k * prod_{i=0}^{k-1} (1 - 2^{-(m-i)}) / P_k
    2. Exact Derangement Difference Alternating Series (for ALL m : Nat):
         p_m - d_m = sum_{k=1}^m (-1)^(k-1) * a(m, k)
    3. Universal Term Monotonicity (for ALL m >= 2, 1 <= k < m):
         0 <= a(m, k + 1) <= a(m, k)
    4. Universal All-m Anti-Correlation Sign & Exponential Decay (for ALL m >= 3):
         0 < 2 / (3 * 4^m) <= p_m - d_m <= 1 / (3 * 2^m) + 2 / (3 * 4^m)
         and 0 < |Cov_m(m)| = 4 * p_m * (p_m - d_m) < 1 / 2^(m + 1) for ALL m >= 3!
    5. Universal All-m Pairwise Floor (for ALL m >= 3):
         R_m(m) = 1 - 4 * p_m * (1 - d_m) >= 1 / 16 > 0  (proving h*(m) >= 3 -> t_even*(m) >= 6)
    6. Universal Exponential 2-Body Synergy Barrier (for ALL m >= 3):
         For EVERY h with 9 * (h * (h - 1) / 2) <= 2^(m + 1) (i.e. h <= (2/3) * 2^(m/2)),
           mu_m^2 - (h * (h - 1) / 2) * |Cov_m(m)| > 0.
         Hence NO sub-exponential (or polynomial O(m^2)) determinant-cancellation witness
         can work by pairwise anti-correlation alone; k >= 3 multi-body synergy is forced!

  Zero Mathlib, zero sorry, zero native_decide, zero bv_decide, pure 7-bit ASCII.
-/

namespace CatOSv434AnalyticalHStar

/- =========================================================================
   0. LIGHTWEIGHT EXACT RATIONAL ARITHMETIC Q OVER Int (ZERO MATHLIB)
   ========================================================================= -/

structure Q where
  num : Int
  den : Int
  hpos : (0 : Int) < den

def qOfNat (n : Nat) : Q := { num := (n : Int), den := 1, hpos := by decide }
def qFrac (n d : Int) (h : 0 < d) : Q := { num := n, den := d, hpos := h }

def qEq (a b : Q) : Prop := a.num * b.den = b.num * a.den
def qLe (a b : Q) : Prop := a.num * b.den <= b.num * a.den
def qLt (a b : Q) : Prop := a.num * b.den < b.num * a.den

def qAdd (a b : Q) : Q :=
  { num := a.num * b.den + b.num * a.den
    den := a.den * b.den
    hpos := Int.mul_pos a.hpos b.hpos }

def qNeg (a : Q) : Q := { num := -a.num, den := a.den, hpos := a.hpos }
def qSub (a b : Q) : Q := qAdd a (qNeg b)

def qMul (a b : Q) : Q :=
  { num := a.num * b.num
    den := a.den * b.den
    hpos := Int.mul_pos a.hpos b.hpos }

theorem qEq_refl (a : Q) : qEq a a := rfl
theorem qEq_symm {a b : Q} (h : qEq a b) : qEq b a := h.symm
theorem qLe_refl (a : Q) : qLe a a := Int.le_refl _
theorem qLe_of_eq {a b : Q} (h : qEq a b) : qLe a b := by simp only [qLe, qEq] at *; omega
theorem qLe_of_lt {a b : Q} (h : qLt a b) : qLe a b := by simp only [qLe, qLt] at *; omega

theorem qEq_trans {a b c : Q} (h1 : qEq a b) (h2 : qEq b c) : qEq a c := by
  simp only [qEq] at *
  have hbp := b.hpos
  have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by grind
  exact Int.eq_of_mul_eq_mul_right (by omega) hmul

theorem qLe_trans {a b c : Q} (h1 : qLe a b) (h2 : qLe b c) : qLe a c := by
  simp only [qLe] at *
  have hap := a.hpos; have hbp := b.hpos; have hcp := c.hpos
  have m1 := Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hcp)
  have m2 := Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt hap)
  have m3 : (a.num * c.den) * b.den <= (c.num * a.den) * b.den := by grind
  exact Int.le_of_mul_le_mul_right m3 hbp

theorem qLt_of_lt_of_le {a b c : Q} (h1 : qLt a b) (h2 : qLe b c) : qLt a c := by
  simp only [qLt, qLe] at *
  have hap := a.hpos; have hbp := b.hpos; have hcp := c.hpos
  have m1 := Int.mul_lt_mul_of_pos_right h1 hcp
  have m2 := Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt hap)
  have m3 : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by grind
  exact Int.lt_of_mul_lt_mul_right m3 (Int.le_of_lt hbp)

theorem qLt_of_le_of_lt {a b c : Q} (h1 : qLe a b) (h2 : qLt b c) : qLt a c := by
  simp only [qLt, qLe] at *
  have hap := a.hpos; have hbp := b.hpos; have hcp := c.hpos
  have m1 := Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hcp)
  have m2 := Int.mul_lt_mul_of_pos_right h2 hap
  have m3 : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by grind
  exact Int.lt_of_mul_lt_mul_right m3 (Int.le_of_lt hbp)

theorem qAdd_le_add {a1 a2 b1 b2 : Q} (ha : qLe a1 a2) (hb : qLe b1 b2) :
    qLe (qAdd a1 b1) (qAdd a2 b2) := by
  simp only [qLe, qAdd] at *
  have h1 := Int.mul_le_mul_of_nonneg_right ha (Int.mul_nonneg (Int.le_of_lt b1.hpos) (Int.le_of_lt b2.hpos))
  have h2 := Int.mul_le_mul_of_nonneg_right hb (Int.mul_nonneg (Int.le_of_lt a1.hpos) (Int.le_of_lt a2.hpos))
  grind

theorem qEq_add {a1 a2 b1 b2 : Q} (ha : qEq a1 a2) (hb : qEq b1 b2) :
    qEq (qAdd a1 b1) (qAdd a2 b2) := by
  simp only [qEq, qAdd] at *; grind

theorem qEq_neg {a b : Q} (h : qEq a b) : qEq (qNeg a) (qNeg b) := by
  simp only [qEq, qNeg] at *; grind

theorem qEq_sub {a1 a2 b1 b2 : Q} (ha : qEq a1 a2) (hb : qEq b1 b2) :
    qEq (qSub a1 b1) (qSub a2 b2) :=
  qEq_add ha (qEq_neg hb)

theorem qEq_mul {a1 a2 b1 b2 : Q} (ha : qEq a1 a2) (hb : qEq b1 b2) :
    qEq (qMul a1 b1) (qMul a2 b2) := by
  simp only [qEq, qMul] at *; grind

theorem qSub_le_sub {a1 a2 b1 b2 : Q} (ha : qLe a1 a2) (hb : qLe b2 b1) :
    qLe (qSub a1 b1) (qSub a2 b2) := by
  apply qAdd_le_add ha
  simp only [qLe, qNeg] at *; grind

theorem qMul_le_mul_nonneg {a1 a2 b1 b2 : Q}
    (ha0 : qLe (qOfNat 0) a1) (hb0 : qLe (qOfNat 0) b1)
    (ha : qLe a1 a2) (hb : qLe b1 b2) :
    qLe (qMul a1 b1) (qMul a2 b2) := by
  simp only [qLe, qMul, qOfNat] at *
  have ha1n : 0 <= a1.num := by omega
  have hb1n : 0 <= b1.num := by omega
  have ha2n : 0 <= a2.num := by
    have h := Int.le_trans (Int.mul_nonneg ha1n (Int.le_of_lt a2.hpos)) ha
    have hlt := a1.hpos
    exact Int.le_of_mul_le_mul_right (by grind : 0 * a1.den <= a2.num * a1.den) hlt
  have s1 := Int.mul_le_mul_of_nonneg_right ha (Int.mul_nonneg hb1n (Int.le_of_lt b2.hpos))
  have s2 := Int.mul_le_mul_of_nonneg_left hb (Int.mul_nonneg ha2n (Int.le_of_lt a1.hpos))
  grind

theorem qSub_sub_cancel_eq (a b c d : Q) :
    qEq (qSub (qSub a b) (qSub c d)) (qSub (qSub a c) (qSub b d)) := by
  simp only [qEq, qSub, qAdd, qNeg]; grind

theorem qAdd_sub_cancel_eq (a b c d : Q) :
    qEq (qAdd (qSub a b) (qSub c d)) (qSub (qAdd a c) (qAdd b d)) := by
  simp only [qEq, qAdd, qSub, qNeg]; grind

theorem qMul_sub_distrib (c a b : Q) :
    qEq (qMul c (qSub a b)) (qSub (qMul c a) (qMul c b)) := by
  simp only [qEq, qMul, qSub, qAdd, qNeg]; grind

/- =========================================================================
   1. GENERIC ALTERNATING-SUM ALGEBRA & SANDWICH FOR NON-INCREASING LISTS
   ========================================================================= -/

def altSum : List Q -> Q
  | [] => qOfNat 0
  | x :: xs => qSub x (altSum xs)

theorem altSum_congr : forall (xs ys : List Q),
    xs.length = ys.length ->
    (forall (i : Nat) (h1 : i < xs.length) (h2 : i < ys.length), qEq (xs[i]'h1) (ys[i]'h2)) ->
    qEq (altSum xs) (altSum ys) := by
  intro xs
  induction xs with
  | nil =>
    intro ys hlen _
    cases ys with
    | nil => exact qEq_refl _
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    intro ys hlen heq
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      simp only [altSum]
      have h0 : qEq x y := heq 0 (by simp) (by simp)
      have htl : qEq (altSum xs) (altSum ys) :=
        ih ys (by simp at hlen; omega) (fun i h1 h2 => heq (i + 1) (by simp; omega) (by simp; omega))
      exact qEq_sub h0 htl

theorem altSum_sub_zip : forall (xs ys : List Q),
    xs.length = ys.length ->
    qEq (qSub (altSum xs) (altSum ys)) (altSum (List.zipWith qSub xs ys)) := by
  intro xs
  induction xs with
  | nil =>
    intro ys hlen
    cases ys with
    | nil => simp only [altSum, qSub, qAdd, qNeg, qOfNat, qEq]; decide
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    intro ys hlen
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      simp only [altSum, List.zipWith_cons_cons]
      have hih := ih ys (by simp at hlen; omega)
      exact qEq_trans (qSub_sub_cancel_eq x (altSum xs) y (altSum ys)) (qEq_sub (qEq_refl _) hih)

theorem altSum_add_zip : forall (xs ys : List Q),
    xs.length = ys.length ->
    qEq (qAdd (altSum xs) (altSum ys)) (altSum (List.zipWith qAdd xs ys)) := by
  intro xs
  induction xs with
  | nil =>
    intro ys hlen
    cases ys with
    | nil => simp only [altSum, qAdd, qOfNat, qEq]; decide
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    intro ys hlen
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      simp only [altSum, List.zipWith_cons_cons]
      have hih := ih ys (by simp at hlen; omega)
      exact qEq_trans (qAdd_sub_cancel_eq x (altSum xs) y (altSum ys)) (qEq_sub (qEq_refl _) hih)

theorem altSum_scale (c : Q) : forall (xs : List Q),
    qEq (qMul c (altSum xs)) (altSum (xs.map (qMul c))) := by
  intro xs
  induction xs with
  | nil => simp only [altSum, qMul, qOfNat, qEq, List.map_nil]; grind
  | cons x xs ih =>
    simp only [altSum, List.map_cons]
    exact qEq_trans (qMul_sub_distrib c x (altSum xs)) (qEq_sub (qEq_refl _) ih)

theorem altSum_append_zero : forall (xs : List Q),
    qEq (altSum (xs ++ [qOfNat 0])) (altSum xs) := by
  intro xs
  induction xs with
  | nil => simp only [List.nil_append, altSum, qSub, qAdd, qNeg, qOfNat, qEq]; decide
  | cons x xs ih =>
    simp only [List.cons_append, altSum]
    exact qEq_sub (qEq_refl x) ih

theorem altSum_cons_zero (xs : List Q) :
    qEq (altSum (qOfNat 0 :: xs)) (qNeg (altSum xs)) := by
  simp only [altSum, qSub, qAdd, qNeg, qOfNat, qEq]; grind

inductive NonIncNonNeg : List Q -> Prop
  | nil : NonIncNonNeg []
  | single (x : Q) (hx : qLe (qOfNat 0) x) : NonIncNonNeg [x]
  | cons (x y : Q) (ys : List Q) (hxy : qLe y x) (hrest : NonIncNonNeg (y :: ys)) :
      NonIncNonNeg (x :: y :: ys)

theorem altSum_nonneg_and_le_head :
    forall (xs : List Q), NonIncNonNeg xs ->
      qLe (qOfNat 0) (altSum xs) /\
      (match xs with | [] => True | x :: _ => qLe (altSum xs) x) := by
  intro xs h
  induction h with
  | nil => exact And.intro (qLe_refl _) True.intro
  | single x hx =>
    refine And.intro ?_ ?_
    . simp only [altSum, qSub, qAdd, qNeg, qOfNat, qLe] at *; grind
    . simp only [altSum, qSub, qAdd, qNeg, qOfNat, qLe] at *; grind
  | cons x y ys hxy hrest ih =>
    have h0_sub := ih.1
    have hsub_le_x := qLe_trans ih.2 hxy
    change qLe (qOfNat 0) (qSub x (altSum (y :: ys))) /\ qLe (qSub x (altSum (y :: ys))) x
    generalize altSum (y :: ys) = s at h0_sub hsub_le_x |-
    refine And.intro ?_ ?_
    . simp only [qSub, qAdd, qNeg, qOfNat, qLe] at hsub_le_x |-
      rw [Int.neg_mul]; omega
    . simp only [qSub, qAdd, qNeg, qOfNat, qLe] at h0_sub |-
      have h0n : 0 <= s.num := by omega
      have hmul : 0 <= s.num * x.den * x.den := Int.mul_nonneg (Int.mul_nonneg h0n (Int.le_of_lt x.hpos)) (Int.le_of_lt x.hpos)
      have heq : x.num * s.den * x.den = x.num * (x.den * s.den) := by grind
      rw [Int.add_mul, Int.neg_mul, Int.neg_mul, heq]
      omega

theorem altSum_ge_first_two (x y : Q) (ys : List Q) (h : NonIncNonNeg (x :: y :: ys)) :
    qLe (qSub x y) (altSum (x :: y :: ys)) := by
  cases h with
  | cons _ _ _ _ hrest =>
    exact qSub_le_sub (qLe_refl x) (altSum_nonneg_and_le_head (y :: ys) hrest).2

theorem altSum_le_first_three (x y z : Q) (zs : List Q) (h : NonIncNonNeg (x :: y :: z :: zs)) :
    qLe (altSum (x :: y :: z :: zs)) (qAdd (qSub x y) z) := by
  cases h with
  | cons _ _ _ _ hrest1 =>
    have h1 : qLe (qSub x (altSum (y :: z :: zs))) (qSub x (qSub y z)) :=
      qSub_le_sub (qLe_refl x) (altSum_ge_first_two y z zs hrest1)
    have h2 : qLe (qSub x (qSub y z)) (qAdd (qSub x y) z) := by
      simp only [qSub, qAdd, qNeg, qLe]; grind
    exact qLe_trans h1 h2

/- =========================================================================
   2. EXACT GL_m(F_2) PROBABILITY p_m, DERANGEMENT RATIO d_m, AND EULER IDENTITY
   ========================================================================= -/

theorem pow2PosI (n : Nat) : (0 : Int) < ((2 ^ n : Nat) : Int) := by
  have h : 0 < 2 ^ n := Nat.pow_pos (by decide); omega

theorem twoPowMinusOnePosI (n : Nat) (hn : 1 <= n) : (0 : Int) < ((2 ^ n : Nat) : Int) - 1 := by
  cases n with
  | zero => omega
  | succ k =>
    have h : 0 < 2 ^ k := Nat.pow_pos (by decide)
    have h2 : 2 ^ (k + 1) = 2 ^ k * 2 := Nat.pow_succ 2 k
    omega

def P_int : Nat -> Int
  | 0 => 1
  | k + 1 => P_int k * (((2 ^ (k + 1) : Nat) : Int) - 1)

theorem P_int_pos (k : Nat) : (0 : Int) < P_int k := by
  induction k with
  | zero => decide
  | succ n ih => exact Int.mul_pos ih (twoPowMinusOnePosI (n + 1) (by omega))

def invP (k : Nat) : Q := qFrac 1 (P_int k) (P_int_pos k)
def oneMinusInvPow2 (n : Nat) : Q := qFrac (((2 ^ n : Nat) : Int) - 1) ((2 ^ n : Nat) : Int) (pow2PosI n)
def invPow2 (n : Nat) : Q := qFrac 1 ((2 ^ n : Nat) : Int) (pow2PosI n)

def pQ : Nat -> Q
  | 0 => qOfNat 1
  | m + 1 => qMul (pQ m) (oneMinusInvPow2 (m + 1))

def dQ (m : Nat) : Q := altSum ((List.range (m + 1)).map invP)

def fallProdQ (m : Nat) : Nat -> Q
  | 0 => qOfNat 1
  | k + 1 => qMul (fallProdQ m k) (oneMinusInvPow2 (m - k))

def eTermQ (m k : Nat) : Q := qMul (fallProdQ m k) (invP k)
def diffTermQ (m k : Nat) : Q := qMul (qSub (qOfNat 1) (fallProdQ m k)) (invP k)

theorem fallProdQ_shift (m k : Nat) :
    qEq (fallProdQ (m + 1) (k + 1)) (qMul (oneMinusInvPow2 (m + 1)) (fallProdQ m k)) := by
  induction k with
  | zero =>
    simp only [fallProdQ, Nat.sub_zero, oneMinusInvPow2, qMul, qOfNat, qFrac, qEq]; grind
  | succ j ih =>
    have hsub : m + 1 - (j + 1) = m - j := by omega
    simp only [fallProdQ, hsub]
    have h1 := qEq_mul ih (qEq_refl (oneMinusInvPow2 (m - j)))
    have hassoc : qEq (qMul (qMul (oneMinusInvPow2 (m + 1)) (fallProdQ m j)) (oneMinusInvPow2 (m - j)))
                      (qMul (oneMinusInvPow2 (m + 1)) (qMul (fallProdQ m j) (oneMinusInvPow2 (m - j)))) := by
      simp only [qEq, qMul]; grind
    exact qEq_trans h1 hassoc

theorem eTermQ_qPascal (m k : Nat) (hk : k < m) :
    qEq (eTermQ (m + 1) (k + 1))
        (qAdd (eTermQ m (k + 1)) (qMul (invPow2 (m + 1)) (eTermQ m k))) := by
  have hsh := fallProdQ_shift m k
  have h1 : qEq (eTermQ (m + 1) (k + 1))
                (qMul (qMul (oneMinusInvPow2 (m + 1)) (fallProdQ m k)) (invP (k + 1))) :=
    qEq_mul hsh (qEq_refl _)
  have hpow : ((2 ^ (m + 1) : Nat) : Int) = ((2 ^ (m - k) : Nat) : Int) * ((2 ^ (k + 1) : Nat) : Int) := by
    have hn : 2 ^ (m + 1) = 2 ^ (m - k) * 2 ^ (k + 1) := by rw [<- Nat.pow_add]; congr 1; omega
    rw [hn]; exact Int.natCast_mul _ _
  have hcore :
      qEq (qMul (qMul (oneMinusInvPow2 (m + 1)) (fallProdQ m k)) (invP (k + 1)))
          (qAdd (eTermQ m (k + 1)) (qMul (invPow2 (m + 1)) (eTermQ m k))) := by
    simp only [eTermQ, fallProdQ, oneMinusInvPow2, invPow2, invP, P_int, qMul, qAdd, qFrac, qEq]
    rw [hpow]
    grind
  exact qEq_trans h1 hcore

theorem eTermQ_top (m : Nat) :
    qEq (eTermQ (m + 1) (m + 1)) (qMul (invPow2 (m + 1)) (eTermQ m m)) := by
  have hsh := fallProdQ_shift m m
  have h1 : qEq (eTermQ (m + 1) (m + 1))
                (qMul (qMul (oneMinusInvPow2 (m + 1)) (fallProdQ m m)) (invP (m + 1))) :=
    qEq_mul hsh (qEq_refl _)
  have h2 : qEq (qMul (qMul (oneMinusInvPow2 (m + 1)) (fallProdQ m m)) (invP (m + 1)))
                (qMul (invPow2 (m + 1)) (eTermQ m m)) := by
    simp only [eTermQ, oneMinusInvPow2, invPow2, invP, P_int, qMul, qFrac, qEq]; grind
  exact qEq_trans h1 h2

theorem qMul_one_minus_invPow2 (n : Nat) (a : Q) :
    qEq (qMul a (oneMinusInvPow2 n)) (qSub a (qMul (invPow2 n) a)) := by
  simp only [oneMinusInvPow2, invPow2, qMul, qSub, qAdd, qNeg, qFrac, qEq]; grind

def eList (m : Nat) : List Q := (List.range (m + 1)).map (eTermQ m)

-- THEOREM 1: EULER'S FINITE q-BINOMIAL IDENTITY AT q = 1/2 (FOR ALL m : Nat)
theorem euler_finite_q_binomial_identity (m : Nat) :
    qEq (pQ m) (altSum (eList m)) := by
  induction m with
  | zero =>
    simp only [pQ, eList, List.range, List.range.loop, List.map, altSum,
               eTermQ, fallProdQ, invP, P_int, qMul, qSub, qAdd, qNeg, qOfNat, qFrac, qEq]
    decide
  | succ n ih =>
    simp only [pQ]
    have hstep1 := qEq_mul ih (qEq_refl (oneMinusInvPow2 (n + 1)))
    have hstep2 := qMul_one_minus_invPow2 (n + 1) (altSum (eList n))
    have hsc := altSum_scale (invPow2 (n + 1)) (eList n)
    have hstep3 : qEq (qSub (altSum (eList n)) (qMul (invPow2 (n + 1)) (altSum (eList n))))
                      (qAdd (altSum (eList n ++ [qOfNat 0]))
                            (altSum (qOfNat 0 :: (eList n).map (qMul (invPow2 (n + 1)))))) := by
      have ha := qEq_symm (altSum_append_zero (eList n))
      have hb := qEq_trans (qEq_neg hsc) (qEq_symm (altSum_cons_zero ((eList n).map (qMul (invPow2 (n + 1))))))
      exact qEq_add ha hb
    have hlen : (eList n ++ [qOfNat 0]).length =
                (qOfNat 0 :: (eList n).map (qMul (invPow2 (n + 1)))).length := by simp [eList]
    have hzip := altSum_add_zip (eList n ++ [qOfNat 0])
                                (qOfNat 0 :: (eList n).map (qMul (invPow2 (n + 1)))) hlen
    have hcongr :
        qEq (altSum (List.zipWith qAdd (eList n ++ [qOfNat 0])
                                       (qOfNat 0 :: (eList n).map (qMul (invPow2 (n + 1))))))
            (altSum (eList (n + 1))) := by
      apply altSum_congr
      . simp [eList]
      . intro i h1 h2
        have hi : i < n + 2 := by simp [eList] at h2; omega
        simp only [List.getElem_zipWith]
        cases i with
        | zero =>
          have h0lt : 0 < (eList n).length := by simp [eList]
          rw [List.getElem_append_left h0lt]
          simp only [List.getElem_cons_zero, eList, List.getElem_map, List.getElem_range]
          simp only [eTermQ, fallProdQ, invP, P_int, qAdd, qMul, qOfNat, qFrac, qEq]; decide
        | succ k =>
          simp only [List.getElem_cons_succ, List.getElem_map]
          by_cases hkn : k < n
          . have hlt : k + 1 < (eList n).length := by simp [eList]; omega
            rw [List.getElem_append_left hlt]
            simp only [eList, List.getElem_map, List.getElem_range]
            exact qEq_symm (eTermQ_qPascal n k hkn)
          . have hkeq : k = n := by omega
            have hge : (eList n).length <= k + 1 := by simp [eList]; omega
            rw [List.getElem_append_right hge]
            simp only [eList, List.length_map, List.length_range, hkeq, Nat.sub_self,
                       List.getElem_cons_zero, List.getElem_map, List.getElem_range]
            have hadd0 : qEq (qAdd (qOfNat 0) (qMul (invPow2 (n + 1)) (eTermQ n n)))
                             (qMul (invPow2 (n + 1)) (eTermQ n n)) := by
              simp only [qAdd, qOfNat, qEq]; grind
            exact qEq_trans hadd0 (qEq_symm (eTermQ_top n))
    exact qEq_trans hstep1 (qEq_trans hstep2 (qEq_trans hstep3 (qEq_trans hzip hcongr)))

-- THEOREM 2: EXACT DERANGEMENT DIFFERENCE SERIES p_m - d_m = altSum (diffList m) (FOR ALL m)
def diffList (m : Nat) : List Q := (List.range m).map (fun i => diffTermQ m (i + 1))

theorem pm_sub_dm_eq_diffList (m : Nat) :
    qEq (qSub (pQ m) (dQ m)) (altSum (diffList m)) := by
  have he := euler_finite_q_binomial_identity m
  have h1 := qEq_sub he (qEq_refl (dQ m))
  have hlen : (eList m).length = ((List.range (m + 1)).map invP).length := by simp [eList]
  have h2 := altSum_sub_zip (eList m) ((List.range (m + 1)).map invP) hlen
  have hneg_map : forall (xs : List Q), qEq (altSum (xs.map qNeg)) (qNeg (altSum xs)) := by
    intro xs
    induction xs with
    | nil => simp only [List.map_nil, altSum, qNeg, qOfNat, qEq]; decide
    | cons x xs ih =>
      simp only [List.map_cons, altSum]
      have hsub := qEq_sub (qEq_refl (qNeg x)) ih
      have halg : qEq (qSub (qNeg x) (qNeg (altSum xs))) (qNeg (qSub x (altSum xs))) := by
        simp only [qSub, qAdd, qNeg, qEq]; grind
      exact qEq_trans hsub halg
  have h0neg : qEq (altSum (qOfNat 0 :: (diffList m).map qNeg)) (altSum (diffList m)) := by
    have ha := altSum_cons_zero ((diffList m).map qNeg)
    have hb := qEq_neg (hneg_map (diffList m))
    have hc : qEq (qNeg (qNeg (altSum (diffList m)))) (altSum (diffList m)) := by
      simp only [qNeg, qEq]; grind
    exact qEq_trans ha (qEq_trans hb hc)
  have hcongr :
      qEq (altSum (List.zipWith qSub (eList m) ((List.range (m + 1)).map invP)))
          (altSum (qOfNat 0 :: (diffList m).map qNeg)) := by
    apply altSum_congr
    . simp [eList, diffList]
    . intro i h1' _
      have hi : i < m + 1 := by simp [eList] at h1'; omega
      simp only [List.getElem_zipWith, eList, List.getElem_map, List.getElem_range]
      cases i with
      | zero =>
        simp only [List.getElem_cons_zero]
        simp only [eTermQ, fallProdQ, invP, P_int, qSub, qAdd, qNeg, qMul, qOfNat, qFrac, qEq]; decide
      | succ k =>
        simp only [List.getElem_cons_succ, diffList, List.getElem_map, List.getElem_range]
        simp only [eTermQ, diffTermQ, qSub, qAdd, qNeg, qMul, qOfNat, qEq]; grind
  exact qEq_trans h1 (qEq_trans h2 (qEq_trans hcongr h0neg))

/- =========================================================================
   3. UNIVERSAL TERM MONOTONICITY & SANDWICH BOUNDS (ALL m >= 3)
   ========================================================================= -/

theorem fallProdQ_bounds (m k : Nat) (hk : k <= m) :
    qLe (qOfNat 0) (fallProdQ m k) /\ qLe (fallProdQ m k) (qOfNat 1) := by
  induction k with
  | zero => exact And.intro (by simp only [qLe, qOfNat, fallProdQ]; decide) (qLe_refl _)
  | succ j ih =>
    have hj := ih (by omega)
    have hp : 1 <= 2 ^ (m - j) := Nat.pow_pos (by decide)
    have hf0 : qLe (qOfNat 0) (oneMinusInvPow2 (m - j)) := by
      simp only [qLe, qOfNat, oneMinusInvPow2, qFrac]; omega
    have hf1 : qLe (oneMinusInvPow2 (m - j)) (qOfNat 1) := by
      simp only [qLe, qOfNat, oneMinusInvPow2, qFrac]; omega
    refine And.intro ?_ ?_
    . have m0 := qMul_le_mul_nonneg (qLe_refl _) (qLe_refl _) hj.1 hf0
      simp only [fallProdQ, qMul, qOfNat, qLe] at m0 |-; grind
    . have m1 := qMul_le_mul_nonneg hj.1 hf0 hj.2 hf1
      simp only [fallProdQ, qMul, qOfNat, qLe] at m1 |-; grind

theorem fallProdQ_le_last_factor (m k : Nat) (hk1 : 1 <= k) (hkm : k <= m) :
    qLe (fallProdQ m k) (oneMinusInvPow2 (m - k + 1)) := by
  cases k with
  | zero => omega
  | succ j =>
    have heq : m - (j + 1) + 1 = m - j := by omega
    rw [heq]; simp only [fallProdQ]
    have hb := fallProdQ_bounds m j (by omega)
    have hp : 1 <= 2 ^ (m - j) := Nat.pow_pos (by decide)
    have hf0 : qLe (qOfNat 0) (oneMinusInvPow2 (m - j)) := by
      simp only [qLe, qOfNat, oneMinusInvPow2, qFrac]; omega
    have m1 := qMul_le_mul_nonneg hb.1 hf0 hb.2 (qLe_refl _)
    simp only [qMul, qOfNat, qLe] at m1 |-; grind

theorem diffTermQ_nonneg (m k : Nat) (hk : k <= m) : qLe (qOfNat 0) (diffTermQ m k) := by
  have hb := (fallProdQ_bounds m k hk).2
  simp only [diffTermQ, invP, qMul, qSub, qAdd, qNeg, qOfNat, qFrac, qLe] at *; grind

-- THEOREM 3: UNIVERSAL TERM MONOTONICITY a(m, k + 1) <= a(m, k) FOR ALL 1 <= k < m
theorem diffTermQ_antitone (m k : Nat) (hk1 : 1 <= k) (hkm : k + 1 <= m) :
    qLe (diffTermQ m (k + 1)) (diffTermQ m k) := by
  have hF_le := fallProdQ_le_last_factor m k hk1 (by omega)
  have hF_bounds := fallProdQ_bounds m k (by omega)
  have h2pow : ((2 ^ (m - k + 1) : Nat) : Int) = 2 * ((2 ^ (m - k) : Nat) : Int) := by
    have hn : 2 ^ (m - k + 1) = 2 * 2 ^ (m - k) := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hn]; exact Int.natCast_mul 2 _
  have h3le : (3 : Int) <= ((2 ^ (k + 1) : Nat) : Int) - 1 := by
    cases k with
    | zero => omega
    | succ j =>
      have : 0 < 2 ^ j := Nat.pow_pos (by decide)
      have h1 : 2 ^ (j + 1 + 1) = 2 ^ j * 2 * 2 := by rw [Nat.pow_succ, Nat.pow_succ]
      omega
  have hrpos : (0 : Int) < ((2 ^ (m - k) : Nat) : Int) := pow2PosI (m - k)
  have hPpos : (0 : Int) < P_int k := P_int_pos k
  have hFdpos : (0 : Int) < (fallProdQ m k).den := (fallProdQ m k).hpos
  simp only [diffTermQ, fallProdQ, invP, oneMinusInvPow2, P_int, qMul, qSub, qAdd, qNeg, qOfNat, qFrac, qLe] at hF_le hF_bounds |-
  rw [h2pow] at hF_le
  generalize (fallProdQ m k).num = Fn at hF_le hF_bounds |-
  generalize (fallProdQ m k).den = Fd at hF_le hF_bounds hFdpos |-
  have hgap : Fd <= 2 * ((2 ^ (m - k) : Nat) : Int) * (Fd - Fn) := by grind
  have hnn : 0 <= ((2 ^ (m - k) : Nat) : Int) * (Fd - Fn) :=
    Int.mul_nonneg (by omega) (by grind)
  have hstep := Int.mul_le_mul_of_nonneg_right h3le hnn
  have hcore :
      Fd * ((2 ^ (m - k) : Nat) : Int) + -(Fn * (((2 ^ (m - k) : Nat) : Int) - 1)) <=
      (Fd + -Fn) * (((2 ^ (m - k) : Nat) : Int) * (((2 ^ (k + 1) : Nat) : Int) - 1)) := by grind
  have hmul := Int.mul_le_mul_of_nonneg_right hcore (Int.mul_nonneg (Int.le_of_lt hFdpos) (Int.le_of_lt hPpos))
  grind

theorem list_map_range_shift {A : Type} (f : Nat -> A) (n s : Nat) :
    (List.range (n + 1)).map (fun i => f (s + i)) =
    f s :: (List.range n).map (fun i => f (s + 1 + i)) := by
  induction n generalizing s with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.map_append, ih s, List.range_succ, List.map_append]
    simp only [List.cons_append, List.map_cons, List.map_nil]
    have hidx : s + (k + 1) = s + 1 + k := by omega
    rw [hidx]

theorem nonInc_suffix (m : Nat) :
    forall (len start : Nat), start >= 1 -> start + len <= m + 1 ->
      NonIncNonNeg ((List.range len).map (fun i => diffTermQ m (start + i))) := by
  intro len
  induction len with
  | zero => intro _ _ _; exact NonIncNonNeg.nil
  | succ l ih =>
    intro start hs hle
    cases l with
    | zero =>
      simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons, List.map_nil, Nat.add_zero]
      exact NonIncNonNeg.single _ (diffTermQ_nonneg m start (by omega))
    | succ l' =>
      rw [list_map_range_shift (diffTermQ m) (l' + 1) start]
      have htail := ih (start + 1) (by omega) (by omega)
      rw [list_map_range_shift (diffTermQ m) l' (start + 1)] at htail |-
      exact NonIncNonNeg.cons _ _ _ (diffTermQ_antitone m start hs (by omega)) htail

theorem diffList_nonInc (m : Nat) : NonIncNonNeg (diffList m) := by
  unfold diffList
  have h := nonInc_suffix m m 1 (by omega) (by omega)
  have heq : (List.range m).map (fun i => diffTermQ m (1 + i)) =
             (List.range m).map (fun i => diffTermQ m (i + 1)) := by
    congr 1; funext i; rw [Nat.add_comm]
  rw [<- heq]; exact h

theorem pow4PosI (m : Nat) : (0 : Int) < 3 * ((4 ^ m : Nat) : Int) := by
  have h : 0 < 4 ^ m := Nat.pow_pos (by decide); omega

theorem pow2_step_int (n : Nat) (hn : 1 <= n) :
    ((2 ^ n : Nat) : Int) = 2 * ((2 ^ (n - 1) : Nat) : Int) := by
  have h1 : n = (n - 1) + 1 := by omega
  have h2 : 2 ^ n = 2 ^ ((n - 1) + 1) := congrArg (fun t => 2 ^ t) h1
  have h3 : 2 ^ n = 2 * 2 ^ (n - 1) := by rw [h2, Nat.pow_succ, Nat.mul_comm]
  rw [h3]; exact Int.natCast_mul 2 _

theorem a1_minus_a2_eq (m : Nat) (hm : m >= 2) :
    qEq (qSub (diffTermQ m 1) (diffTermQ m 2)) (qFrac 2 (3 * ((4 ^ m : Nat) : Int)) (pow4PosI m)) := by
  have hm1 := pow2_step_int m (by omega)
  have h4m : ((4 ^ m : Nat) : Int) = ((2 ^ m : Nat) : Int) * ((2 ^ m : Nat) : Int) := by
    have hn : 4 ^ m = 2 ^ m * 2 ^ m := by have : (4 : Nat) = 2 * 2 := rfl; rw [this, Nat.mul_pow]
    rw [hn]; exact Int.natCast_mul _ _
  simp only [diffTermQ, invP, fallProdQ, oneMinusInvPow2, P_int, qSub, qAdd, qNeg, qMul, qOfNat, qFrac, qEq, Nat.sub_zero]
  rw [h4m, hm1]
  grind

theorem a3_le_third_invPow2 (m : Nat) (hm : m >= 3) :
    qLe (diffTermQ m 3) (qFrac 1 (3 * ((2 ^ m : Nat) : Int)) (Int.mul_pos (by decide) (pow2PosI m))) := by
  have hm2 : ((2 ^ (m - 1) : Nat) : Int) = 2 * ((2 ^ (m - 2) : Nat) : Int) := by
    have h := pow2_step_int (m - 1) (by omega)
    have hs : m - 1 - 1 = m - 2 := by omega
    rw [hs] at h; exact h
  have hm1 := pow2_step_int m (by omega)
  have hp2 : (2 : Int) <= ((2 ^ (m - 2) : Nat) : Int) := by
    have : exists r, m - 2 = r + 1 := Exists.intro (m - 3) (by omega)
    cases this with
    | intro r hr =>
      rw [hr]
      have : 0 < 2 ^ r := Nat.pow_pos (by decide)
      have h2 : 2 ^ (r + 1) = 2 ^ r * 2 := Nat.pow_succ 2 r
      omega
  simp only [diffTermQ, invP, fallProdQ, oneMinusInvPow2, P_int, qSub, qAdd, qNeg, qMul, qOfNat, qFrac, qLe, Nat.sub_zero]
  rw [hm1, hm2]
  generalize ((2 ^ (m - 2) : Nat) : Int) = y at hp2 |-
  have hpoly : 0 <= (7 * y - 1) * (12 * y) := Int.mul_nonneg (by omega) (by omega)
  grind

-- THEOREM 4A: UNIVERSAL ALL-m SANDWICH ON p_m - d_m (FOR ALL m >= 3)
theorem all_m_pm_sub_dm_sandwich (m : Nat) (hm : m >= 3) :
    qLe (qFrac 2 (3 * ((4 ^ m : Nat) : Int)) (pow4PosI m)) (qSub (pQ m) (dQ m)) /\
    qLe (qSub (pQ m) (dQ m))
        (qAdd (qFrac 2 (3 * ((4 ^ m : Nat) : Int)) (pow4PosI m))
              (qFrac 1 (3 * ((2 ^ m : Nat) : Int)) (Int.mul_pos (by decide) (pow2PosI m)))) := by
  have heq := pm_sub_dm_eq_diffList m
  have hni := diffList_nonInc m
  have hm3 : exists r, m = r + 3 := Exists.intro (m - 3) (by omega)
  cases hm3 with
  | intro r hr =>
    have hcons : diffList m = diffTermQ m 1 :: diffTermQ m 2 :: diffTermQ m 3 ::
                              (List.range r).map (fun i => diffTermQ m (4 + i)) := by
      unfold diffList
      have h1 : (List.range m).map (fun i => diffTermQ m (i + 1)) =
                (List.range (r + 3)).map (fun i => diffTermQ m (1 + i)) := by
        rw [hr]; congr 1; funext i; rw [Nat.add_comm i 1]
      rw [h1]
      rw [list_map_range_shift (diffTermQ m) (r + 2) 1]
      rw [list_map_range_shift (diffTermQ m) (r + 1) 2]
      rw [list_map_range_shift (diffTermQ m) r 3]
    rw [hcons] at hni
    have hlow := altSum_ge_first_two _ _ _ hni
    have hhi := altSum_le_first_three _ _ _ _ hni
    rw [<- hcons] at hlow hhi
    have ha12 := a1_minus_a2_eq m (by omega)
    have ha3 := a3_le_third_invPow2 m hm
    refine And.intro ?_ ?_
    . exact qLe_trans (qLe_of_eq (qEq_symm ha12)) (qLe_trans hlow (qLe_of_eq (qEq_symm heq)))
    . exact qLe_trans (qLe_of_eq heq) (qLe_trans hhi (qAdd_le_add (qLe_of_eq ha12) ha3))

theorem pQ_nonneg (m : Nat) : qLe (qOfNat 0) (pQ m) := by
  induction m with
  | zero => simp only [pQ, qOfNat, qLe]; decide
  | succ n ih =>
    simp only [pQ]
    have hp : 1 <= 2 ^ (n + 1) := Nat.pow_pos (by decide)
    have hf0 : qLe (qOfNat 0) (oneMinusInvPow2 (n + 1)) := by
      simp only [oneMinusInvPow2, qOfNat, qFrac, qLe]; omega
    have h := qMul_le_mul_nonneg (qLe_refl _) (qLe_refl _) ih hf0
    simp only [qMul, qOfNat, qLe] at h |-; grind

theorem pQ_antitone_step (m : Nat) : qLe (pQ (m + 1)) (pQ m) := by
  simp only [pQ]
  have hp : 1 <= 2 ^ (m + 1) := Nat.pow_pos (by decide)
  have hf0 : qLe (qOfNat 0) (oneMinusInvPow2 (m + 1)) := by
    simp only [oneMinusInvPow2, qOfNat, qFrac, qLe]; omega
  have hf1 : qLe (oneMinusInvPow2 (m + 1)) (qOfNat 1) := by
    simp only [oneMinusInvPow2, qOfNat, qFrac, qLe]; omega
  have h := qMul_le_mul_nonneg (pQ_nonneg m) hf0 (qLe_refl (pQ m)) hf1
  simp only [qMul, qOfNat, qLe] at h |-; grind

theorem pQ_antitone {a b : Nat} (hab : a <= b) : qLe (pQ b) (pQ a) := by
  induction b with
  | zero =>
    have ha0 : a = 0 := by omega
    rw [ha0]; exact qLe_refl _
  | succ k ih =>
    by_cases h : a <= k
    . exact qLe_trans (pQ_antitone_step k) (ih h)
    . have hak : a = k + 1 := by omega
      rw [hak]; exact qLe_refl _

theorem invP_antitone (k : Nat) : qLe (invP (k + 1)) (invP k) := by
  simp only [invP, P_int, qFrac, qLe]
  have h1 := twoPowMinusOnePosI (k + 1) (by omega)
  have hP := P_int_pos k
  have hm := Int.mul_le_mul_of_nonneg_left (by omega : (1 : Int) <= ((2 ^ (k + 1) : Nat) : Int) - 1) (Int.le_of_lt hP)
  grind

theorem dQ_ge_two_sevenths (m : Nat) (hm : m >= 3) :
    qLe (qFrac 2 7 (by decide)) (dQ m) := by
  have hni_gen : forall (len start : Nat),
      NonIncNonNeg ((List.range len).map (fun i => invP (start + i))) := by
    intro len
    induction len with
    | zero => intro _; exact NonIncNonNeg.nil
    | succ l ih =>
      intro start
      cases l with
      | zero =>
        simp only [List.range_succ, List.range_zero, List.nil_append, List.map_cons, List.map_nil, Nat.add_zero]
        apply NonIncNonNeg.single
        simp only [invP, qOfNat, qFrac, qLe]; grind
      | succ l' =>
        rw [list_map_range_shift invP (l' + 1) start]
        have htail := ih (start + 1)
        rw [list_map_range_shift invP l' (start + 1)] at htail |-
        exact NonIncNonNeg.cons _ _ _ (invP_antitone start) htail
  have hm3 : exists r, m = r + 3 := Exists.intro (m - 3) (by omega)
  cases hm3 with
  | intro r hr =>
    have hni := hni_gen (r + 4) 0
    have hcons : dQ m = altSum (invP 0 :: invP 1 :: invP 2 :: invP 3 ::
                                (List.range r).map (fun i => invP (4 + i))) := by
      unfold dQ; rw [hr]
      have h0 : (List.range (r + 3 + 1)).map invP = (List.range (r + 4)).map (fun i => invP (0 + i)) := by
        congr 1; funext i; simp
      rw [h0]
      rw [list_map_range_shift invP (r + 3) 0]
      rw [list_map_range_shift invP (r + 2) 1]
      rw [list_map_range_shift invP (r + 1) 2]
      rw [list_map_range_shift invP r 3]
    rw [list_map_range_shift invP (r + 3) 0] at hni
    rw [list_map_range_shift invP (r + 2) 1] at hni
    rw [list_map_range_shift invP (r + 1) 2] at hni
    rw [list_map_range_shift invP r 3] at hni
    cases hni with
    | cons _ _ _ _ h1 =>
      cases h1 with
      | cons _ _ _ _ h2 =>
        have htail_ge := altSum_ge_first_two _ _ _ h2
        rw [hcons]
        have hstep := qSub_le_sub (qLe_refl (invP 0)) (qSub_le_sub (qLe_refl (invP 1)) htail_ge)
        have h27 : qLe (qFrac 2 7 (by decide)) (qSub (invP 0) (qSub (invP 1) (qSub (invP 2) (invP 3)))) := by
          simp only [invP, P_int, qSub, qAdd, qNeg, qFrac, qLe]; decide
        exact qLe_trans h27 hstep

-- THEOREM 5: UNIVERSAL ALL-m PAIRWISE FLOOR R_m(m) = 1 - 4*p_m*(1 - d_m) >= 1/16 > 0 (h*(m) >= 3!)
def R_fullQ (m : Nat) : Q :=
  qSub (qOfNat 1) (qMul (qOfNat 4) (qMul (pQ m) (qSub (qOfNat 1) (dQ m))))

theorem all_m_pairwise_floor_h_star_ge_3 (m : Nat) (hm : m >= 3) :
    qLe (qFrac 1 16 (by decide)) (R_fullQ m) := by
  have hp_le : qLe (pQ m) (qFrac 21 64 (by decide)) := by
    have h1 := pQ_antitone hm
    have h3 : qLe (pQ 3) (qFrac 21 64 (by decide)) := by
      simp only [pQ, oneMinusInvPow2, qMul, qOfNat, qFrac, qLe]; decide
    exact qLe_trans h1 h3
  have hd_ge := dQ_ge_two_sevenths m hm
  have h1md_le : qLe (qSub (qOfNat 1) (dQ m)) (qFrac 5 7 (by decide)) := by
    have h1 := qSub_le_sub (qLe_refl (qOfNat 1)) hd_ge
    have h2 : qLe (qSub (qOfNat 1) (qFrac 2 7 (by decide))) (qFrac 5 7 (by decide)) := by
      simp only [qSub, qAdd, qNeg, qOfNat, qFrac, qLe]; decide
    exact qLe_trans h1 h2
  have h1md_nonneg : qLe (qOfNat 0) (qSub (qOfNat 1) (dQ m)) := by
    have hdiff := (all_m_pm_sub_dm_sandwich m hm).1
    have hpos : qLe (qOfNat 0) (qFrac 2 (3 * ((4 ^ m : Nat) : Int)) (pow4PosI m)) := by
      simp only [qOfNat, qFrac, qLe]; grind
    have hge0 := qLe_trans hpos hdiff
    have hdm_le_pm : qLe (dQ m) (pQ m) := by simp only [qSub, qAdd, qNeg, qOfNat, qLe] at hge0 |-; grind
    have hpm_le1 : qLe (pQ m) (qOfNat 1) :=
      qLe_trans hp_le (by simp only [qFrac, qOfNat, qLe]; decide)
    have hdm_le1 := qLe_trans hdm_le_pm hpm_le1
    simp only [qSub, qAdd, qNeg, qOfNat, qLe] at hdm_le1 |-; grind
  have hprod := qMul_le_mul_nonneg (pQ_nonneg m) h1md_nonneg hp_le h1md_le
  have hprod_nn : qLe (qOfNat 0) (qMul (pQ m) (qSub (qOfNat 1) (dQ m))) := by
    have h := qMul_le_mul_nonneg (qLe_refl _) (qLe_refl _) (pQ_nonneg m) h1md_nonneg
    simp only [qMul, qOfNat, qLe] at h |-; grind
  have h4prod := qMul_le_mul_nonneg (by simp only [qOfNat, qLe]; decide) hprod_nn (qLe_refl (qOfNat 4)) hprod
  have h15_16 : qLe (qMul (qOfNat 4) (qMul (qFrac 21 64 (by decide)) (qFrac 5 7 (by decide))))
                    (qFrac 15 16 (by decide)) := by
    simp only [qMul, qOfNat, qFrac, qLe]; decide
  have hle15 := qLe_trans h4prod h15_16
  unfold R_fullQ
  have hsub := qSub_le_sub (qLe_refl (qOfNat 1)) hle15
  have h16 : qLe (qFrac 1 16 (by decide)) (qSub (qOfNat 1) (qFrac 15 16 (by decide))) := by
    simp only [qSub, qAdd, qNeg, qOfNat, qFrac, qLe]; decide
  exact qLe_trans h16 hsub

-- THEOREM 4B: UNIVERSAL ALL-m EXPONENTIAL DECAY OF |Cov_m(m)| = 4 * p_m * (p_m - d_m) < 1 / 2^(m + 1)
def covAbsQ (m : Nat) : Q := qMul (qOfNat 4) (qMul (pQ m) (qSub (pQ m) (dQ m)))

theorem all_m_cov_pos_and_exp_decay (m : Nat) (hm : m >= 3) :
    qLt (qOfNat 0) (covAbsQ m) /\ qLt (covAbsQ m) (invPow2 (m + 1)) := by
  have hsand := all_m_pm_sub_dm_sandwich m hm
  have hdiff_pos : qLt (qOfNat 0) (qSub (pQ m) (dQ m)) := by
    have h0lt : qLt (qOfNat 0) (qFrac 2 (3 * ((4 ^ m : Nat) : Int)) (pow4PosI m)) := by
      simp only [qOfNat, qFrac, qLt]; grind
    exact qLt_of_lt_of_le h0lt hsand.1
  have hpm_pos : qLt (qOfNat 0) (pQ m) := by
    have hd := dQ_ge_two_sevenths m hm
    have hge0 := qLe_of_lt hdiff_pos
    have hdm_le_pm : qLe (dQ m) (pQ m) := by simp only [qSub, qAdd, qNeg, qOfNat, qLe] at hge0 |-; grind
    exact qLt_of_lt_of_le (by simp only [qOfNat, qFrac, qLt]; decide) (qLe_trans hd hdm_le_pm)
  refine And.intro ?_ ?_
  . simp only [covAbsQ, qMul, qOfNat, qLt] at hpm_pos hdiff_pos |-
    have h1 := Int.mul_pos (by grind : 0 < (pQ m).num) (by grind : 0 < (qSub (pQ m) (dQ m)).num)
    grind
  . by_cases hm3 : m = 3
    . rw [hm3]
      simp only [covAbsQ, pQ, dQ, List.range, List.range.loop, List.map, altSum,
                 oneMinusInvPow2, invP, P_int, invPow2, qMul, qSub, qAdd, qNeg, qOfNat, qFrac, qLt]
      decide
    . have hm4 : m >= 4 := by omega
      have hp4 : qLe (pQ m) (qFrac 315 1024 (by decide)) := by
        have h1 := pQ_antitone hm4
        have h4 : qLe (pQ 4) (qFrac 315 1024 (by decide)) := by
          simp only [pQ, oneMinusInvPow2, qMul, qOfNat, qFrac, qLe]; decide
        exact qLe_trans h1 h4
      have h2m16 : (16 : Int) <= ((2 ^ m : Nat) : Int) := by
        have : exists r, m = r + 4 := Exists.intro (m - 4) (by omega)
        cases this with
        | intro r hr =>
          rw [hr]
          have : 0 < 2 ^ r := Nat.pow_pos (by decide)
          have h1 : 2 ^ (r + 4) = 2 ^ r * 16 := by rw [Nat.pow_add]
          omega
      have h4m : ((4 ^ m : Nat) : Int) = ((2 ^ m : Nat) : Int) * ((2 ^ m : Nat) : Int) := by
        have hn : 4 ^ m = 2 ^ m * 2 ^ m := by have : (4 : Nat) = 2 * 2 := rfl; rw [this, Nat.mul_pow]
        rw [hn]; exact Int.natCast_mul _ _
      have hdiff_ub : qLe (qSub (pQ m) (dQ m))
                          (qFrac 3 (8 * ((2 ^ m : Nat) : Int)) (Int.mul_pos (by decide) (pow2PosI m))) := by
        have hstep :
            qLe (qAdd (qFrac 2 (3 * ((4 ^ m : Nat) : Int)) (pow4PosI m))
                      (qFrac 1 (3 * ((2 ^ m : Nat) : Int)) (Int.mul_pos (by decide) (pow2PosI m))))
                (qFrac 3 (8 * ((2 ^ m : Nat) : Int)) (Int.mul_pos (by decide) (pow2PosI m))) := by
          simp only [qAdd, qFrac, qLe]
          rw [h4m]
          have hsq : 0 <= ((2 ^ m : Nat) : Int) * ((2 ^ m : Nat) : Int) := Int.mul_nonneg (by omega) (by omega)
          have hgap : 0 <= (((2 ^ m : Nat) : Int) - 16) * (((2 ^ m : Nat) : Int) * ((2 ^ m : Nat) : Int)) :=
            Int.mul_nonneg (by omega) hsq
          grind
        exact qLe_trans hsand.2 hstep
      have hmul1 := qMul_le_mul_nonneg (pQ_nonneg m) (qLe_of_lt hdiff_pos) hp4 hdiff_ub
      have hprod_nn : qLe (qOfNat 0) (qMul (pQ m) (qSub (pQ m) (dQ m))) := by
        have h := qMul_le_mul_nonneg (qLe_refl _) (qLe_refl _) (pQ_nonneg m) (qLe_of_lt hdiff_pos)
        simp only [qMul, qOfNat, qLe] at h |-; grind
      have hmul4 := qMul_le_mul_nonneg (by simp only [qOfNat, qLe]; decide) hprod_nn (qLe_refl (qOfNat 4)) hmul1
      have hlt_final :
          qLt (qMul (qOfNat 4) (qMul (qFrac 315 1024 (by decide))
                                     (qFrac 3 (8 * ((2 ^ m : Nat) : Int)) (Int.mul_pos (by decide) (pow2PosI m)))))
              (invPow2 (m + 1)) := by
        have h2succ : ((2 ^ (m + 1) : Nat) : Int) = ((2 ^ m : Nat) : Int) * 2 := by
          have hn : 2 ^ (m + 1) = 2 ^ m * 2 := Nat.pow_succ 2 m
          rw [hn]; exact Int.natCast_mul _ 2
        simp only [invPow2, qMul, qOfNat, qFrac, qLt]
        rw [h2succ]
        have hp2m := pow2PosI m
        omega
      exact qLt_of_le_of_lt hmul4 hlt_final

-- THEOREM 6: UNIVERSAL EXPONENTIAL 2-BODY SYNERGY BARRIER (ALL m >= 3)
-- For EVERY m >= 3 and EVERY h with 9 * C(h, 2) <= 2^(m + 1) (i.e. h <= (2/3) * 2^(m/2)):
--   mu_m^2 - C(h, 2) * |Cov_m(m)| > 0!
def muQ (m : Nat) : Q := qSub (qOfNat 1) (qMul (qOfNat 2) (pQ m))

theorem all_m_exponential_2body_synergy_barrier (m h : Nat) (hm : m >= 3)
    (hh : 9 * (h * (h - 1) / 2) <= 2 ^ (m + 1)) :
    qLt (qMul (qOfNat (h * (h - 1) / 2)) (covAbsQ m)) (qMul (muQ m) (muQ m)) := by
  have hp_le : qLe (pQ m) (qFrac 21 64 (by decide)) := by
    have h1 := pQ_antitone hm
    have h3 : qLe (pQ 3) (qFrac 21 64 (by decide)) := by
      simp only [pQ, oneMinusInvPow2, qMul, qOfNat, qFrac, qLe]; decide
    exact qLe_trans h1 h3
  have hmu_ge : qLe (qFrac 1 3 (by decide)) (muQ m) := by
    have h2p := qMul_le_mul_nonneg (by simp only [qOfNat, qLe]; decide) (pQ_nonneg m) (qLe_refl (qOfNat 2)) hp_le
    have h1 := qSub_le_sub (qLe_refl (qOfNat 1)) h2p
    have h2 : qLe (qFrac 1 3 (by decide)) (qSub (qOfNat 1) (qMul (qOfNat 2) (qFrac 21 64 (by decide)))) := by
      simp only [qSub, qAdd, qNeg, qMul, qOfNat, qFrac, qLe]; decide
    exact qLe_trans h2 h1
  have hmu_sq_ge : qLe (qFrac 1 9 (by decide)) (qMul (muQ m) (muQ m)) := by
    have h13_nn : qLe (qOfNat 0) (qFrac 1 3 (by decide)) := by simp only [qOfNat, qFrac, qLe]; decide
    have hsq := qMul_le_mul_nonneg h13_nn h13_nn hmu_ge hmu_ge
    have h9 : qLe (qFrac 1 9 (by decide)) (qMul (qFrac 1 3 (by decide)) (qFrac 1 3 (by decide))) := by
      simp only [qMul, qFrac, qLe]; decide
    exact qLe_trans h9 hsq
  have hcov := all_m_cov_pos_and_exp_decay m hm
  have hch_lt : qLt (qMul (qOfNat (h * (h - 1) / 2)) (covAbsQ m)) (qFrac 1 9 (by decide)) := by
    cases hc : h * (h - 1) / 2 with
    | zero =>
      simp only [qMul, qOfNat, qFrac, qLt]
      have hpos := (covAbsQ m).hpos
      omega
    | succ k =>
      have hpos_k : (0 : Int) < ((k + 1 : Nat) : Int) := by omega
      have h1 : qLt (qMul (qOfNat (k + 1)) (covAbsQ m)) (qMul (qOfNat (k + 1)) (invPow2 (m + 1))) := by
        have hlt := hcov.2
        simp only [qMul, qOfNat, qLt] at hlt |-
        have hm1 := Int.mul_lt_mul_of_pos_left hlt hpos_k
        grind
      have h2 : qLe (qMul (qOfNat (k + 1)) (invPow2 (m + 1))) (qFrac 1 9 (by decide)) := by
        simp only [invPow2, qMul, qOfNat, qFrac, qLe]
        omega
      exact qLt_of_lt_of_le h1 h2
  exact qLt_of_lt_of_le hch_lt hmu_sq_ge

#print axioms euler_finite_q_binomial_identity
#print axioms pm_sub_dm_eq_diffList
#print axioms diffTermQ_antitone
#print axioms all_m_pm_sub_dm_sandwich
#print axioms all_m_cov_pos_and_exp_decay
#print axioms all_m_pairwise_floor_h_star_ge_3
#print axioms all_m_exponential_2body_synergy_barrier

end CatOSv434AnalyticalHStar
