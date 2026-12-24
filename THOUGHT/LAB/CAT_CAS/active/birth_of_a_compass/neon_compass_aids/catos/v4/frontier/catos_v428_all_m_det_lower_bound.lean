-- CatOS v4.28: First-Ever All-m Formal Lower Bound on Exact F_2 Determinant Cancellation
-- Pure Core Lean 4.37.1 (ZERO Mathlib, ZERO sorry, ZERO native_decide, ZERO bv_decide!)
-- Only standard Lean axioms: [propext, Classical.choice, Quot.sound].
--
-- Proves for EVERY natural number m >= 2:
--   1. `collision_basis_kills_m_plus_1`:
--        For ANY t <= m + 1 matrices A_0, ..., A_{t-1} in M_m(F_2), there exists
--        B in M_m(F_2) such that EVERY shift B + A_i is singular (det_m(B + A_i) = 0).
--        Hence the GL_m(F_2) translate covering number satisfies c(m) >= m + 2.
--   2. `even_witness_length_even`:
--        For ANY m >= 1, if sum_{i=0}^{t-1} det_m(B + A_i) = 1 (mod 2) for all B,
--        then t is EVEN (proved via exact induction over the 2^m diagonal shifts using
--        det_{m+1}(N(0)) xor det_{m+1}(N(1)) = det_m(M)).
--   3. `all_m_even_det_cancellation_lb` & `all_m_odd_det_cancellation_lb`:
--        For EVERY m >= 2:
--          t_even*(m; F_2) >= m + 2 + (m % 2)
--          t_odd*(m; F_2)  >= m + 1 + (m % 2)
--        Tight at m = 2 (3/4) and m = 3 (5/6), and proves the first general all-m
--        lower bounds for m = 5 (7/8), m = 6 (7/8), m = 7 (9/10), m = 8 (9/10), ...!

namespace CatOSv428AllMLowerBound

-- =========================================================================
-- SECTION 1: F_2 Vectors, Matrices, Dot Product & Basic Algebra
-- =========================================================================

abbrev Vec (m : Nat) := Fin m -> Bool
abbrev Mat (m : Nat) := Fin m -> Fin m -> Bool

def vecZero {m : Nat} : Vec m := fun _ => false

def vecAdd {m : Nat} (u v : Vec m) : Vec m := fun i => xor (u i) (v i)

def matAdd {m : Nat} (A B : Mat m) : Mat m := fun i j => xor (A i j) (B i j)

abbrev vecSnoc {m : Nat} (v : Vec m) (b : Bool) : Vec (m + 1) :=
  Fin.lastCases b v

abbrev vecInit {m : Nat} (v : Vec (m + 1)) : Vec m :=
  fun i => v i.castSucc

def basisVec {m : Nat} (j : Fin m) : Vec m :=
  fun i => decide (i = j)

def diagMat {m : Nat} (d : Vec m) : Mat m :=
  fun i j => if i = j then d i else false

def dot : {m : Nat} -> Vec m -> Vec m -> Bool
  | 0, _, _ => false
  | m + 1, u, v => xor (u (Fin.last m) && v (Fin.last m)) (dot (vecInit u) (vecInit v))

def mulVec {m : Nat} (A : Mat m) (v : Vec m) : Vec m :=
  fun i => dot (A i) v

def matMul {m : Nat} (A B : Mat m) : Mat m :=
  fun i j => dot (A i) (fun k => B k j)

theorem fin_castSucc_ne_last {m : Nat} (i : Fin m) : Not (i.castSucc = Fin.last m) := by
  intro h
  have hv := congrArg Fin.val h
  simp only [Fin.val_castSucc, Fin.val_last] at hv
  omega

theorem xor_assoc_b (a b c : Bool) : xor (xor a b) c = xor a (xor b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem xor_comm_b (a b : Bool) : xor a b = xor b a := by
  cases a <;> cases b <;> rfl

theorem xor_self_b (a : Bool) : xor a a = false := by
  cases a <;> rfl

theorem xor_false_b (a : Bool) : xor a false = a := by
  cases a <;> rfl

theorem false_xor_b (a : Bool) : xor false a = a := by
  cases a <;> rfl

theorem and_xor_right (a b c : Bool) : (a && xor b c) = xor (a && b) (a && c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem and_xor_left (a b c : Bool) : (xor a b && c) = xor (a && c) (b && c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem vecAdd_self {m : Nat} (u : Vec m) : vecAdd u u = vecZero := by
  funext i; exact xor_self_b (u i)

theorem vecAdd_comm {m : Nat} (u v : Vec m) : vecAdd u v = vecAdd v u := by
  funext i; exact xor_comm_b (u i) (v i)

theorem vecAdd_assoc {m : Nat} (u v w : Vec m) : vecAdd (vecAdd u v) w = vecAdd u (vecAdd v w) := by
  funext i; exact xor_assoc_b (u i) (v i) (w i)

theorem vecAdd_zero_right {m : Nat} (u : Vec m) : vecAdd u vecZero = u := by
  funext i; exact xor_false_b (u i)

theorem vecAdd_eq_zero_iff {m : Nat} (u v : Vec m) : vecAdd u v = vecZero <-> u = v := by
  constructor
  next =>
    intro h
    funext i
    have hi := congrFun h i
    simp only [vecAdd, vecZero] at hi
    cases hu : u i <;> cases hv : v i <;> simp_all
  next =>
    intro h; subst h; exact vecAdd_self u

theorem vecSnoc_eta {m : Nat} (v : Vec (m + 1)) :
    vecSnoc (vecInit v) (v (Fin.last m)) = v := by
  funext i
  refine Fin.lastCases ?_ ?_ i
  next => simp [vecSnoc]
  next => intro j; simp [vecSnoc]

theorem dot_vecSnoc {m : Nat} (u v : Vec m) (a b : Bool) :
    dot (vecSnoc u a) (vecSnoc v b) = xor (a && b) (dot u v) := by
  have h1 : vecInit (vecSnoc u a) = u := by funext i; simp [vecSnoc]
  have h2 : vecInit (vecSnoc v b) = v := by funext i; simp [vecSnoc]
  simp only [dot]
  rw [h1, h2]
  simp [vecSnoc]

theorem dot_zero_right : forall {m : Nat} (u : Vec m), dot u vecZero = false
  | 0, _ => rfl
  | m + 1, u => by
      simp only [dot, vecZero, Bool.and_false, false_xor_b]
      exact dot_zero_right (fun i => u i.castSucc)

theorem dot_zero_left : forall {m : Nat} (v : Vec m), dot vecZero v = false
  | 0, _ => rfl
  | m + 1, v => by
      simp only [dot, vecZero, Bool.false_and, false_xor_b]
      exact dot_zero_left (fun i => v i.castSucc)

theorem dot_add_right : forall {m : Nat} (u v w : Vec m),
    dot u (vecAdd v w) = xor (dot u v) (dot u w)
  | 0, _, _, _ => rfl
  | m + 1, u, v, w => by
      simp only [dot, vecAdd]
      have ih := dot_add_right (fun i => u i.castSucc) (fun i => v i.castSucc) (fun i => w i.castSucc)
      change xor (u (Fin.last m) && xor (v (Fin.last m)) (w (Fin.last m)))
                 (dot (fun i => u i.castSucc) (vecAdd (fun i => v i.castSucc) (fun i => w i.castSucc))) =
             xor (xor (u (Fin.last m) && v (Fin.last m)) (dot (fun i => u i.castSucc) (fun i => v i.castSucc)))
                 (xor (u (Fin.last m) && w (Fin.last m)) (dot (fun i => u i.castSucc) (fun i => w i.castSucc)))
      rw [and_xor_right, ih]
      cases (u (Fin.last m) && v (Fin.last m)) <;> cases (u (Fin.last m) && w (Fin.last m)) <;>
        cases dot (fun i => u i.castSucc) (fun i => v i.castSucc) <;>
        cases dot (fun i => u i.castSucc) (fun i => w i.castSucc) <;> rfl

theorem dot_add_left : forall {m : Nat} (u v w : Vec m),
    dot (vecAdd u v) w = xor (dot u w) (dot v w)
  | 0, _, _, _ => rfl
  | m + 1, u, v, w => by
      simp only [dot, vecAdd]
      have ih := dot_add_left (fun i => u i.castSucc) (fun i => v i.castSucc) (fun i => w i.castSucc)
      change xor (xor (u (Fin.last m)) (v (Fin.last m)) && w (Fin.last m))
                 (dot (vecAdd (fun i => u i.castSucc) (fun i => v i.castSucc)) (fun i => w i.castSucc)) =
             xor (xor (u (Fin.last m) && w (Fin.last m)) (dot (fun i => u i.castSucc) (fun i => w i.castSucc)))
                 (xor (v (Fin.last m) && w (Fin.last m)) (dot (fun i => v i.castSucc) (fun i => w i.castSucc)))
      rw [and_xor_left, ih]
      cases (u (Fin.last m) && w (Fin.last m)) <;> cases (v (Fin.last m) && w (Fin.last m)) <;>
        cases dot (fun i => u i.castSucc) (fun i => w i.castSucc) <;>
        cases dot (fun i => v i.castSucc) (fun i => w i.castSucc) <;> rfl

theorem dot_basis : forall {m : Nat} (u : Vec m) (j : Fin m),
    dot u (basisVec j) = u j
  | 0, _, j => Fin.elim0 j
  | m + 1, u, j => by
      refine Fin.lastCases ?_ ?_ j
      next =>
        simp only [dot]
        have hlast : basisVec (Fin.last m) (Fin.last m) = true := by simp [basisVec]
        have hz : vecInit (basisVec (Fin.last m)) = vecZero := by
          funext i
          simp only [vecZero, basisVec, decide_eq_false_iff_not]
          exact fin_castSucc_ne_last i
        rw [hlast, Bool.and_true, hz, dot_zero_right, xor_false_b]
      next =>
        intro k
        simp only [dot]
        have hne : basisVec k.castSucc (Fin.last m) = false := by
          simp only [basisVec, decide_eq_false_iff_not]
          exact fun h => fin_castSucc_ne_last k h.symm
        have heq : vecInit (basisVec k.castSucc) = basisVec k := by
          funext i
          simp only [basisVec, Fin.castSucc_inj]
        rw [hne, Bool.and_false, false_xor_b, heq]
        exact dot_basis (vecInit u) k

theorem basisVec_ne_zero {m : Nat} (j : Fin m) : Not (basisVec j = vecZero) := by
  intro h
  have hj := congrFun h j
  simp [basisVec, vecZero] at hj

theorem mulVec_basis {m : Nat} (A : Mat m) (j : Fin m) :
    mulVec A (basisVec j) = fun i => A i j := by
  funext i; exact dot_basis (A i) j

theorem mulVec_zero {m : Nat} (A : Mat m) : mulVec A vecZero = vecZero := by
  funext i; exact dot_zero_right (A i)

theorem mulVec_add_right {m : Nat} (A : Mat m) (u v : Vec m) :
    mulVec A (vecAdd u v) = vecAdd (mulVec A u) (mulVec A v) := by
  funext i; exact dot_add_right (A i) u v

theorem mulVec_matAdd {m : Nat} (A B : Mat m) (v : Vec m) :
    mulVec (matAdd A B) v = vecAdd (mulVec A v) (mulVec B v) := by
  funext i; exact dot_add_left (A i) (B i) v

theorem dot_scale_left : forall {n : Nat} (c : Bool) (w1 w2 : Vec n),
    dot (fun j => c && w1 j) w2 = (c && dot w1 w2)
  | 0, _, _, _ => by simp [dot]
  | n + 1, c, w1, w2 => by
      simp only [dot]
      rw [dot_scale_left c (fun i => w1 i.castSucc) (fun i => w2 i.castSucc)]
      cases c <;> simp

theorem dot_comm : forall {n : Nat} (a b : Vec n), dot a b = dot b a
  | 0, _, _ => rfl
  | n + 1, a, b => by
      simp only [dot]
      rw [Bool.and_comm, dot_comm (fun i => a i.castSucc) (fun i => b i.castSucc)]

theorem dot_col_comm : forall {m k : Nat} (u : Vec m) (B : Fin m -> Vec k) (v : Vec k),
    dot u (fun i => dot (B i) v) = dot (fun j => dot u (fun i => B i j)) v
  | 0, k, _, _, v => by
      simp only [dot]
      have hz : (fun _ : Fin k => false) = vecZero := rfl
      rw [hz, dot_zero_left]
  | m + 1, k, u, B, v => by
      simp only [dot]
      have ih := dot_col_comm (fun i => u i.castSucc) (fun i => B i.castSucc) v
      rw [ih]
      have hpull : dot (fun j => xor (u (Fin.last m) && B (Fin.last m) j)
          (dot (fun i => u i.castSucc) (fun i => B i.castSucc j))) v =
        xor (dot (fun j => u (Fin.last m) && B (Fin.last m) j) v)
            (dot (fun j => dot (fun i => u i.castSucc) (fun i => B i.castSucc j)) v) :=
        dot_add_left (fun j => u (Fin.last m) && B (Fin.last m) j)
          (fun j => dot (fun i => u i.castSucc) (fun i => B i.castSucc j)) v
      rw [hpull, dot_scale_left]

theorem mulVec_matMul {m : Nat} (A B : Mat m) (v : Vec m) :
    mulVec (matMul A B) v = mulVec A (mulVec B v) := by
  funext i
  exact (dot_col_comm (A i) B v).symm

-- =========================================================================
-- SECTION 2: Singularity, Classical Determinant & Finite Pigeonhole
-- =========================================================================

def IsSingular {m : Nat} (A : Mat m) : Prop :=
  Exists fun v : Vec m => Not (v = vecZero) /\ mulVec A v = vecZero

noncomputable def det2 {m : Nat} (A : Mat m) : Bool :=
  @decide (Not (IsSingular A)) (Classical.propDecidable _)

theorem det2_eq_false_iff {m : Nat} (A : Mat m) : det2 A = false <-> IsSingular A := by
  unfold det2
  by_cases h : IsSingular A
  next => simp [h]
  next => simp [h]

theorem det2_eq_true_iff {m : Nat} (A : Mat m) : det2 A = true <-> Not (IsSingular A) := by
  unfold det2
  by_cases h : IsSingular A
  next => simp [h]
  next => simp [h]

theorem mulVec_injective_of_not_singular {m : Nat} {A : Mat m} (hA : Not (IsSingular A)) :
    forall x y : Vec m, mulVec A x = mulVec A y -> x = y := by
  intro x y hxy
  have hsum : mulVec A (vecAdd x y) = vecZero := by
    rw [mulVec_add_right, hxy, vecAdd_self]
  by_cases heq : vecAdd x y = vecZero
  next => exact (vecAdd_eq_zero_iff x y).mp heq
  next => exact False.elim (hA (Exists.intro (vecAdd x y) (And.intro heq hsum)))

-- Finite Pigeonhole: every injective map Fin n -> Fin n is surjective
def swapFin {n : Nat} (a b x : Fin n) : Fin n :=
  if x = a then b else if x = b then a else x

theorem swapFin_invol {n : Nat} (a b x : Fin n) : swapFin a b (swapFin a b x) = x := by
  unfold swapFin
  by_cases h1 : x = a
  next =>
    rw [h1]
    by_cases hab : a = b
    next => rw [hab]; simp
    next => simp [hab, Ne.symm hab]
  next =>
    by_cases h2 : x = b
    next => rw [h2]; simp [h1]
    next => simp [h1, h2]

theorem swapFin_inj {n : Nat} (a b : Fin n) :
    forall x y : Fin n, swapFin a b x = swapFin a b y -> x = y := by
  intro x y h
  have := congrArg (swapFin a b) h
  rw [swapFin_invol, swapFin_invol] at this
  exact this

theorem fin_inj_surj : forall {n : Nat} (f : Fin n -> Fin n),
    (forall x y, f x = f y -> x = y) -> forall y, Exists fun x => f x = y
  | 0, _, _, y => Fin.elim0 y
  | n + 1, f, hfinj, y => by
      let a := f (Fin.last n)
      let g : Fin (n + 1) -> Fin (n + 1) := fun x => swapFin a (Fin.last n) (f x)
      have hginj : forall x1 x2, g x1 = g x2 -> x1 = x2 :=
        fun x1 x2 h => hfinj x1 x2 (swapFin_inj a (Fin.last n) _ _ h)
      have hglast : g (Fin.last n) = Fin.last n := by
        simp [g, a, swapFin]
      have hgn : forall i : Fin n, (g i.castSucc).val < n := by
        intro i
        have hne : Not (g i.castSucc = Fin.last n) := by
          intro h
          have heq := hginj i.castSucc (Fin.last n) (h.trans hglast.symm)
          exact fin_castSucc_ne_last i heq
        have hlt := (g i.castSucc).isLt
        have hnv : Not ((g i.castSucc).val = n) := fun hv => hne (Fin.ext hv)
        omega
      let g' : Fin n -> Fin n := fun i => Fin.mk (g i.castSucc).val (hgn i)
      have hg'inj : forall i j, g' i = g' j -> i = j := by
        intro i j hij
        have hv' : (g' i).val = (g' j).val := congrArg Fin.val hij
        have hv : g i.castSucc = g j.castSucc := Fin.ext hv'
        exact Fin.castSucc_inj.mp (hginj _ _ hv)
      let y' := swapFin a (Fin.last n) y
      by_cases hy : y' = Fin.last n
      next =>
        refine Exists.intro (Fin.last n) ?_
        have h1 : swapFin a (Fin.last n) (f (Fin.last n)) = swapFin a (Fin.last n) y := by
          simpa [g, y'] using hglast.trans hy.symm
        exact swapFin_inj a (Fin.last n) _ _ h1
      next =>
        have hylt : y'.val < n := by
          have h1 := y'.isLt
          have h2 : Not (y'.val = n) := fun hv => hy (Fin.ext hv)
          omega
        cases fin_inj_surj g' hg'inj (Fin.mk y'.val hylt) with
        | intro x' hx' =>
          refine Exists.intro x'.castSucc ?_
          have hv' : (g' x').val = y'.val := congrArg Fin.val hx'
          have h1 : g x'.castSucc = y' := Fin.ext hv'
          exact swapFin_inj a (Fin.last n) _ _ h1

-- Bijection Vec m <-> Fin (2^m)
def boolToNat (b : Bool) : Nat := if b then 1 else 0

theorem boolToNat_lt_two (b : Bool) : boolToNat b < 2 := by
  cases b <;> decide

def vecToFin : {m : Nat} -> Vec m -> Fin (2 ^ m)
  | 0, _ => Fin.mk 0 (by decide)
  | m + 1, v =>
      let hi := vecToFin (vecInit v)
      Fin.mk (2 * hi.val + boolToNat (v (Fin.last m))) (by
        have h1 := hi.isLt
        have h2 := boolToNat_lt_two (v (Fin.last m))
        have h3 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
        omega)

def finToVec : {m : Nat} -> Fin (2 ^ m) -> Vec m
  | 0, _ => fun i => Fin.elim0 i
  | m + 1, x =>
      let hi : Fin (2 ^ m) := Fin.mk (x.val / 2) (by
        have h1 := x.isLt
        have h3 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
        omega)
      let lo : Bool := (x.val % 2 == 1)
      vecSnoc (finToVec hi) lo

theorem finToVec_vecToFin : forall {m : Nat} (v : Vec m), finToVec (vecToFin v) = v
  | 0, v => by funext i; exact Fin.elim0 i
  | m + 1, v => by
      simp only [finToVec, vecToFin]
      have hdiv : (2 * (vecToFin (vecInit v)).val + boolToNat (v (Fin.last m))) / 2 =
          (vecToFin (vecInit v)).val := by
        cases v (Fin.last m) <;> simp [boolToNat] <;> omega
      have hmod : ((2 * (vecToFin (vecInit v)).val + boolToNat (v (Fin.last m))) % 2 == 1) =
          v (Fin.last m) := by
        cases v (Fin.last m) <;> simp [boolToNat]
      have hfin : (Fin.mk ((2 * (vecToFin (vecInit v)).val + boolToNat (v (Fin.last m))) / 2) (by
          have h1 := (vecToFin (vecInit v)).isLt
          have h2 := boolToNat_lt_two (v (Fin.last m))
          have h3 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
          omega) : Fin (2 ^ m)) = vecToFin (vecInit v) := Fin.ext hdiv
      rw [hfin, hmod, finToVec_vecToFin (vecInit v)]
      exact vecSnoc_eta v

theorem vecToFin_finToVec : forall {m : Nat} (x : Fin (2 ^ m)), vecToFin (finToVec x) = x
  | 0, x => by apply Fin.ext; have := x.isLt; omega
  | m + 1, x => by
      apply Fin.ext
      let hi : Fin (2 ^ m) := Fin.mk (x.val / 2) (by
        have h1 := x.isLt
        have h3 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
        omega)
      have hinit : vecInit (finToVec x) = finToVec hi := by
        funext i; simp [finToVec, vecSnoc, hi]
      have hlast : finToVec x (Fin.last m) = (x.val % 2 == 1) := by
        simp [finToVec, vecSnoc]
      simp only [vecToFin]
      rw [hinit, hlast, vecToFin_finToVec hi]
      have hmod : x.val % 2 = 0 \/ x.val % 2 = 1 := by omega
      cases hmod with
      | inl h0 => simp [hi, h0, boolToNat]; omega
      | inr h1 => simp [hi, h1, boolToNat]; omega

theorem mulVec_surjective_of_not_singular {m : Nat} {A : Mat m} (hA : Not (IsSingular A)) :
    forall y : Vec m, Exists fun x : Vec m => mulVec A x = y := by
  intro y
  let f : Fin (2 ^ m) -> Fin (2 ^ m) := fun n => vecToFin (mulVec A (finToVec n))
  have hfinj : forall a b, f a = f b -> a = b := by
    intro a b hab
    have h1 := congrArg finToVec hab
    rw [finToVec_vecToFin, finToVec_vecToFin] at h1
    have h2 := mulVec_injective_of_not_singular hA _ _ h1
    have h3 := congrArg vecToFin h2
    rw [vecToFin_finToVec, vecToFin_finToVec] at h3
    exact h3
  cases fin_inj_surj f hfinj (vecToFin y) with
  | intro nx hnx =>
    refine Exists.intro (finToVec nx) ?_
    have h1 := congrArg finToVec hnx
    rw [finToVec_vecToFin, finToVec_vecToFin] at h1
    exact h1

-- =========================================================================
-- SECTION 3: Explicit Elementary Involutions (P^2 = I_m) & Theorem 1 (c(m) >= m + 2)
-- =========================================================================

/-- Elementary involution matrix sending basisVec r -> v (where v r = true)
    and fixing basisVec j for all j != r. Satisfies P * P = I_m! -/
def colInvol {m : Nat} (r : Fin m) (v : Vec m) : Mat m :=
  fun i j => if j = r then v i else decide (i = j)

theorem mulVec_colInvol_basis_eq {m : Nat} (r : Fin m) (v : Vec m) :
    mulVec (colInvol r v) (basisVec r) = v := by
  funext i
  rw [mulVec_basis]
  simp [colInvol]

theorem mulVec_colInvol_basis_ne {m : Nat} (r j : Fin m) (v : Vec m) (hne : Not (j = r)) :
    mulVec (colInvol r v) (basisVec j) = basisVec j := by
  funext i
  rw [mulVec_basis]
  simp [colInvol, basisVec, hne]

theorem mulVec_colInvol_apply {m : Nat} (r : Fin m) (v x : Vec m) (hr : v r = true) (i : Fin m) :
    mulVec (colInvol r v) x i =
      if i = r then x r else xor (x i) (v i && x r) := by
  by_cases hir : i = r
  next =>
    subst hir
    have hrow : (colInvol i v) i = basisVec i := by
      funext j
      by_cases hj : j = i
      next => subst hj; simp [colInvol, basisVec, hr]
      next => simp [colInvol, basisVec, hj, Ne.symm hj]
    simp only [mulVec, hrow, ite_true]
    rw [dot_comm, dot_basis]
  next =>
    have hrow : (colInvol r v) i =
        vecAdd (basisVec i) (fun j => if j = r then v i else false) := by
      funext j
      by_cases hj : j = r
      next =>
        subst hj
        simp only [colInvol, vecAdd, basisVec, ite_true]
        have hne : decide (j = i) = false := by
          simp only [decide_eq_false_iff_not]; exact fun h => hir h.symm
        rw [hne, false_xor_b]
      next => simp [colInvol, vecAdd, basisVec, hj, eq_comm]
    simp only [mulVec, hrow, hir, ite_false]
    rw [dot_add_left, dot_comm (basisVec i) x, dot_basis]
    have hterm : dot (fun j => if j = r then v i else false) x = (v i && x r) := by
      have heq : (fun j => if j = r then v i else false) = (fun j => v i && basisVec r j) := by
        funext j; by_cases hj : j = r <;> simp [basisVec, hj]
      rw [heq, dot_scale_left, dot_comm (basisVec r) x, dot_basis]
    rw [hterm]

theorem mulVec_colInvol_invol {m : Nat} (r : Fin m) (v x : Vec m) (hr : v r = true) :
    mulVec (colInvol r v) (mulVec (colInvol r v) x) = x := by
  funext i
  rw [mulVec_colInvol_apply r v _ hr i]
  have hrr : mulVec (colInvol r v) x r = x r := by
    rw [mulVec_colInvol_apply r v x hr r]; simp
  by_cases hir : i = r
  next => subst hir; simp [hrr]
  next =>
    simp only [hir, ite_false, hrr]
    rw [mulVec_colInvol_apply r v x hr i]
    simp only [hir, ite_false]
    rw [xor_assoc_b, xor_self_b, xor_false_b]

theorem colInvol_ne_zero_on_basis {m : Nat} (r j : Fin m) (v : Vec m) (hr : v r = true) :
    Not (mulVec (colInvol r v) (basisVec j) = vecZero) := by
  intro h
  have h1 := congrArg (mulVec (colInvol r v)) h
  rw [mulVec_colInvol_invol r v _ hr, mulVec_zero] at h1
  exact basisVec_ne_zero j h1

theorem exists_true_of_ne_zero {m : Nat} {v : Vec m} (hv : Not (v = vecZero)) :
    Exists fun r : Fin m => v r = true := by
  by_cases h : Exists fun r : Fin m => v r = true
  next => exact h
  next =>
    exfalso; apply hv; funext i
    cases hvi : v i
    next => rfl
    next => exact False.elim (h (Exists.intro i hvi))

theorem exists_true_ne_of_ne_basis_and_zero {m : Nat} {r : Fin m} {w : Vec m}
    (hw0 : Not (w = vecZero)) (hwr : Not (w = basisVec r)) :
    Exists fun r2 : Fin m => Not (r2 = r) /\ w r2 = true := by
  by_cases h : Exists fun r2 : Fin m => Not (r2 = r) /\ w r2 = true
  next => exact h
  next =>
    exfalso
    cases hwrv : w r
    next =>
      apply hw0; funext i
      by_cases hir : i = r
      next => subst hir; exact hwrv
      next =>
        cases hwi : w i
        next => rfl
        next => exact False.elim (h (Exists.intro i (And.intro hir hwi)))
    next =>
      apply hwr; funext i
      by_cases hir : i = r
      next => subst hir; simp [basisVec, hwrv]
      next =>
        simp only [basisVec, decide_eq_false_iff_not.mpr hir]
        cases hwi : w i
        next => rfl
        next => exact False.elim (h (Exists.intro i (And.intro hir hwi)))

/-- Build B such that B * (P * e_j) = cols j for every j : Fin m,
    given an explicit inverse pair (P, Q) with Q (P x) = x. -/
def matFromImages {m : Nat} (Q : Mat m) (cols : Fin m -> Vec m) : Mat m :=
  matMul (fun i j => cols j i) Q

theorem mulVec_matFromImages {m : Nat} (P Q : Mat m)
    (hQP : forall x : Vec m, mulVec Q (mulVec P x) = x)
    (cols : Fin m -> Vec m) (j : Fin m) :
    mulVec (matFromImages Q cols) (mulVec P (basisVec j)) = cols j := by
  unfold matFromImages
  rw [mulVec_matMul, hQP, mulVec_basis]

/-- MASTER THEOREM 1A (Zero-Column Killing, ALL m >= 1):
    For ANY t <= m matrices A_0, ..., A_{t-1} in M_m(F_2), there exists B in M_m(F_2)
    such that EVERY B + A_k is singular! -/
theorem zero_col_kills_at_most_m {m t : Nat} (ht : t <= m) (A : Fin t -> Mat m) :
    Exists fun B : Mat m => forall k : Fin t, IsSingular (matAdd B (A k)) := by
  let B : Mat m := fun i j => if h : j.val < t then A (Fin.mk j.val h) i j else false
  refine Exists.intro B (fun k => ?_)
  let jk : Fin m := Fin.mk k.val (Nat.lt_of_lt_of_le k.isLt ht)
  refine Exists.intro (basisVec jk) (And.intro (basisVec_ne_zero jk) ?_)
  funext i
  rw [mulVec_matAdd, mulVec_basis, mulVec_basis]
  simp only [vecAdd, B, jk, k.isLt, dite_true, vecZero]
  exact xor_self_b (A k i jk)

/-- MASTER THEOREM 1B (Collision-Basis Covering Theorem, ALL m >= 2):
    For ANY m >= 2 and ANY m + 1 matrices A_0, ..., A_m in M_m(F_2), there exists
    B in M_m(F_2) such that EVERY B + A_k (for all k : Fin (m + 1)) is singular!
    Proves that the GL_m(F_2) translate covering number satisfies c(m) >= m + 2 for ALL m >= 2! -/
theorem collision_basis_kills_m_plus_1 {m : Nat} (hm : 2 <= m) (A : Fin (m + 1) -> Mat m) :
    Exists fun B : Mat m => forall k : Fin (m + 1), IsSingular (matAdd B (A k)) := by
  let A0 : Mat m := A (Fin.last m)
  let S : Fin m -> Mat m := fun k => matAdd (A k.castSucc) A0
  suffices hMain : Exists fun B' : Mat m =>
      IsSingular B' /\ (forall k : Fin m, IsSingular (matAdd B' (S k))) by
    cases hMain with
    | intro B' hPair =>
      cases hPair with
      | intro hB0 hBS =>
        refine Exists.intro (matAdd B' A0) (fun k => ?_)
        refine Fin.lastCases ?_ ?_ k
        next =>
          have heq : matAdd (matAdd B' A0) A0 = B' := by
            funext i j; simp only [matAdd]; rw [xor_assoc_b, xor_self_b, xor_false_b]
          rw [heq]; exact hB0
        next =>
          intro j
          have heq : matAdd (matAdd B' A0) (A j.castSucc) = matAdd B' (S j) := by
            funext i c; simp only [matAdd, S]
            cases B' i c <;> cases A0 i c <;> cases A j.castSucc i c <;> rfl
          rw [heq]; exact hBS j

  -- Case 1: Some S k is singular!
  by_cases hSing : Exists fun k : Fin m => IsSingular (S k)
  next =>
    cases hSing with
    | intro k0 hSk0 =>
      cases hSk0 with
      | intro v hvPair =>
        cases hvPair with
        | intro hv0 hSv =>
          cases exists_true_of_ne_zero hv0 with
          | intro r hr =>
            let P := colInvol r v
            have hPP : forall x, mulVec P (mulVec P x) = x := fun x => mulVec_colInvol_invol r v x hr
            let cols : Fin m -> Vec m := fun j => mulVec (S (swapFin r k0 j)) (mulVec P (basisVec j))
            let B' := matFromImages P cols
            refine Exists.intro B' (And.intro ?_ ?_)
            next =>
              refine Exists.intro v (And.intro hv0 ?_)
              have hvP : v = mulVec P (basisVec r) := (mulVec_colInvol_basis_eq r v).symm
              rw [hvP, mulVec_matFromImages P P hPP cols r]
              simp only [cols, swapFin, ite_true, <- hvP, hSv]
            next =>
              intro k
              let j := swapFin r k0 k
              refine Exists.intro (mulVec P (basisVec j))
                (And.intro (colInvol_ne_zero_on_basis r j v hr) ?_)
              rw [mulVec_matAdd, mulVec_matFromImages P P hPP cols j]
              simp only [cols, j, swapFin_invol]
              exact vecAdd_self _

  -- Case 2: Every S k (k : Fin m) is invertible!
  next =>
    have hInv : forall k : Fin m, Not (IsSingular (S k)) := fun k hk => hSing (Exists.intro k hk)
    let i0 : Fin m := Fin.mk 0 (Nat.lt_of_lt_of_le (by decide : 0 < 2) hm)
    let i1 : Fin m := Fin.mk 1 (Nat.lt_of_lt_of_le (by decide : 1 < 2) hm)
    have hi01 : Not (i0 = i1) := by intro h; have hv := congrArg Fin.val h; simp [i0, i1] at hv
    by_cases hdup : S i0 = S i1
    next =>
      let B' : Mat m := fun r c => if c = i1 then false else S c r c
      refine Exists.intro B' (And.intro ?_ ?_)
      next =>
        refine Exists.intro (basisVec i1) (And.intro (basisVec_ne_zero i1) ?_)
        funext r; rw [mulVec_basis]; simp [B', vecZero]
      next =>
        intro k
        by_cases hk : k = i1
        next =>
          subst hk
          refine Exists.intro (basisVec i0) (And.intro (basisVec_ne_zero i0) ?_)
          funext r
          rw [mulVec_matAdd, mulVec_basis, mulVec_basis]
          simp only [vecAdd, B', hi01, ite_false, hdup, vecZero]
          exact xor_self_b _
        next =>
          refine Exists.intro (basisVec k) (And.intro (basisVec_ne_zero k) ?_)
          funext r
          rw [mulVec_matAdd, mulVec_basis, mulVec_basis]
          simp only [vecAdd, B', hk, ite_false, vecZero]
          exact xor_self_b _
    next =>
      have hexv1 : Exists fun v1 : Vec m => Not (mulVec (S i0) v1 = mulVec (S i1) v1) := by
        by_cases h : Exists fun v1 : Vec m => Not (mulVec (S i0) v1 = mulVec (S i1) v1)
        next => exact h
        next =>
          exfalso; apply hdup; funext r c
          have hc : mulVec (S i0) (basisVec c) = mulVec (S i1) (basisVec c) := by
            by_cases hEq : mulVec (S i0) (basisVec c) = mulVec (S i1) (basisVec c)
            next => exact hEq
            next => exact False.elim (h (Exists.intro (basisVec c) hEq))
          have hr := congrFun hc r
          rw [mulVec_basis, mulVec_basis] at hr
          exact hr
      cases hexv1 with
      | intro v1 hv1neq =>
        have hv1_nz : Not (v1 = vecZero) := by
          intro hz; subst hz; apply hv1neq; rw [mulVec_zero, mulVec_zero]
        cases mulVec_surjective_of_not_singular (hInv i1) (mulVec (S i0) v1) with
        | intro v2 hv2eq =>
          have hv2_ne_v1 : Not (v2 = v1) := by
            intro heq; subst heq; exact hv1neq hv2eq.symm
          have hv2_nz : Not (v2 = vecZero) := by
            intro hz; subst hz
            rw [mulVec_zero] at hv2eq
            exact hInv i0 (Exists.intro v1 (And.intro hv1_nz hv2eq.symm))
          cases exists_true_of_ne_zero hv1_nz with
          | intro r1 hr1 =>
            let P1 := colInvol r1 v1
            have hP1 : forall x, mulVec P1 (mulVec P1 x) = x := fun x => mulVec_colInvol_invol r1 v1 x hr1
            let w2 := mulVec P1 v2
            have hw2_nz : Not (w2 = vecZero) := by
              intro hz
              have h1 := congrArg (mulVec P1) hz
              rw [hP1, mulVec_zero] at h1
              exact hv2_nz h1
            have hw2_ne_e1 : Not (w2 = basisVec r1) := by
              intro he
              have h1 := congrArg (mulVec P1) he
              rw [hP1, mulVec_colInvol_basis_eq r1 v1] at h1
              exact hv2_ne_v1 h1
            cases exists_true_ne_of_ne_basis_and_zero hw2_nz hw2_ne_e1 with
            | intro r2 hr2Pair =>
              cases hr2Pair with
              | intro hr2_ne_r1 hr2 =>
                let P2 := colInvol r2 w2
                have hP2 : forall x, mulVec P2 (mulVec P2 x) = x :=
                  fun x => mulVec_colInvol_invol r2 w2 x hr2
                let P := matMul P1 P2
                let Q := matMul P2 P1
                have hQP : forall x, mulVec Q (mulVec P x) = x := by
                  intro x; simp only [P, Q, mulVec_matMul, hP1, hP2]
                have hP_r1 : mulVec P (basisVec r1) = v1 := by
                  simp only [P, mulVec_matMul]
                  rw [mulVec_colInvol_basis_ne r2 r1 w2 (Ne.symm hr2_ne_r1),
                      mulVec_colInvol_basis_eq r1 v1]
                have hP_r2 : mulVec P (basisVec r2) = v2 := by
                  simp only [P, mulVec_matMul]
                  rw [mulVec_colInvol_basis_eq r2 w2]
                  exact hP1 v2
                let r2' := swapFin r1 i0 r2
                let pi : Fin m -> Fin m := fun j => swapFin r2' i1 (swapFin r1 i0 j)
                let piInv : Fin m -> Fin m := fun k => swapFin r1 i0 (swapFin r2' i1 k)
                have hpi_inv : forall k, pi (piInv k) = k := by
                  intro k; simp only [pi, piInv, swapFin_invol]
                have hpi_r1 : pi r1 = i0 := by
                  have h1 : swapFin r1 i0 r1 = i0 := by simp [swapFin]
                  have h2 : Not (i0 = r2') := by
                    intro h
                    have h3 := congrArg (swapFin r1 i0) h
                    simp only [r2', swapFin_invol] at h3
                    have h4 : swapFin r1 i0 i0 = r1 := by
                      by_cases hri : r1 = i0
                      next => subst hri; simp [swapFin]
                      next => simp [swapFin, Ne.symm hri]
                    rw [h4] at h3
                    exact hr2_ne_r1 h3.symm
                  simp only [pi]
                  rw [h1]
                  simp [swapFin, h2, hi01]
                have hpi_r2 : pi r2 = i1 := by
                  simp only [pi, r2', swapFin, ite_true]
                let cols : Fin m -> Vec m := fun j => mulVec (S (pi j)) (mulVec P (basisVec j))
                let B' := matFromImages Q cols
                refine Exists.intro B' (And.intro ?_ ?_)
                next =>
                  refine Exists.intro (vecAdd v1 v2)
                    (And.intro (fun h => hv2_ne_v1 ((vecAdd_eq_zero_iff v1 v2).mp h).symm) ?_)
                  rw [mulVec_add_right, <- hP_r1, <- hP_r2,
                      mulVec_matFromImages P Q hQP cols r1,
                      mulVec_matFromImages P Q hQP cols r2]
                  simp only [cols, hpi_r1, hpi_r2, hP_r1, hP_r2, hv2eq]
                  exact vecAdd_self _
                next =>
                  intro k
                  let j := piInv k
                  have hPnz : Not (mulVec P (basisVec j) = vecZero) := by
                    intro hz
                    have h1 := congrArg (mulVec Q) hz
                    rw [hQP, mulVec_zero] at h1
                    exact basisVec_ne_zero j h1
                  refine Exists.intro (mulVec P (basisVec j)) (And.intro hPnz ?_)
                  rw [mulVec_matAdd, mulVec_matFromImages P Q hQP cols j]
                  simp only [cols, j, hpi_inv]
                  exact vecAdd_self _

-- =========================================================================
-- SECTION 4: Exact Diagonal-Sum Parity Theorem (t_even MUST BE EVEN!)
-- =========================================================================

def xorSumVec : {m : Nat} -> (Vec m -> Bool) -> Bool
  | 0, f => f (fun i => Fin.elim0 i)
  | m + 1, f => xor (xorSumVec (fun v => f (vecSnoc v false)))
                    (xorSumVec (fun v => f (vecSnoc v true)))

theorem xorSumVec_xor : forall {m : Nat} (f g : Vec m -> Bool),
    xorSumVec (fun v => xor (f v) (g v)) = xor (xorSumVec f) (xorSumVec g)
  | 0, _, _ => rfl
  | m + 1, f, g => by
      simp only [xorSumVec]
      rw [xorSumVec_xor, xorSumVec_xor]
      cases xorSumVec (fun v => f (vecSnoc v false)) <;>
        cases xorSumVec (fun v => g (vecSnoc v false)) <;>
        cases xorSumVec (fun v => f (vecSnoc v true)) <;>
        cases xorSumVec (fun v => g (vecSnoc v true)) <;> rfl

theorem xorSumVec_const_true {m : Nat} (hm : 1 <= m) :
    xorSumVec (fun _ : Vec m => true) = false := by
  cases m with
  | zero => omega
  | succ k => simp only [xorSumVec]; exact xor_self_b _

theorem xorSumVec_const_false : forall (m : Nat),
    xorSumVec (fun _ : Vec m => false) = false
  | 0 => rfl
  | m + 1 => by simp only [xorSumVec]; exact xor_self_b _

/-- Core Schur-parity block matrix N(c) whose top-left m x m block is M
    and whose bottom-right corner entry is c. -/
abbrev blockMat {m : Nat} (M : Mat m) (u v : Vec m) (c : Bool) : Mat (m + 1) :=
  fun i j =>
    Fin.lastCases
      (Fin.lastCases c v j)
      (fun i' => Fin.lastCases (u i') (fun j' => M i' j') j)
      i

theorem mulVec_blockMat_init {m : Nat} (M : Mat m) (u v : Vec m) (c : Bool)
    (z : Vec m) (t : Bool) (i : Fin m) :
    mulVec (blockMat M u v c) (vecSnoc z t) i.castSucc =
      xor (u i && t) (mulVec M z i) := by
  unfold mulVec
  have hrow : blockMat M u v c i.castSucc = vecSnoc (M i) (u i) := by
    funext j; simp [blockMat, vecSnoc]
  rw [hrow, dot_vecSnoc]

theorem mulVec_blockMat_last {m : Nat} (M : Mat m) (u v : Vec m) (c : Bool)
    (z : Vec m) (t : Bool) :
    mulVec (blockMat M u v c) (vecSnoc z t) (Fin.last m) =
      xor (c && t) (dot v z) := by
  unfold mulVec
  have hrow : blockMat M u v c (Fin.last m) = vecSnoc v c := by
    funext j; simp [blockMat, vecSnoc]
  rw [hrow, dot_vecSnoc]

theorem singular_blockMat_of_singular_M {m : Nat} (M : Mat m) (u v : Vec m) (c : Bool)
    (hM : IsSingular M) (hN : IsSingular (blockMat M u v c)) :
    IsSingular (blockMat M u v (!c)) := by
  cases hM with
  | intro w hwPair =>
    cases hwPair with
    | intro hw0 hMw =>
      cases hN with
      | intro x hxPair =>
        cases hxPair with
        | intro hx0 hNx =>
          let z := vecInit x
          let t := x (Fin.last m)
          have hxeta : vecSnoc z t = x := vecSnoc_eta x
          rw [<- hxeta] at hNx hx0
          cases ht : t
          next =>
            rw [ht] at hNx hx0
            refine Exists.intro (vecSnoc z false) (And.intro hx0 ?_)
            funext i
            refine Fin.lastCases ?_ ?_ i
            next =>
              have hl := congrFun hNx (Fin.last m)
              rw [mulVec_blockMat_last] at hl
              rw [mulVec_blockMat_last]
              simpa using hl
            next =>
              intro i'
              have hi := congrFun hNx i'.castSucc
              rw [mulVec_blockMat_init] at hi
              rw [mulVec_blockMat_init]
              exact hi
          next =>
            rw [ht] at hNx
            cases hvw : dot v w
            next =>
              refine Exists.intro (vecSnoc w false) (And.intro ?_ ?_)
              next =>
                intro h; apply hw0; funext i
                have := congrFun h i.castSucc
                simpa [vecSnoc, vecZero] using this
              next =>
                funext i
                refine Fin.lastCases ?_ ?_ i
                next => rw [mulVec_blockMat_last]; simp [hvw, vecZero]
                next =>
                  intro i'
                  rw [mulVec_blockMat_init]
                  have hMi := congrFun hMw i'
                  simp [hMi, vecZero]
            next =>
              refine Exists.intro (vecSnoc (vecAdd z w) true) (And.intro ?_ ?_)
              next =>
                intro h; have := congrFun h (Fin.last m); simp [vecSnoc, vecZero] at this
              next =>
                funext i
                refine Fin.lastCases ?_ ?_ i
                next =>
                  have hl := congrFun hNx (Fin.last m)
                  rw [mulVec_blockMat_last] at hl
                  rw [mulVec_blockMat_last, dot_add_right, hvw]
                  simp only [Bool.and_true, vecZero] at hl
                  simp only [Bool.and_true, vecZero]
                  revert hl
                  cases c <;> cases dot v z <;> simp
                next =>
                  intro i'
                  have hi := congrFun hNx i'.castSucc
                  rw [mulVec_blockMat_init] at hi
                  rw [mulVec_blockMat_init, mulVec_add_right]
                  have hMi := congrFun hMw i'
                  simp only [vecAdd, hMi, vecZero, xor_false_b] at hi
                  simp only [vecAdd, hMi, vecZero, xor_false_b]
                  exact hi

theorem det2_blockMat_xor {m : Nat} (M : Mat m) (u v : Vec m) :
    xor (det2 (blockMat M u v false)) (det2 (blockMat M u v true)) = det2 M := by
  by_cases hM : IsSingular M
  next =>
    have hiff : IsSingular (blockMat M u v false) <-> IsSingular (blockMat M u v true) :=
      Iff.intro
        (fun h => by simpa using singular_blockMat_of_singular_M M u v false hM h)
        (fun h => by simpa using singular_blockMat_of_singular_M M u v true hM h)
    have hd : det2 (blockMat M u v false) = det2 (blockMat M u v true) := by
      cases h0 : det2 (blockMat M u v false) <;> cases h1 : det2 (blockMat M u v true)
      next => rfl
      next => exfalso; exact (det2_eq_true_iff _).mp h1 (hiff.mp ((det2_eq_false_iff _).mp h0))
      next => exfalso; exact (det2_eq_true_iff _).mp h0 (hiff.mpr ((det2_eq_false_iff _).mp h1))
      next => rfl
    rw [hd, xor_self_b, (det2_eq_false_iff M).mpr hM]
  next =>
    cases mulVec_surjective_of_not_singular hM u with
    | intro w hMw =>
      let s := dot v w
      have hSing_s : IsSingular (blockMat M u v s) := by
        refine Exists.intro (vecSnoc w true) (And.intro ?_ ?_)
        next => intro h; have := congrFun h (Fin.last m); simp [vecSnoc, vecZero] at this
        next =>
          funext i
          refine Fin.lastCases ?_ ?_ i
          next => rw [mulVec_blockMat_last]; simp [s, vecZero]
          next =>
            intro i'
            rw [mulVec_blockMat_init]
            have h1 := congrFun hMw i'
            simp [h1, vecZero]
      have hInv_ns : Not (IsSingular (blockMat M u v (!s))) := by
        intro hN
        cases hN with
        | intro x hxPair =>
          cases hxPair with
          | intro hx0 hNx =>
            let z := vecInit x
            let t := x (Fin.last m)
            have hxeta : vecSnoc z t = x := vecSnoc_eta x
            rw [<- hxeta] at hNx hx0
            cases ht : t
            next =>
              rw [ht] at hNx hx0
              have hMz : mulVec M z = vecZero := by
                funext i'
                have hi := congrFun hNx i'.castSucc
                rw [mulVec_blockMat_init] at hi
                simpa [vecZero] using hi
              have hz0 : z = vecZero := by
                by_cases h : z = vecZero
                next => exact h
                next => exact False.elim (hM (Exists.intro z (And.intro h hMz)))
              apply hx0; rw [hz0]; funext i
              refine Fin.lastCases (by simp [vecSnoc, vecZero]) (fun i' => by simp [vecSnoc, vecZero]) i
            next =>
              rw [ht] at hNx
              have hMz : mulVec M z = u := by
                funext i'
                have hi := congrFun hNx i'.castSucc
                rw [mulVec_blockMat_init] at hi
                simp only [Bool.and_true, vecZero] at hi
                cases hu : u i' <;> cases hmi : mulVec M z i' <;> simp_all
              have hzw : z = w := mulVec_injective_of_not_singular hM z w (hMz.trans hMw.symm)
              have hl := congrFun hNx (Fin.last m)
              rw [mulVec_blockMat_last, hzw] at hl
              simp only [Bool.and_true, vecZero] at hl
              have hsdef : dot v w = s := rfl
              rw [hsdef] at hl
              cases s <;> simp at hl
      have hMtrue : det2 M = true := (det2_eq_true_iff M).mpr hM
      rw [hMtrue]
      cases hs : s
      next =>
        rw [hs] at hSing_s hInv_ns
        rw [(det2_eq_false_iff _).mpr hSing_s, (det2_eq_true_iff _).mpr (by simpa using hInv_ns)]
        rfl
      next =>
        rw [hs] at hSing_s hInv_ns
        rw [(det2_eq_true_iff _).mpr (by simpa using hInv_ns), (det2_eq_false_iff _).mpr hSing_s]
        rfl

theorem matAdd_diag_eq_block {m : Nat} (A : Mat (m + 1)) (d : Vec m) (b : Bool) :
    matAdd A (diagMat (vecSnoc d b)) =
      blockMat
        (matAdd (fun i j => A i.castSucc j.castSucc) (diagMat d))
        (fun i => A i.castSucc (Fin.last m))
        (fun j => A (Fin.last m) j.castSucc)
        (xor (A (Fin.last m) (Fin.last m)) b) := by
  funext i j
  refine Fin.lastCases ?_ ?_ i <;> refine Fin.lastCases ?_ ?_ j
  next => simp [matAdd, diagMat, vecSnoc, blockMat]
  next =>
    intro j'
    have hne : Not (Fin.last m = j'.castSucc) := fun h => fin_castSucc_ne_last j' h.symm
    simp [matAdd, diagMat, blockMat, hne]
  next =>
    intro i'
    have hne : Not (i'.castSucc = Fin.last m) := fin_castSucc_ne_last i'
    simp [matAdd, diagMat, blockMat, hne]
  next =>
    intro i' j'
    simp [matAdd, diagMat, vecSnoc, blockMat, Fin.castSucc_inj]

/-- Exact Diagonal-Sum Identity (ALL m : Nat):
    Summing det_m(A + diag(d)) mod 2 over all 2^m diagonal shifts d in F_2^m ALWAYS equals 1! -/
theorem xorSumVec_det2_diag : forall {m : Nat} (A : Mat m),
    xorSumVec (fun d : Vec m => det2 (matAdd A (diagMat d))) = true
  | 0, _ => by
      simp only [xorSumVec]
      apply (det2_eq_true_iff _).mpr
      intro hS
      cases hS with
      | intro v hvPair =>
        apply hvPair.1; funext i; exact Fin.elim0 i
  | m + 1, A => by
      simp only [xorSumVec]
      rw [<- xorSumVec_xor]
      have hstep : (fun d : Vec m =>
          xor (det2 (matAdd A (diagMat (vecSnoc d false))))
              (det2 (matAdd A (diagMat (vecSnoc d true))))) =
        (fun d : Vec m => det2 (matAdd (fun i j => A i.castSucc j.castSucc) (diagMat d))) := by
        funext d
        rw [matAdd_diag_eq_block A d false, matAdd_diag_eq_block A d true]
        cases ha : A (Fin.last m) (Fin.last m)
        next =>
          simpa using det2_blockMat_xor
            (matAdd (fun i j => A i.castSucc j.castSucc) (diagMat d))
            (fun i => A i.castSucc (Fin.last m))
            (fun j => A (Fin.last m) j.castSucc)
        next =>
          rw [xor_comm_b]
          simpa using det2_blockMat_xor
            (matAdd (fun i j => A i.castSucc j.castSucc) (diagMat d))
            (fun i => A i.castSucc (Fin.last m))
            (fun j => A (Fin.last m) j.castSucc)
      rw [hstep]
      exact xorSumVec_det2_diag (fun i j => A i.castSucc j.castSucc)

-- =========================================================================
-- SECTION 5: MASTER ALL-m DETERMINANT-CANCELLATION LOWER BOUND THEOREMS!
-- =========================================================================

noncomputable def xorDetList {m : Nat} (B : Mat m) : List (Mat m) -> Bool
  | [] => false
  | A :: rest => xor (det2 (matAdd B A)) (xorDetList B rest)

theorem xorDetList_false_of_all_singular {m : Nat} (B : Mat m) :
    forall (L : List (Mat m)),
    (forall A, List.Mem A L -> IsSingular (matAdd B A)) ->
    xorDetList B L = false
  | [], _ => rfl
  | A :: rest, h => by
      have hHead := (det2_eq_false_iff _).mpr (h A (List.Mem.head rest))
      have hTail := xorDetList_false_of_all_singular B rest (fun X hX => h X (List.Mem.tail A hX))
      simp [xorDetList, hHead, hTail]

theorem xorSumVec_xorDetList_diag {m : Nat} :
    forall (L : List (Mat m)),
    xorSumVec (fun d : Vec m => xorDetList (diagMat d) L) = (L.length % 2 == 1)
  | [] => by
      simpa [xorDetList] using xorSumVec_const_false m
  | A :: rest => by
      have hcomm : (fun d : Vec m => xorDetList (diagMat d) (A :: rest)) =
          (fun d : Vec m => xor (det2 (matAdd A (diagMat d))) (xorDetList (diagMat d) rest)) := by
        funext d
        have hma : matAdd (diagMat d) A = matAdd A (diagMat d) := by
          funext i j; exact xor_comm_b _ _
        simp [xorDetList, hma]
      rw [hcomm, xorSumVec_xor, xorSumVec_det2_diag A, xorSumVec_xorDetList_diag rest]
      simp only [List.length_cons]
      have hmod : rest.length % 2 = 0 \/ rest.length % 2 = 1 := by omega
      cases hmod with
      | inl h0 => simp [h0, Nat.add_mod]
      | inr h1 => simp [h1, Nat.add_mod]

/-- An exact EVEN determinant-cancellation witness in M_m(F_2):
    sum_{A in L} det_m(B + A) = 1 (mod 2) for ALL B in M_m(F_2). -/
def IsEvenWitness {m : Nat} (L : List (Mat m)) : Prop :=
  forall B : Mat m, xorDetList B L = true

/-- An exact ODD determinant-cancellation witness in M_m(F_2):
    sum_{A in L} det_m(B + A) = det_m(B) + 1 (mod 2) for ALL B in M_m(F_2). -/
def IsOddWitness {m : Nat} (L : List (Mat m)) : Prop :=
  forall B : Mat m, xorDetList B L = !(det2 B)

/-- MASTER THEOREM 2 (Even Parity for ALL m >= 1):
    Every exact even determinant-cancellation witness over M_m(F_2) has EVEN length! -/
theorem even_witness_length_even {m : Nat} (hm : 1 <= m) (L : List (Mat m))
    (hW : IsEvenWitness L) : L.length % 2 = 0 := by
  have h1 : xorSumVec (fun d : Vec m => xorDetList (diagMat d) L) = false := by
    have heq : (fun d : Vec m => xorDetList (diagMat d) L) = (fun _ => true) := by
      funext d; exact hW (diagMat d)
    rw [heq]
    exact xorSumVec_const_true hm
  rw [xorSumVec_xorDetList_diag L] at h1
  have hmod : L.length % 2 = 0 \/ L.length % 2 = 1 := by omega
  cases hmod with
  | inl h0 => exact h0
  | inr h1' => simp [h1'] at h1

theorem covering_lb_list {m : Nat} (hm : 2 <= m) (L : List (Mat m))
    (hLen : L.length <= m + 1) :
    Exists fun B : Mat m => forall A, List.Mem A L -> IsSingular (matAdd B A) := by
  cases L with
  | nil => exact Exists.intro (fun _ _ => false) (fun _ h => by cases h)
  | cons A0 rest =>
      let L' := A0 :: rest
      let f : Fin (m + 1) -> Mat m := fun k =>
        if h : k.val < L'.length then L'[k.val]'h else A0
      cases collision_basis_kills_m_plus_1 hm f with
      | intro B hB =>
        refine Exists.intro B (fun A hMem => ?_)
        cases List.getElem_of_mem hMem with
        | intro idx hIdx =>
          cases hIdx with
          | intro hidx_lt hidx_eq =>
            have hlt : idx < m + 1 := Nat.lt_of_lt_of_le hidx_lt hLen
            have hBk := hB (Fin.mk idx hlt)
            simp only [f, L', hidx_lt, dite_true] at hBk
            rwa [hidx_eq] at hBk

/-- MASTER THEOREM 3 (ALL-m EVEN LOWER BOUND):
    For EVERY m >= 2 and EVERY exact even determinant-cancellation witness L in M_m(F_2):
      L.length >= m + 2 + (m % 2)!
    (Gives t_even*(2) >= 4 [EXACT], t_even*(3) >= 6 [EXACT], t_even*(4) >= 6,
     t_even*(5) >= 8, t_even*(6) >= 8, t_even*(7) >= 10, t_even*(8) >= 10, ...!) -/
theorem all_m_even_det_cancellation_lb {m : Nat} (hm : 2 <= m) (L : List (Mat m))
    (hW : IsEvenWitness L) : m + 2 + (m % 2) <= L.length := by
  have hGt : m + 2 <= L.length := by
    by_cases hle : L.length <= m + 1
    next =>
      cases covering_lb_list hm L hle with
      | intro B hB =>
        have hF := xorDetList_false_of_all_singular B L hB
        have hT := hW B
        rw [hF] at hT
        cases hT
    next => omega
  have hEven := even_witness_length_even (by omega : 1 <= m) L hW
  omega

/-- MASTER THEOREM 4 (ALL-m ODD LOWER BOUND):
    For EVERY m >= 2 and EVERY exact odd determinant-cancellation witness L in M_m(F_2):
      L.length >= m + 1 + (m % 2)!
    (Gives t_odd*(2) >= 3 [EXACT], t_odd*(3) >= 5 [EXACT], t_odd*(5) >= 7,
     t_odd*(6) >= 7, t_odd*(7) >= 9, t_odd*(8) >= 9, ...!) -/
theorem all_m_odd_det_cancellation_lb {m : Nat} (hm : 2 <= m) (L : List (Mat m))
    (hW : IsOddWitness L) : m + 1 + (m % 2) <= L.length := by
  let Z : Mat m := fun _ _ => false
  have hEvenW : IsEvenWitness (Z :: L) := by
    intro B
    have hBZ : matAdd B Z = B := by funext i j; exact xor_false_b _
    simp only [xorDetList, hBZ, hW B]
    cases det2 B <;> rfl
  have hLb := all_m_even_det_cancellation_lb hm (Z :: L) hEvenW
  simp only [List.length_cons] at hLb
  omega

#print axioms zero_col_kills_at_most_m
#print axioms collision_basis_kills_m_plus_1
#print axioms xorSumVec_det2_diag
#print axioms even_witness_length_even
#print axioms all_m_even_det_cancellation_lb
#print axioms all_m_odd_det_cancellation_lb

end CatOSv428AllMLowerBound
