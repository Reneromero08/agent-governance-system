-- CatOS v4.30: Asymptotic (2 - o(1)) m All-m Formal Lower Bound on Exact F_2 Determinant Cancellation
-- Pure Core Lean 4.37.1 (ZERO Mathlib, ZERO sorry, ZERO native_decide, ZERO bv_decide!)
-- Only standard Lean axioms: [propext, Classical.choice, Quot.sound].
--
-- Proves for EVERY natural number m >= 1 via pure elementary F_2 linear algebra,
-- finite Pigeonhole, and strong induction on m:
--   1. `safe_bound_kills_all`:
--        For ANY function K : Nat -> Nat satisfying `SafeBound K`, ANY m >= 1,
--        and ANY list L of <= K m matrices in M_m(F_2), there exists a common trap
--        shift B in M_m(F_2) making EVERY shift B + A (A in L) singular.
--        Hence the GL_m(F_2) translate covering number satisfies c(m; F_2) >= K m + 1.
--   2. `all_m_even_lb_slope_family` (Asymptotic (2 - o(1)) m Lower Bound):
--        For EVERY integer s >= 2 and EVERY m >= 1:
--          c(m; F_2)      >= max ((3 * m) / 2) (2 * m - m / s - 2 ^ (s - 1)) + 1
--          t_even*(m; F_2) >= evenCeil (max ((3 * m) / 2) (2 * m - m / s - 2 ^ (s - 1)) + 1)
--        Doubling CatOS v4.28's asymptotic slope from 1.0 * m to (2 - o(1)) * m!
--   3. `safeBound_KRecord` (Exact Recurrence Sealing m = 2, 3, 4 + New Records m = 5..32):
--        - m = 2:  t_odd* >= 3,  t_even* >= 4   [EXACT]
--        - m = 3:  t_odd* >= 5,  t_even* >= 6   [EXACT]
--        - m = 4:  t_odd* >= 7,  t_even* >= 8   [EXACT -- ZERO bv_decide, ZERO brute force!]
--        - m = 5:  t_odd* >= 9,  t_even* >= 10  [NEW RECORD -- eliminates t = 7, 8!]
--        - m = 6:  t_odd* >= 9,  t_even* >= 10  [+2 over v4.28]
--        - m = 7:  t_odd* >= 11, t_even* >= 12  [+2 over v4.28]
--        - m = 8:  t_odd* >= 13, t_even* >= 14  [+4 over v4.28]
--        - m = 16: t_odd* >= 27, t_even* >= 28  [+10 over v4.28]
--        - m = 32: t_odd* >= 57, t_even* >= 58  [+24 over v4.28]

namespace CatOSv430AllM2MLowerBound

-- =========================================================================
-- SECTION 1: F_2 Vectors, Matrices, Dot Product & Span Maps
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

def spanMap {m : Nat} : {r : Nat} -> (Fin r -> Vec m) -> Vec r -> Vec m
  | 0, _, _ => vecZero
  | r + 1, W, c =>
      vecAdd (cond (c (Fin.last r)) (W (Fin.last r)) vecZero)
             (spanMap (fun i => W i.castSucc) (vecInit c))

noncomputable def decEq {alpha : Type} (a b : alpha) : Bool :=
  @decide (a = b) (Classical.propDecidable _)

theorem decEq_true_iff {alpha : Type} (a b : alpha) : decEq a b = true <-> a = b := by
  unfold decEq
  by_cases h : a = b
  next => simp [h]
  next => simp [h]

theorem decEq_false_iff {alpha : Type} (a b : alpha) : decEq a b = false <-> Not (a = b) := by
  unfold decEq
  by_cases h : a = b
  next => simp [h]
  next => simp [h]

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

theorem vecAdd_assoc {m : Nat} (u v w : Vec m) :
    vecAdd (vecAdd u v) w = vecAdd u (vecAdd v w) := by
  funext i; exact xor_assoc_b (u i) (v i) (w i)

theorem vecAdd_zero_right {m : Nat} (u : Vec m) : vecAdd u vecZero = u := by
  funext i; exact xor_false_b (u i)

theorem vecAdd_zero_left {m : Nat} (u : Vec m) : vecAdd vecZero u = u := by
  funext i; exact false_xor_b (u i)

theorem vecAdd_cancel_left {m : Nat} (a u v : Vec m) :
    vecAdd a u = vecAdd a v -> u = v := by
  intro h
  have h1 := congrArg (vecAdd a) h
  rw [<- vecAdd_assoc, <- vecAdd_assoc, vecAdd_self, vecAdd_zero_left, vecAdd_zero_left] at h1
  exact h1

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
  have h1 : vecInit (vecSnoc u a) = u := by funext i; simp
  have h2 : vecInit (vecSnoc v b) = v := by funext i; simp
  have h3 : vecSnoc u a (Fin.last m) = a := by simp
  have h4 : vecSnoc v b (Fin.last m) = b := by simp
  simp only [dot]
  rw [h1, h2, h3, h4]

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

theorem spanMap_zero : forall {m r : Nat} (W : Fin r -> Vec m), spanMap W vecZero = vecZero
  | _, 0, _ => rfl
  | _, r + 1, W => by
      simp only [spanMap]
      have hz0 : (vecZero : Vec (r + 1)) (Fin.last r) = false := rfl
      have hzi : vecInit (vecZero : Vec (r + 1)) = vecZero := rfl
      rw [hz0, hzi, Bool.cond_false, spanMap_zero, vecAdd_zero_left]

theorem cond_xor_vec {m : Nat} (a b : Bool) (v : Vec m) :
    cond (xor a b) v vecZero = vecAdd (cond a v vecZero) (cond b v vecZero) := by
  cases a <;> cases b <;> simp [vecAdd_self, vecAdd_zero_left, vecAdd_zero_right]

theorem spanMap_add : forall {m r : Nat} (W : Fin r -> Vec m) (a b : Vec r),
    spanMap W (vecAdd a b) = vecAdd (spanMap W a) (spanMap W b)
  | _, 0, _, _, _ => by simp [spanMap, vecAdd_self]
  | _, r + 1, W, a, b => by
      simp only [spanMap]
      have hinit : vecInit (vecAdd a b) = vecAdd (vecInit a) (vecInit b) := rfl
      have hlast : vecAdd a b (Fin.last r) = xor (a (Fin.last r)) (b (Fin.last r)) := rfl
      rw [hinit, hlast, cond_xor_vec, spanMap_add]
      funext i
      simp only [vecAdd]
      cases (cond (a (Fin.last r)) (W (Fin.last r)) vecZero) i <;>
        cases (cond (b (Fin.last r)) (W (Fin.last r)) vecZero) i <;>
        cases spanMap (fun j => W j.castSucc) (vecInit a) i <;>
        cases spanMap (fun j => W j.castSucc) (vecInit b) i <;> rfl

theorem spanMap_add_fn : forall {m r : Nat} (F G : Fin r -> Vec m) (c : Vec r),
    vecAdd (spanMap F c) (spanMap G c) = spanMap (fun j => vecAdd (F j) (G j)) c
  | _, 0, _, _, _ => by simp [spanMap, vecAdd_self]
  | _, r + 1, F, G, c => by
      simp only [spanMap]
      rw [<- spanMap_add_fn (fun j => F j.castSucc) (fun j => G j.castSucc) (vecInit c)]
      cases c (Fin.last r)
      next =>
        simp only [Bool.cond_false, vecAdd_zero_left]
      next =>
        simp only [Bool.cond_true]
        funext i; simp only [vecAdd]
        cases F (Fin.last r) i <;> cases G (Fin.last r) i <;>
          cases spanMap (fun j => F j.castSucc) (vecInit c) i <;>
          cases spanMap (fun j => G j.castSucc) (vecInit c) i <;> rfl

theorem spanMap_basis : forall {m r : Nat} (W : Fin r -> Vec m) (j : Fin r),
    spanMap W (basisVec j) = W j
  | _, 0, _, j => Fin.elim0 j
  | _, r + 1, W, j => by
      refine Fin.lastCases ?_ ?_ j
      next =>
        simp only [spanMap]
        have hl : basisVec (Fin.last r) (Fin.last r) = true := by simp [basisVec]
        have hz : vecInit (basisVec (Fin.last r)) = vecZero := by
          funext i; simp only [vecZero, basisVec, decide_eq_false_iff_not]; exact fin_castSucc_ne_last i
        rw [hl, Bool.cond_true, hz, spanMap_zero, vecAdd_zero_right]
      next =>
        intro k
        simp only [spanMap]
        have hl : basisVec k.castSucc (Fin.last r) = false := by
          simp only [basisVec, decide_eq_false_iff_not]; exact fun h => fin_castSucc_ne_last k h.symm
        have hi : vecInit (basisVec k.castSucc) = basisVec k := by
          funext i; simp only [basisVec, Fin.castSucc_inj]
        rw [hl, Bool.cond_false, hi, vecAdd_zero_left]
        exact spanMap_basis (fun i => W i.castSucc) k

theorem spanMap_snoc {m r : Nat} (W : Fin (r + 1) -> Vec m) (c : Vec r) (b : Bool) :
    spanMap W (vecSnoc c b) =
      vecAdd (cond b (W (Fin.last r)) vecZero) (spanMap (fun i => W i.castSucc) c) := by
  simp only [spanMap]
  have h1 : vecSnoc c b (Fin.last r) = b := by simp
  have h2 : vecInit (vecSnoc c b) = c := by funext i; simp
  rw [h1, h2]

theorem spanMap_vecSnoc_false : forall {k r : Nat} (F : Fin r -> Vec k) (c : Vec r),
    spanMap (fun i => vecSnoc (F i) false) c = vecSnoc (spanMap F c) false
  | _, 0, _, _ => by
      funext i
      refine Fin.lastCases (by simp [spanMap, vecZero]) (fun _ => by simp [spanMap, vecZero]) i
  | _, r + 1, F, c => by
      simp only [spanMap]
      rw [spanMap_vecSnoc_false (fun i => F i.castSucc) (vecInit c)]
      funext i
      refine Fin.lastCases ?_ ?_ i
      next =>
        cases c (Fin.last r) <;> simp [vecAdd, vecZero]
      next =>
        intro j
        cases c (Fin.last r) <;> simp [vecAdd, vecZero]

theorem spanMap_basisVec_id : forall {m : Nat} (x : Vec m),
    spanMap basisVec x = x
  | 0, x => by funext i; exact Fin.elim0 i
  | m + 1, x => by
      simp only [spanMap]
      have hfeq : (fun i : Fin m => (basisVec i.castSucc : Vec (m + 1))) =
          (fun i : Fin m => vecSnoc (basisVec i) false) := by
        funext i j
        refine Fin.lastCases ?_ ?_ j
        next =>
          simp only [vecSnoc, Fin.lastCases_last, basisVec, decide_eq_false_iff_not]
          exact fun h => fin_castSucc_ne_last i h.symm
        next =>
          intro j'
          simp only [vecSnoc, Fin.lastCases_castSucc, basisVec, Fin.castSucc_inj]
      rw [hfeq, spanMap_vecSnoc_false basisVec (vecInit x), spanMap_basisVec_id (vecInit x)]
      funext j
      refine Fin.lastCases ?_ ?_ j
      next =>
        cases hx : x (Fin.last m) <;> simp [vecAdd, basisVec, vecZero]
      next =>
        intro j'
        have hne : Not (j'.castSucc = Fin.last m) := fin_castSucc_ne_last j'
        cases hx : x (Fin.last m) <;> simp [vecAdd, basisVec, vecZero, hne]

theorem linear_spanMap {m n : Nat} (g : Vec m -> Vec n)
    (hg0 : g vecZero = vecZero)
    (hgAdd : forall u v, g (vecAdd u v) = vecAdd (g u) (g v)) :
    forall {r : Nat} (W : Fin r -> Vec m) (c : Vec r),
      g (spanMap W c) = spanMap (fun j => g (W j)) c
  | 0, _, _ => by simp [spanMap, hg0]
  | r + 1, W, c => by
      simp only [spanMap]
      rw [hgAdd, linear_spanMap g hg0 hgAdd (fun i => W i.castSucc) (vecInit c)]
      cases c (Fin.last r)
      next => simp [hg0]
      next => rfl

theorem mulVec_spanMap {m r : Nat} (A : Mat m) (W : Fin r -> Vec m) (c : Vec r) :
    mulVec A (spanMap W c) = spanMap (fun j => mulVec A (W j)) c :=
  linear_spanMap (mulVec A) (mulVec_zero A) (mulVec_add_right A) W c

def matOfLinear {m : Nat} (g : Vec m -> Vec m) : Mat m :=
  fun i j => g (basisVec j) i

theorem mulVec_matOfLinear {m : Nat} (g : Vec m -> Vec m)
    (hg0 : g vecZero = vecZero)
    (hgAdd : forall u v, g (vecAdd u v) = vecAdd (g u) (g v)) (x : Vec m) :
    mulVec (matOfLinear g) x = g x := by
  have h1 := mulVec_spanMap (matOfLinear g) basisVec x
  have h2 := linear_spanMap g hg0 hgAdd basisVec x
  rw [spanMap_basisVec_id x] at h1 h2
  have hcol : (fun j : Fin m => mulVec (matOfLinear g) (basisVec j)) =
      (fun j : Fin m => g (basisVec j)) := by
    funext j i
    rw [mulVec_basis]
    rfl
  rw [h1, hcol, <- h2]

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

def swapFin {n : Nat} (a b x : Fin n) : Fin n :=
  if x = a then b else if x = b then a else x

theorem swapFin_invol {n : Nat} (a b x : Fin n) : swapFin a b (swapFin a b x) = x := by
  unfold swapFin
  by_cases h1 : x = a
  next =>
    rw [h1]
    by_cases hab : a = b
    next => rw [hab]; simp
    next => simp [Ne.symm hab]
  next =>
    by_cases h2 : x = b
    next => rw [h2]; simp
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
      have hglast : g (Fin.last n) = Fin.last n := by simp [g, a, swapFin]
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

theorem fin_pigeonhole {a b : Nat} (hlt : b < a) (f : Fin a -> Fin b) :
    Exists fun i : Fin a => Exists fun j : Fin a => Not (i = j) /\ f i = f j := by
  by_cases h : Exists fun i : Fin a => Exists fun j : Fin a => Not (i = j) /\ f i = f j
  next => exact h
  next =>
    exfalso
    have hfinj : forall x y : Fin a, f x = f y -> x = y := by
      intro x y hxy
      by_cases heq : x = y
      next => exact heq
      next => exact False.elim (h (Exists.intro x (Exists.intro y (And.intro heq hxy))))
    let g : Fin b -> Fin b := fun x => f (Fin.mk x.val (Nat.lt_trans x.isLt hlt))
    have hginj : forall x y : Fin b, g x = g y -> x = y := by
      intro x y hxy
      have h1 : (Fin.mk x.val (Nat.lt_trans x.isLt hlt) : Fin a) =
          (Fin.mk y.val (Nat.lt_trans y.isLt hlt) : Fin a) := hfinj _ _ hxy
      have hv : x.val = y.val := congrArg (fun z : Fin a => z.val) h1
      exact Fin.ext hv
    cases fin_inj_surj g hginj (f (Fin.mk b hlt)) with
    | intro x hx =>
      have h1 : (Fin.mk x.val (Nat.lt_trans x.isLt hlt) : Fin a) = Fin.mk b hlt := hfinj _ _ hx
      have hv : x.val = b := congrArg (fun z : Fin a => z.val) h1
      have hxlt := x.isLt
      omega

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
        cases v (Fin.last m) <;> simp [boolToNat] <;> omega
      have hfin : (Fin.mk ((2 * (vecToFin (vecInit v)).val + boolToNat (v (Fin.last m))) / 2)
          (by
            have h1 := (vecToFin (vecInit v)).isLt
            have h2 := boolToNat_lt_two (v (Fin.last m))
            have h3 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
            omega) : Fin (2 ^ m)) = vecToFin (vecInit v) := Fin.ext hdiv
      rw [hfin, finToVec_vecToFin (vecInit v), hmod]
      exact vecSnoc_eta v

theorem vecToFin_finToVec : forall {m : Nat} (x : Fin (2 ^ m)), vecToFin (finToVec x) = x
  | 0, x => by apply Fin.ext; have hx := x.isLt; omega
  | m + 1, x => by
      apply Fin.ext
      let hi : Fin (2 ^ m) := Fin.mk (x.val / 2) (by
        have h1 := x.isLt
        have h3 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
        omega)
      have hfv : finToVec x = vecSnoc (finToVec hi) (x.val % 2 == 1) := rfl
      rw [hfv]
      simp only [vecToFin]
      have hinit : vecInit (vecSnoc (finToVec hi) (x.val % 2 == 1)) = finToVec hi := by
        funext i; simp
      have hlast : vecSnoc (finToVec hi) (x.val % 2 == 1) (Fin.last m) = (x.val % 2 == 1) := by simp
      rw [hinit, hlast, vecToFin_finToVec hi]
      have hmod : x.val % 2 = 0 \/ x.val % 2 = 1 := by omega
      cases hmod with
      | inl h0 => simp [hi, h0, boolToNat]; omega
      | inr h1 => simp [hi, h1, boolToNat]; omega

theorem vecToFin_inj {m : Nat} (u v : Vec m) (h : vecToFin u = vecToFin v) : u = v := by
  have h1 := congrArg finToVec h
  rwa [finToVec_vecToFin, finToVec_vecToFin] at h1

theorem vecToFin_zero : forall {m : Nat}, (vecToFin (vecZero : Vec m)).val = 0
  | 0 => rfl
  | m + 1 => by
      simp only [vecToFin, vecZero, boolToNat]
      have h1 : (vecToFin (vecZero : Vec m)).val = 0 := vecToFin_zero
      change 2 * (vecToFin (vecZero : Vec m)).val + 0 = 0
      omega

theorem vec_inj_surj {m : Nat} (f : Vec m -> Vec m)
    (hinj : forall x y, f x = f y -> x = y) : forall y, Exists fun x => f x = y := by
  let g : Fin (2 ^ m) -> Fin (2 ^ m) := fun i => vecToFin (f (finToVec i))
  have hginj : forall i j, g i = g j -> i = j := by
    intro i j hij
    have h1 := hinj _ _ (vecToFin_inj _ _ hij)
    have h2 := congrArg vecToFin h1
    rwa [vecToFin_finToVec, vecToFin_finToVec] at h2
  intro y
  cases fin_inj_surj g hginj (vecToFin y) with
  | intro i hi =>
    exact Exists.intro (finToVec i) (vecToFin_inj _ _ hi)

theorem mulVec_surjective_of_not_singular {m : Nat} {A : Mat m} (hA : Not (IsSingular A)) :
    forall y : Vec m, Exists fun x : Vec m => mulVec A x = y :=
  vec_inj_surj (mulVec A) (mulVec_injective_of_not_singular hA)

theorem pow_two_lt_of_lt {r m : Nat} (h : r < m) : 2 ^ r < 2 ^ m := by
  induction h with
  | refl =>
      have hp : 0 < 2 ^ r := Nat.pow_pos (by decide : 0 < 2)
      rw [Nat.pow_succ]
      omega
  | step _ ih =>
      rw [Nat.pow_succ]
      omega

theorem exists_not_in_range_of_lt {r m : Nat} (hlt : r < m) (g : Vec r -> Vec m) :
    Exists fun u : Vec m => forall c : Vec r, Not (g c = u) := by
  by_cases h : Exists fun u : Vec m => forall c : Vec r, Not (g c = u)
  next => exact h
  next =>
    exfalso
    have hsurj : forall u : Vec m, Exists fun c : Vec r => g c = u := by
      intro u
      by_cases hu : Exists fun c : Vec r => g c = u
      next => exact hu
      next =>
        exfalso; apply h
        refine Exists.intro u (fun c hc => hu (Exists.intro c hc))
    let invG : Fin (2 ^ m) -> Fin (2 ^ r) :=
      fun idx => vecToFin (Classical.choose (hsurj (finToVec idx)))
    cases fin_pigeonhole (pow_two_lt_of_lt hlt) invG with
    | intro i hi =>
      cases hi with
      | intro j hij =>
        apply hij.1
        have hceq : Classical.choose (hsurj (finToVec i)) = Classical.choose (hsurj (finToVec j)) :=
          vecToFin_inj _ _ hij.2
        have hgi := Classical.choose_spec (hsurj (finToVec i))
        have hgj := Classical.choose_spec (hsurj (finToVec j))
        rw [hceq] at hgi
        have hveq : finToVec i = finToVec j := hgi.symm.trans hgj
        have hfeq := congrArg vecToFin hveq
        rwa [vecToFin_finToVec, vecToFin_finToVec] at hfeq

-- =========================================================================
-- SECTION 3: Linear Independence, Complement Extension & Projection
-- =========================================================================

def SpanInj {m r : Nat} (W : Fin r -> Vec m) : Prop :=
  forall c : Vec r, spanMap W c = vecZero -> c = vecZero

theorem spanInj_injective {m r : Nat} {W : Fin r -> Vec m} (hW : SpanInj W) :
    forall a b : Vec r, spanMap W a = spanMap W b -> a = b := by
  intro a b hab
  have hz : spanMap W (vecAdd a b) = vecZero := by
    rw [spanMap_add, hab, vecAdd_self]
  exact (vecAdd_eq_zero_iff a b).mp (hW (vecAdd a b) hz)

def JointInj {m r d : Nat} (W : Fin r -> Vec m) (U : Fin d -> Vec m) : Prop :=
  forall (c : Vec r) (u : Vec d),
    vecAdd (spanMap W c) (spanMap U u) = vecZero -> c = vecZero /\ u = vecZero

theorem jointInj_injective {m r d : Nat} {W : Fin r -> Vec m} {U : Fin d -> Vec m}
    (hWU : JointInj W U) (c1 c2 : Vec r) (u1 u2 : Vec d)
    (h : vecAdd (spanMap W c1) (spanMap U u1) = vecAdd (spanMap W c2) (spanMap U u2)) :
    c1 = c2 /\ u1 = u2 := by
  have hz : vecAdd (spanMap W (vecAdd c1 c2)) (spanMap U (vecAdd u1 u2)) = vecZero := by
    rw [spanMap_add, spanMap_add]
    have hre : vecAdd (vecAdd (spanMap W c1) (spanMap W c2)) (vecAdd (spanMap U u1) (spanMap U u2)) =
        vecAdd (vecAdd (spanMap W c1) (spanMap U u1)) (vecAdd (spanMap W c2) (spanMap U u2)) := by
      funext i
      simp only [vecAdd]
      cases spanMap W c1 i <;> cases spanMap W c2 i <;>
        cases spanMap U u1 i <;> cases spanMap U u2 i <;> rfl
    rw [hre, h, vecAdd_self]
  cases hWU (vecAdd c1 c2) (vecAdd u1 u2) hz with
  | intro hc hu =>
    exact And.intro ((vecAdd_eq_zero_iff c1 c2).mp hc) ((vecAdd_eq_zero_iff u1 u2).mp hu)

theorem extend_lin_indep : forall {m : Nat} (d r : Nat), r + d = m ->
    forall (W : Fin r -> Vec m), SpanInj W ->
    Exists fun U : Fin d -> Vec m => JointInj W U
  | m, 0, _, _, W, hW => by
      refine Exists.intro (fun i => Fin.elim0 i) ?_
      intro c u h
      have hu : u = vecZero := by funext i; exact Fin.elim0 i
      have hsu : @spanMap m 0 (fun i => Fin.elim0 i) u = vecZero := rfl
      rw [hsu, vecAdd_zero_right] at h
      exact And.intro (hW c h) hu
  | m, d + 1, r, hrm, W, hW => by
      have hlt : r < m := by omega
      cases exists_not_in_range_of_lt hlt (spanMap W) with
      | intro u0 hu0 =>
        let W' : Fin (r + 1) -> Vec m := Fin.lastCases u0 W
        have hW'init : (fun i : Fin r => W' i.castSucc) = W := by
          funext i; simp [W']
        have hW'last : W' (Fin.last r) = u0 := by simp [W']
        have hW'inj : SpanInj W' := by
          intro c hc
          have hcs : spanMap W' (vecSnoc (vecInit c) (c (Fin.last r))) = vecZero := by
            rwa [vecSnoc_eta]
          rw [spanMap_snoc, hW'last, hW'init] at hcs
          cases hlast : c (Fin.last r)
          next =>
            rw [hlast, Bool.cond_false, vecAdd_zero_left] at hcs
            have hi := hW (vecInit c) hcs
            rw [<- vecSnoc_eta c, hi, hlast]
            funext i
            refine Fin.lastCases (by simp [vecZero]) (fun _ => by simp [vecZero]) i
          next =>
            rw [hlast, Bool.cond_true] at hcs
            exfalso
            exact hu0 (vecInit c) ((vecAdd_eq_zero_iff u0 (spanMap W (vecInit c))).mp hcs).symm
        cases extend_lin_indep d (r + 1) (by omega) W' hW'inj with
        | intro U' hU' =>
          let U : Fin (d + 1) -> Vec m := Fin.lastCases u0 U'
          have hUinit : (fun i : Fin d => U i.castSucc) = U' := by
            funext i; simp [U]
          have hUlast : U (Fin.last d) = u0 := by simp [U]
          refine Exists.intro U ?_
          intro c u hcu
          have hueta := vecSnoc_eta u
          rw [<- hueta, spanMap_snoc, hUlast, hUinit] at hcu
          have hcomb : vecAdd (spanMap W' (vecSnoc c (u (Fin.last d)))) (spanMap U' (vecInit u)) = vecZero := by
            rw [spanMap_snoc, hW'last, hW'init]
            have hre : vecAdd (vecAdd (cond (u (Fin.last d)) u0 vecZero) (spanMap W c)) (spanMap U' (vecInit u)) =
                vecAdd (spanMap W c) (vecAdd (cond (u (Fin.last d)) u0 vecZero) (spanMap U' (vecInit u))) := by
              rw [vecAdd_comm (cond (u (Fin.last d)) u0 vecZero) (spanMap W c), vecAdd_assoc]
            rw [hre]
            exact hcu
          cases hU' (vecSnoc c (u (Fin.last d))) (vecInit u) hcomb with
          | intro hwc hu' =>
            have hc0 : c = vecZero := by
              funext i
              have hi := congrFun hwc i.castSucc
              simpa [vecZero] using hi
            have hlast0 : u (Fin.last d) = false := by
              have hl := congrFun hwc (Fin.last r)
              simpa [vecZero] using hl
            have hu0' : u = vecZero := by
              rw [<- hueta, hu', hlast0]
              funext i
              refine Fin.lastCases (by simp [vecZero]) (fun _ => by simp [vecZero]) i
            exact And.intro hc0 hu0'

theorem nat_eq_of_div_mod {a b q : Nat} (hd : a / q = b / q) (hm : a % q = b % q) : a = b := by
  have ha := Nat.div_add_mod a q
  have hb := Nat.div_add_mod b q
  rw [hd, hm] at ha
  omega

theorem jointInj_surjective {m r d : Nat} (hrm : r + d = m)
    {W : Fin r -> Vec m} {U : Fin d -> Vec m} (hWU : JointInj W U) :
    forall y : Vec m, Exists fun c : Vec r => Exists fun u : Vec d =>
      vecAdd (spanMap W c) (spanMap U u) = y := by
  have hpow : 2 ^ r * 2 ^ d = 2 ^ m := by rw [<- Nat.pow_add, hrm]
  have hdpos : 0 < 2 ^ d := Nat.pow_pos (by decide : 0 < 2)
  let enc : Fin (2 ^ m) -> Prod (Vec r) (Vec d) := fun idx =>
    let q : Fin (2 ^ r) := Fin.mk (idx.val / 2 ^ d) (by
      have h1 : idx.val < 2 ^ m := idx.isLt
      have h2 : idx.val < 2 ^ d * 2 ^ r := by rw [Nat.mul_comm, hpow]; exact h1
      exact Nat.div_lt_of_lt_mul h2)
    let rem : Fin (2 ^ d) := Fin.mk (idx.val % 2 ^ d) (Nat.mod_lt idx.val hdpos)
    (finToVec q, finToVec rem)
  let f : Fin (2 ^ m) -> Fin (2 ^ m) := fun idx =>
    let p := enc idx
    vecToFin (vecAdd (spanMap W p.1) (spanMap U p.2))
  have hfinj : forall i j : Fin (2 ^ m), f i = f j -> i = j := by
    intro i j hij
    have hveq := vecToFin_inj _ _ hij
    cases jointInj_injective hWU (enc i).1 (enc j).1 (enc i).2 (enc j).2 hveq with
    | intro hc hu =>
      have hq : i.val / 2 ^ d = j.val / 2 ^ d := by
        have h1 := congrArg vecToFin hc
        rw [vecToFin_finToVec, vecToFin_finToVec] at h1
        exact congrArg Fin.val h1
      have hrem : i.val % 2 ^ d = j.val % 2 ^ d := by
        have h1 := congrArg vecToFin hu
        rw [vecToFin_finToVec, vecToFin_finToVec] at h1
        exact congrArg Fin.val h1
      exact Fin.ext (nat_eq_of_div_mod hq hrem)
  intro y
  cases fin_inj_surj f hfinj (vecToFin y) with
  | intro idx hidx =>
    exact Exists.intro (enc idx).1 (Exists.intro (enc idx).2 (vecToFin_inj _ _ hidx))

theorem exists_linear_on_joint {m r d : Nat} (hrm : r + d = m)
    {W : Fin r -> Vec m} {U : Fin d -> Vec m} (hWU : JointInj W U)
    (BW : Fin r -> Vec m) (BU : Fin d -> Vec m) :
    Exists fun B : Mat m =>
      (forall c : Vec r, mulVec B (spanMap W c) = spanMap BW c) /\
      (forall u : Vec d, mulVec B (spanMap U u) = spanMap BU u) := by
  have hsurj := jointInj_surjective hrm hWU
  let decompC : Vec m -> Vec r := fun y => Classical.choose (hsurj y)
  let decompU : Vec m -> Vec d := fun y => Classical.choose (Classical.choose_spec (hsurj y))
  have hdecomp : forall y, vecAdd (spanMap W (decompC y)) (spanMap U (decompU y)) = y :=
    fun y => Classical.choose_spec (Classical.choose_spec (hsurj y))
  have hdecomp_uniq : forall y c u, vecAdd (spanMap W c) (spanMap U u) = y ->
      decompC y = c /\ decompU y = u := by
    intro y c u h
    exact jointInj_injective hWU (decompC y) c (decompU y) u ((hdecomp y).trans h.symm)
  let g : Vec m -> Vec m := fun y => vecAdd (spanMap BW (decompC y)) (spanMap BU (decompU y))
  have hg0 : g vecZero = vecZero := by
    have h0 : vecAdd (spanMap W vecZero) (spanMap U vecZero) = vecZero := by
      rw [spanMap_zero, spanMap_zero, vecAdd_self]
    cases hdecomp_uniq vecZero vecZero vecZero h0 with
    | intro hc hu =>
      simp only [g, hc, hu, spanMap_zero, vecAdd_self]
  have hgAdd : forall x y, g (vecAdd x y) = vecAdd (g x) (g y) := by
    intro x y
    have hxy : vecAdd (spanMap W (vecAdd (decompC x) (decompC y)))
                      (spanMap U (vecAdd (decompU x) (decompU y))) = vecAdd x y := by
      rw [spanMap_add, spanMap_add]
      have hre : vecAdd (vecAdd (spanMap W (decompC x)) (spanMap W (decompC y)))
                        (vecAdd (spanMap U (decompU x)) (spanMap U (decompU y))) =
          vecAdd (vecAdd (spanMap W (decompC x)) (spanMap U (decompU x)))
                 (vecAdd (spanMap W (decompC y)) (spanMap U (decompU y))) := by
        funext i; simp only [vecAdd]
        cases spanMap W (decompC x) i <;> cases spanMap W (decompC y) i <;>
          cases spanMap U (decompU x) i <;> cases spanMap U (decompU y) i <;> rfl
      rw [hre, hdecomp x, hdecomp y]
    cases hdecomp_uniq (vecAdd x y) (vecAdd (decompC x) (decompC y)) (vecAdd (decompU x) (decompU y)) hxy with
    | intro hc hu =>
      simp only [g, hc, hu, spanMap_add]
      funext i; simp only [vecAdd]
      cases spanMap BW (decompC x) i <;> cases spanMap BW (decompC y) i <;>
        cases spanMap BU (decompU x) i <;> cases spanMap BU (decompU y) i <;> rfl
  let B := matOfLinear g
  refine Exists.intro B (And.intro ?_ ?_)
  next =>
    intro c
    rw [mulVec_matOfLinear g hg0 hgAdd]
    have h1 : vecAdd (spanMap W c) (spanMap U vecZero) = spanMap W c := by
      rw [spanMap_zero, vecAdd_zero_right]
    cases hdecomp_uniq (spanMap W c) c vecZero h1 with
    | intro hc hu =>
      simp only [g, hc, hu, spanMap_zero, vecAdd_zero_right]
  next =>
    intro u
    rw [mulVec_matOfLinear g hg0 hgAdd]
    have h1 : vecAdd (spanMap W vecZero) (spanMap U u) = spanMap U u := by
      rw [spanMap_zero, vecAdd_zero_left]
    cases hdecomp_uniq (spanMap U u) vecZero u h1 with
    | intro hc hu =>
      simp only [g, hc, hu, spanMap_zero, vecAdd_zero_left]

-- =========================================================================
-- SECTION 4: List Helpers, Step-0 Max Fiber, Case A (1-Col 2-Kill), Case B
-- =========================================================================

theorem list_filter_split_len {alpha : Type} (p : alpha -> Bool) :
    forall (xs : List alpha),
      xs.length = (xs.filter p).length + (xs.filter (fun x => !(p x))).length
  | [] => rfl
  | x :: rest => by
      simp only [List.filter, List.length_cons]
      have ih := list_filter_split_len p rest
      cases p x <;> simp <;> omega

theorem list_filter_filter_le {alpha : Type} (q1 q2 : alpha -> Bool) :
    forall (xs : List alpha), ((xs.filter q1).filter q2).length <= (xs.filter q2).length
  | [] => Nat.le_refl 0
  | x :: rest => by
      have ih := list_filter_filter_le q1 q2 rest
      cases h1 : q1 x <;> cases h2 : q2 x
      next => simp only [List.filter, h1, h2]; exact ih
      next => simp only [List.filter, h1, h2, List.length_cons]; omega
      next => simp only [List.filter, h1, h2]; exact ih
      next => simp only [List.filter, h1, h2, List.length_cons]; omega

theorem list_eraseP_len_add_one {alpha : Type} (a : alpha) :
    forall (l : List alpha), List.Mem a l ->
      (l.eraseP (fun x => decEq x a)).length + 1 = l.length
  | [], h => by cases h
  | x :: xs, hm => by
      by_cases hx : x = a
      next =>
        have hdec : decEq x a = true := (decEq_true_iff x a).mpr hx
        simp [List.eraseP, hdec]
      next =>
        have hxt : List.Mem a xs := by
          cases hm with
          | head => exact False.elim (hx rfl)
          | tail _ ht => exact ht
        have hdec : decEq x a = false := (decEq_false_iff x a).mpr hx
        have ih := list_eraseP_len_add_one a xs hxt
        simp only [List.eraseP, hdec, Bool.false_eq_true, ite_false, List.length_cons]
        omega

theorem list_mem_of_mem_eraseP {alpha : Type} (a b : alpha) :
    forall (l : List alpha), List.Mem b (l.eraseP (fun x => decEq x a)) -> List.Mem b l
  | [], h => by cases h
  | x :: xs, h => by
      by_cases hx : x = a
      next =>
        have hdec : decEq x a = true := (decEq_true_iff x a).mpr hx
        simp only [List.eraseP, hdec] at h
        exact List.Mem.tail x h
      next =>
        have hdec : decEq x a = false := (decEq_false_iff x a).mpr hx
        simp only [List.eraseP, hdec] at h
        cases h with
        | head => exact List.Mem.head xs
        | tail _ ht => exact List.Mem.tail x (list_mem_of_mem_eraseP a b xs ht)

theorem list_mem_eraseP_of_ne {alpha : Type} (a b : alpha) (hne : Not (b = a)) :
    forall (l : List alpha), List.Mem b l -> List.Mem b (l.eraseP (fun x => decEq x a))
  | [], h => by cases h
  | x :: xs, h => by
      by_cases hx : x = a
      next =>
        have hdec : decEq x a = true := (decEq_true_iff x a).mpr hx
        simp only [List.eraseP, hdec]
        cases h with
        | head => exact False.elim (hne hx)
        | tail _ ht => exact ht
      next =>
        have hdec : decEq x a = false := (decEq_false_iff x a).mpr hx
        simp only [List.eraseP, hdec]
        cases h with
        | head => exact List.Mem.head _
        | tail _ ht => exact List.Mem.tail x (list_mem_eraseP_of_ne a b hne xs ht)

theorem list_filter_eraseP_le {alpha : Type} (a : alpha) (q : alpha -> Bool) :
    forall (l : List alpha), ((l.eraseP (fun x => decEq x a)).filter q).length <= (l.filter q).length
  | [] => Nat.le_refl 0
  | x :: xs => by
      have ih := list_filter_eraseP_le a q xs
      by_cases hx : x = a
      next =>
        have hdec : decEq x a = true := (decEq_true_iff x a).mpr hx
        simp only [List.eraseP, hdec]
        cases hq : q x <;> simp [List.filter, hq]
      next =>
        have hdec : decEq x a = false := (decEq_false_iff x a).mpr hx
        simp only [List.eraseP, hdec]
        cases hq : q x <;> simp [List.filter, hq] <;> omega

/-- Pick y* maximizing the fiber multiplicity |(xs.filter (decEq (f .) y*))|. -/
theorem exists_max_fiber {alpha beta : Type} (f : alpha -> beta) :
    forall (xs : List alpha), 1 <= xs.length ->
    Exists fun y : beta =>
      1 <= (xs.filter (fun x => decEq (f x) y)).length /\
      forall z : beta,
        (xs.filter (fun x => decEq (f x) z)).length <=
        (xs.filter (fun x => decEq (f x) y)).length := by
  intro xs hlen
  have haux : forall (ys : List alpha),
      1 <= ys.length ->
      Exists fun y : beta =>
        (Exists fun a => List.Mem a ys /\ f a = y) /\
        forall z : beta,
          (Exists fun a => List.Mem a ys /\ f a = z) ->
          (xs.filter (fun x => decEq (f x) z)).length <=
          (xs.filter (fun x => decEq (f x) y)).length := by
    intro ys
    induction ys with
    | nil => intro h; simp at h
    | cons a rest ih =>
        intro _
        cases rest with
        | nil =>
            refine Exists.intro (f a) (And.intro (Exists.intro a (And.intro (List.Mem.head []) rfl)) ?_)
            intro z hz
            cases hz with
            | intro b hb =>
              cases hb.1 with
              | head => rw [hb.2]; exact Nat.le_refl _
              | tail _ ht => cases ht
        | cons b rest' =>
            cases ih (by simp) with
            | intro y1 hy1 =>
              by_cases hcmp :
                  (xs.filter (fun x => decEq (f x) (f a))).length <=
                  (xs.filter (fun x => decEq (f x) y1)).length
              next =>
                refine Exists.intro y1 (And.intro ?_ ?_)
                next =>
                  cases hy1.1 with
                  | intro u hu => exact Exists.intro u (And.intro (List.Mem.tail a hu.1) hu.2)
                next =>
                  intro z hz
                  cases hz with
                  | intro u hu =>
                    cases hu.1 with
                    | head => rw [<- hu.2]; exact hcmp
                    | tail _ ht => exact hy1.2 z (Exists.intro u (And.intro ht hu.2))
              next =>
                refine Exists.intro (f a) (And.intro (Exists.intro a (And.intro (List.Mem.head _) rfl)) ?_)
                intro z hz
                cases hz with
                | intro u hu =>
                  cases hu.1 with
                  | head => rw [<- hu.2]; exact Nat.le_refl _
                  | tail _ ht =>
                    have h1 := hy1.2 z (Exists.intro u (And.intro ht hu.2))
                    omega
  cases haux xs hlen with
  | intro y hy =>
    refine Exists.intro y (And.intro ?_ ?_)
    next =>
      cases hy.1 with
      | intro a ha =>
        have hmem : List.Mem a (xs.filter (fun x => decEq (f x) y)) :=
          List.mem_filter.mpr (And.intro ha.1 ((decEq_true_iff (f a) y).mpr ha.2))
        cases hfl : xs.filter (fun x => decEq (f x) y) with
        | nil => rw [hfl] at hmem; cases hmem
        | cons _ _ => simp
    next =>
      intro z
      by_cases hz : Exists fun a => List.Mem a xs /\ f a = z
      next => exact hy.2 z hz
      next =>
        have hzero : (xs.filter (fun x => decEq (f x) z)).length = 0 := by
          cases hfl : xs.filter (fun x => decEq (f x) z) with
          | nil => rfl
          | cons u _ =>
              exfalso
              have hmem : List.Mem u (xs.filter (fun x => decEq (f x) z)) := by
                rw [hfl]; exact List.Mem.head _
              have hp := List.mem_filter.mp hmem
              exact hz (Exists.intro u (And.intro hp.1 ((decEq_true_iff (f u) z).mp hp.2)))
        omega

/-- Pigeonhole Case A: Two matrices with distinct r-dim images S_a != S_b
    can BOTH be killed in a SINGLE new column v = U u not in span(W)! -/
theorem case_A_kills_two {m r d : Nat} (hrm : r + d = m)
    {W : Fin r -> Vec m} {U : Fin d -> Vec m}
    (BW : Fin r -> Vec m) (Aa Ab : Mat m)
    (hSbInj : SpanInj (fun j => vecAdd (BW j) (mulVec Ab (W j))))
    (hDiff : Exists fun w0 : Vec r =>
      forall wb : Vec r,
        Not (spanMap (fun j => vecAdd (BW j) (mulVec Ab (W j))) wb =
             spanMap (fun j => vecAdd (BW j) (mulVec Aa (W j))) w0)) :
    Exists fun u : Vec d => Exists fun Bv : Vec m =>
      Not (u = vecZero) /\
      (Exists fun wa : Vec r =>
        vecAdd Bv (mulVec Aa (spanMap U u)) =
        spanMap (fun j => vecAdd (BW j) (mulVec Aa (W j))) wa) /\
      (Exists fun wb : Vec r =>
        vecAdd Bv (mulVec Ab (spanMap U u)) =
        spanMap (fun j => vecAdd (BW j) (mulVec Ab (W j))) wb) := by
  let Sa : Fin r -> Vec m := fun j => vecAdd (BW j) (mulVec Aa (W j))
  let Sb : Fin r -> Vec m := fun j => vecAdd (BW j) (mulVec Ab (W j))
  let fU : Vec d -> Vec m := fun u => mulVec (matAdd Aa Ab) (spanMap U u)
  by_cases hKer : Exists fun u : Vec d => Not (u = vecZero) /\ fU u = vecZero
  next =>
    cases hKer with
    | intro u hu =>
      have heq : mulVec Aa (spanMap U u) = mulVec Ab (spanMap U u) := by
        have h1 : vecAdd (mulVec Aa (spanMap U u)) (mulVec Ab (spanMap U u)) = vecZero := by
          simpa [fU, mulVec_matAdd] using hu.2
        exact (vecAdd_eq_zero_iff _ _).mp h1
      refine Exists.intro u (Exists.intro (mulVec Aa (spanMap U u)) (And.intro hu.1 (And.intro ?_ ?_)))
      next =>
        refine Exists.intro vecZero ?_
        rw [vecAdd_self, spanMap_zero]
      next =>
        refine Exists.intro vecZero ?_
        rw [heq, vecAdd_self, spanMap_zero]
  next =>
    cases hDiff with
    | intro w0 hw0 =>
      let y0 : Vec m := spanMap Sa w0
      have hpow : 2 ^ d * (2 ^ r * 2) = 2 ^ (m + 1) := by
        rw [<- Nat.mul_assoc, <- Nat.pow_add, Nat.add_comm d r, hrm, Nat.pow_succ]
      have hlt : 2 ^ m < 2 ^ d * (2 ^ r * 2) := by
        rw [hpow, Nat.pow_succ]
        have hp : 0 < 2 ^ m := Nat.pow_pos (by decide : 0 < 2)
        omega
      have hr2pos : 0 < 2 ^ r * 2 := by
        have hp : 0 < 2 ^ r := Nat.pow_pos (by decide : 0 < 2)
        omega
      let decU : Fin (2 ^ d * (2 ^ r * 2)) -> Vec d := fun idx =>
        finToVec (Fin.mk (idx.val / (2 ^ r * 2)) (by
          have h1 : idx.val < 2 ^ d * (2 ^ r * 2) := idx.isLt
          have h2 : idx.val < (2 ^ r * 2) * 2 ^ d := Nat.lt_of_lt_of_eq h1 (Nat.mul_comm _ _)
          exact Nat.div_lt_of_lt_mul h2))
      let decB : Fin (2 ^ d * (2 ^ r * 2)) -> Vec r := fun idx =>
        finToVec (Fin.mk ((idx.val % (2 ^ r * 2)) / 2) (by
          have h1 := Nat.mod_lt idx.val hr2pos
          omega))
      let decBit : Fin (2 ^ d * (2 ^ r * 2)) -> Bool := fun idx =>
        ((idx.val % (2 ^ r * 2)) % 2 == 1)
      let phi : Fin (2 ^ d * (2 ^ r * 2)) -> Fin (2 ^ m) := fun idx =>
        vecToFin (vecAdd (fU (decU idx))
          (vecAdd (cond (decBit idx) y0 vecZero) (spanMap Sb (decB idx))))
      cases fin_pigeonhole hlt phi with
      | intro i hi =>
        cases hi with
        | intro j hij =>
          have heq := vecToFin_inj _ _ hij.2
          have hu_ne : Not (decU i = decU j) := by
            intro hueq
            rw [hueq] at heq
            have h1 := vecAdd_cancel_left (fU (decU j)) _ _ heq
            cases hb1 : decBit i <;> cases hb2 : decBit j
            next =>
              rw [hb1, hb2, Bool.cond_false, vecAdd_zero_left, vecAdd_zero_left] at h1
              have hbe := spanInj_injective hSbInj _ _ h1
              apply hij.1
              have hu1 := congrArg vecToFin hueq
              rw [vecToFin_finToVec, vecToFin_finToVec] at hu1
              have hu2 : i.val / (2 ^ r * 2) = j.val / (2 ^ r * 2) := congrArg Fin.val hu1
              have hb1' := congrArg vecToFin hbe
              rw [vecToFin_finToVec, vecToFin_finToVec] at hb1'
              have hb2' : (i.val % (2 ^ r * 2)) / 2 = (j.val % (2 ^ r * 2)) / 2 := congrArg Fin.val hb1'
              have hm1 : (i.val % (2 ^ r * 2)) % 2 = 0 := by
                have hne1 : Not ((i.val % (2 ^ r * 2)) % 2 = 1) := by
                  intro h; simp only [decBit] at hb1; rw [h] at hb1; cases hb1
                omega
              have hm2 : (j.val % (2 ^ r * 2)) % 2 = 0 := by
                have hne1 : Not ((j.val % (2 ^ r * 2)) % 2 = 1) := by
                  intro h; simp only [decBit] at hb2; rw [h] at hb2; cases hb2
                omega
              have hrem : i.val % (2 ^ r * 2) = j.val % (2 ^ r * 2) :=
                nat_eq_of_div_mod hb2' (hm1.trans hm2.symm)
              exact Fin.ext (nat_eq_of_div_mod hu2 hrem)
            next =>
              rw [hb1, hb2, Bool.cond_false, Bool.cond_true, vecAdd_zero_left] at h1
              have h2 : spanMap Sb (vecAdd (decB i) (decB j)) = y0 := by
                rw [spanMap_add]
                have h3 := congrArg (vecAdd (spanMap Sb (decB j))) h1
                rw [vecAdd_comm (spanMap Sb (decB j)) (spanMap Sb (decB i))] at h3
                rw [vecAdd_comm y0 (spanMap Sb (decB j)), <- vecAdd_assoc, vecAdd_self, vecAdd_zero_left] at h3
                exact h3
              exact hw0 (vecAdd (decB i) (decB j)) h2
            next =>
              rw [hb1, hb2, Bool.cond_true, Bool.cond_false, vecAdd_zero_left] at h1
              have h2 : spanMap Sb (vecAdd (decB i) (decB j)) = y0 := by
                rw [spanMap_add]
                have h3 := congrArg (vecAdd (spanMap Sb (decB i))) h1
                rw [vecAdd_comm y0 (spanMap Sb (decB i)), <- vecAdd_assoc, vecAdd_self, vecAdd_zero_left] at h3
                exact h3.symm
              exact hw0 (vecAdd (decB i) (decB j)) h2
            next =>
              rw [hb1, hb2, Bool.cond_true] at h1
              have h2 := vecAdd_cancel_left y0 _ _ h1
              have hbe := spanInj_injective hSbInj _ _ h2
              apply hij.1
              have hu1 := congrArg vecToFin hueq
              rw [vecToFin_finToVec, vecToFin_finToVec] at hu1
              have hu2 : i.val / (2 ^ r * 2) = j.val / (2 ^ r * 2) := congrArg Fin.val hu1
              have hb1' := congrArg vecToFin hbe
              rw [vecToFin_finToVec, vecToFin_finToVec] at hb1'
              have hb2' : (i.val % (2 ^ r * 2)) / 2 = (j.val % (2 ^ r * 2)) / 2 := congrArg Fin.val hb1'
              have hm1 : (i.val % (2 ^ r * 2)) % 2 = 1 := by
                simp only [decBit, beq_iff_eq] at hb1; exact hb1
              have hm2 : (j.val % (2 ^ r * 2)) % 2 = 1 := by
                simp only [decBit, beq_iff_eq] at hb2; exact hb2
              have hrem : i.val % (2 ^ r * 2) = j.val % (2 ^ r * 2) :=
                nat_eq_of_div_mod hb2' (hm1.trans hm2.symm)
              exact Fin.ext (nat_eq_of_div_mod hu2 hrem)
          let u : Vec d := vecAdd (decU i) (decU j)
          have hu_nz : Not (u = vecZero) := fun hz => hu_ne ((vecAdd_eq_zero_iff _ _).mp hz)
          let wa : Vec r := cond (xor (decBit i) (decBit j)) w0 vecZero
          let wb : Vec r := vecAdd (decB i) (decB j)
          have hrel : fU u = vecAdd (spanMap Sa wa) (spanMap Sb wb) := by
            have hfU_u : fU u = vecAdd (fU (decU i)) (fU (decU j)) := by
              simp only [fU, u, spanMap_add, mulVec_add_right]
            have hwa : spanMap Sa wa =
                vecAdd (cond (decBit i) y0 vecZero) (cond (decBit j) y0 vecZero) := by
              simp only [wa]
              cases decBit i <;> cases decBit j <;>
                simp [y0, spanMap_zero, vecAdd_self, vecAdd_zero_left, vecAdd_zero_right]
            have hwb : spanMap Sb wb = vecAdd (spanMap Sb (decB i)) (spanMap Sb (decB j)) :=
              spanMap_add Sb (decB i) (decB j)
            rw [hfU_u, hwa, hwb]
            have hsum0 : vecAdd (vecAdd (fU (decU i)) (vecAdd (cond (decBit i) y0 vecZero) (spanMap Sb (decB i))))
                                (vecAdd (fU (decU j)) (vecAdd (cond (decBit j) y0 vecZero) (spanMap Sb (decB j)))) =
                         vecZero := by
              rw [heq, vecAdd_self]
            funext t
            have ht := congrFun hsum0 t
            simp only [vecAdd, vecZero] at ht |-
            revert ht
            cases fU (decU i) t <;> cases fU (decU j) t <;>
              cases (cond (decBit i) y0 vecZero) t <;>
              cases (cond (decBit j) y0 vecZero) t <;>
              cases spanMap Sb (decB i) t <;> cases spanMap Sb (decB j) t <;> simp
          let Bv : Vec m := vecAdd (mulVec Aa (spanMap U u)) (spanMap Sa wa)
          refine Exists.intro u (Exists.intro Bv (And.intro hu_nz (And.intro ?_ ?_)))
          next =>
            refine Exists.intro wa ?_
            simp only [Bv]
            rw [vecAdd_comm (mulVec Aa (spanMap U u)) (spanMap Sa wa), vecAdd_assoc, vecAdd_self, vecAdd_zero_right]
          next =>
            refine Exists.intro wb ?_
            have hba : vecAdd Bv (mulVec Ab (spanMap U u)) = vecAdd (fU u) (spanMap Sa wa) := by
              simp only [Bv, fU, mulVec_matAdd]
              funext t; simp only [vecAdd]
              cases mulVec Aa (spanMap U u) t <;> cases mulVec Ab (spanMap U u) t <;>
                cases spanMap Sa wa t <;> rfl
            rw [hba, hrel, vecAdd_comm (spanMap Sa wa) (spanMap Sb wb), vecAdd_assoc, vecAdd_self, vecAdd_zero_right]

/-- Case B Fiber Count: If every A in R maps e0 to a nonzero vector in span(S) (dim r)
    with multiplicity at most c per vector, then R.length <= c * (2^r - 1). -/
theorem count_in_span_le {m r : Nat} (S : Fin r -> Vec m) (f : Mat m -> Vec m) (c : Nat) :
    forall (R : List (Mat m)),
      (forall A, List.Mem A R -> Not (f A = vecZero)) ->
      (forall A, List.Mem A R -> Exists fun w : Vec r => spanMap S w = f A) ->
      (forall z : Vec m, (R.filter (fun A => decEq (f A) z)).length <= c) ->
      R.length <= c * (2 ^ r - 1) := by
  have haux : forall (k : Nat), k <= 2 ^ r - 1 ->
      forall (L : List (Mat m)),
        (forall A, List.Mem A L ->
          Exists fun w : Vec r => 1 <= (vecToFin w).val /\ (vecToFin w).val <= k /\ spanMap S w = f A) ->
        (forall z : Vec m, (L.filter (fun A => decEq (f A) z)).length <= c) ->
        L.length <= c * k := by
    intro k
    induction k with
    | zero =>
        intro _ L hL _
        cases L with
        | nil => simp
        | cons A rest =>
            exfalso
            cases hL A (List.Mem.head rest) with
            | intro w hw => omega
    | succ k ih =>
        intro hk L hL hmult
        have hlt : k + 1 < 2 ^ r := by
          have hp : 1 <= 2 ^ r := Nat.pow_pos (by decide : 0 < 2)
          omega
        let z : Vec m := spanMap S (finToVec (Fin.mk (k + 1) hlt))
        let p : Mat m -> Bool := fun A => decEq (f A) z
        have hsplit := list_filter_split_len p L
        have h1 : (L.filter p).length <= c := hmult z
        let L2 := L.filter (fun A => !(p A))
        have hL2_spec : forall A, List.Mem A L2 ->
            Exists fun w : Vec r => 1 <= (vecToFin w).val /\ (vecToFin w).val <= k /\ spanMap S w = f A := by
          intro A hmem
          have hm := List.mem_filter.mp hmem
          have hne : Not (f A = z) := by
            intro heq
            have hpA : p A = true := (decEq_true_iff (f A) z).mpr heq
            simp [hpA] at hm
          cases hL A hm.1 with
          | intro w hw =>
            refine Exists.intro w (And.intro hw.1 (And.intro ?_ hw.2.2))
            by_cases heqk : (vecToFin w).val = k + 1
            next =>
              exfalso
              have hfeq : vecToFin w = Fin.mk (k + 1) hlt := Fin.ext heqk
              have hweq : w = finToVec (Fin.mk (k + 1) hlt) := by
                have := congrArg finToVec hfeq
                rwa [finToVec_vecToFin] at this
              apply hne
              rw [<- hw.2.2, hweq]
            next => omega
        have hL2_mult : forall z' : Vec m, (L2.filter (fun A => decEq (f A) z')).length <= c := by
          intro z'
          exact Nat.le_trans (list_filter_filter_le (fun A => !(p A)) (fun A => decEq (f A) z') L) (hmult z')
        have h2 : L2.length <= c * k := ih (by omega) L2 hL2_spec hL2_mult
        have hmul : c * (k + 1) = c + c * k := by rw [Nat.mul_succ, Nat.add_comm]
        have hLlen : L.length = (L.filter p).length + L2.length := hsplit
        omega
  intro R hnz hspan hmult
  apply haux (2 ^ r - 1) (Nat.le_refl _) R _ hmult
  intro A hmem
  cases hspan A hmem with
  | intro w hw =>
    have hw_nz : Not (w = vecZero) := by
      intro hz; subst hz; rw [spanMap_zero] at hw; exact hnz A hmem hw.symm
    have hpos : 1 <= (vecToFin w).val := by
      by_cases hv : (vecToFin w).val = 0
      next =>
        exfalso; apply hw_nz
        have hfeq : vecToFin w = vecToFin (vecZero : Vec r) := Fin.ext (by rw [hv, vecToFin_zero])
        exact vecToFin_inj _ _ hfeq
      next => omega
    have hlt := (vecToFin w).isLt
    exact Exists.intro w (And.intro hpos (And.intro (by omega) hw))

-- =========================================================================
-- SECTION 5: SafeBound Predicate & Strong-Induction Master Covering Theorem
-- =========================================================================

def SafeBound (K : Nat -> Nat) : Prop :=
  K 1 = 1 /\
  forall (m k c r : Nat),
    2 <= m -> k <= K m -> 1 <= c -> c <= k -> 1 <= r -> r <= m ->
    c + 2 * (r - 1) < k ->
    r < m /\ min (k - c - 2 * (r - 1)) (c * (2 ^ r - 1)) <= K (m - r)

theorem loop_extend_trap {m : Nat} (K : Nat -> Nat) (hSafe : SafeBound K)
    (hIH : forall m' : Nat, 1 <= m' -> m' < m -> forall (L' : List (Mat m')), L'.length <= K m' ->
      Exists fun B' : Mat m' => forall A, List.Mem A L' -> IsSingular (matAdd B' A))
    (hm : 2 <= m) (k c : Nat) (hk : k <= K m) (hc1 : 1 <= c) (hck : c <= k) :
    forall (d r : Nat), r + d = m -> (hr1 : 1 <= r) ->
    forall (W : Fin r -> Vec m) (BW : Fin r -> Vec m),
      SpanInj W ->
      forall (R : List (Mat m)),
        R.length <= k - c - 2 * (r - 1) ->
        (forall A, List.Mem A R ->
          Not (vecAdd (BW (Fin.mk 0 (by omega))) (mulVec A (W (Fin.mk 0 (by omega)))) = vecZero)) ->
        (forall z : Vec m,
          (R.filter (fun A => decEq (vecAdd (BW (Fin.mk 0 (by omega))) (mulVec A (W (Fin.mk 0 (by omega))))) z)).length <= c) ->
        Exists fun B : Mat m =>
          (forall j : Fin r, mulVec B (W j) = BW j) /\
          (forall A, List.Mem A R -> IsSingular (matAdd B A)) := by
  intro d
  induction d with
  | zero =>
      intro r hrm hr1 W BW hW R hRlen _ _
      have hr_eq : r = m := by omega
      have hzero : k <= c + 2 * (r - 1) := by
        by_cases hgt : c + 2 * (r - 1) < k
        next =>
          have h1 := (hSafe.2 m k c r hm hk hc1 hck hr1 (by omega) hgt).1
          omega
        next => omega
      have hRnil : R = [] := by
        cases R with
        | nil => rfl
        | cons _ _ => simp at hRlen; omega
      cases extend_lin_indep 0 r hrm W hW with
      | intro U hWU =>
        cases exists_linear_on_joint hrm hWU BW (fun i => Fin.elim0 i) with
        | intro B hB =>
          refine Exists.intro B (And.intro ?_ ?_)
          next =>
            intro j
            have h1 := hB.1 (basisVec j)
            rwa [spanMap_basis, spanMap_basis] at h1
          next =>
            intro A hmem; rw [hRnil] at hmem; cases hmem
  | succ d' ih =>
      intro r hrm hr1 W BW hW R hRlen hRnz hRmult
      let isAlive : Mat m -> Bool := fun A =>
        @decide (SpanInj (fun j => vecAdd (BW j) (mulVec A (W j)))) (Classical.propDecidable _)
      let R' := R.filter isAlive
      have hR'sub : forall A, List.Mem A R' -> List.Mem A R := fun A h => (List.mem_filter.mp h).1
      have hR'alive : forall A, List.Mem A R' ->
          SpanInj (fun j => vecAdd (BW j) (mulVec A (W j))) := by
        intro A h
        have hp := (List.mem_filter.mp h).2
        simp only [isAlive] at hp
        exact @of_decide_eq_true _ (Classical.propDecidable _) hp
      have hDead_sing : forall B : Mat m,
          (forall j : Fin r, mulVec B (W j) = BW j) ->
          forall A, List.Mem A R -> Not (List.Mem A R') -> IsSingular (matAdd B A) := by
        intro B hBW A hmem hnot
        have hnotInj : Not (SpanInj (fun j => vecAdd (BW j) (mulVec A (W j)))) := by
          intro hInj
          apply hnot
          have ha : isAlive A = true := by
            unfold isAlive
            exact @decide_eq_true _ (Classical.propDecidable _) hInj
          exact List.mem_filter.mpr (And.intro hmem ha)
        have hex : Exists fun w : Vec r =>
            Not (w = vecZero) /\ spanMap (fun j => vecAdd (BW j) (mulVec A (W j))) w = vecZero := by
          by_cases h : Exists fun w : Vec r =>
              Not (w = vecZero) /\ spanMap (fun j => vecAdd (BW j) (mulVec A (W j))) w = vecZero
          next => exact h
          next =>
            exfalso; apply hnotInj; intro w hw
            by_cases hwz : w = vecZero
            next => exact hwz
            next => exact False.elim (h (Exists.intro w (And.intro hwz hw)))
        cases hex with
        | intro w hw =>
          refine Exists.intro (spanMap W w) (And.intro (fun hz => hw.1 (hW w hz)) ?_)
          rw [mulVec_spanMap]
          have hfeq : (fun j : Fin r => mulVec (matAdd B A) (W j)) =
              (fun j : Fin r => vecAdd (BW j) (mulVec A (W j))) := by
            funext j; rw [mulVec_matAdd, hBW j]
          rw [hfeq]
          exact hw.2
      have hR'len : R'.length <= R.length := List.length_filter_le isAlive R
      cases hR'eq : R' with
      | nil =>
          cases extend_lin_indep (d' + 1) r hrm W hW with
          | intro U hWU =>
            cases exists_linear_on_joint hrm hWU BW (fun _ => vecZero) with
            | intro B hB =>
              have hBW : forall j : Fin r, mulVec B (W j) = BW j := by
                intro j; have h1 := hB.1 (basisVec j); rwa [spanMap_basis, spanMap_basis] at h1
              refine Exists.intro B (And.intro hBW ?_)
              intro A hmem
              apply hDead_sing B hBW A hmem
              rw [hR'eq]; intro h; cases h
      | cons A0 rest' =>
          let S0 : Fin r -> Vec m := fun j => vecAdd (BW j) (mulVec A0 (W j))
          have hS0Inj : SpanInj S0 := hR'alive A0 (by rw [hR'eq]; exact List.Mem.head rest')
          by_cases hCaseA : Exists fun A1 : Mat m =>
              List.Mem A1 R' /\
              Exists fun w0 : Vec r =>
                forall wb : Vec r,
                  Not (spanMap S0 wb = spanMap (fun j => vecAdd (BW j) (mulVec A1 (W j))) w0)
          next =>
            -- CASE A: Kill A1 and A0 in 1 single new column!
            cases hCaseA with
            | intro A1 hA1 =>
              cases extend_lin_indep (d' + 1) r hrm W hW with
              | intro U hWU =>
                cases case_A_kills_two hrm (U := U) BW A1 A0 hS0Inj hA1.2 with
                | intro u hu =>
                  cases hu with
                  | intro Bv hBv =>
                    let v : Vec m := spanMap U u
                    let W' : Fin (r + 1) -> Vec m := Fin.lastCases v W
                    let BW' : Fin (r + 1) -> Vec m := Fin.lastCases Bv BW
                    have hW'init : (fun j : Fin r => W' j.castSucc) = W := by funext j; simp [W']
                    have hW'last : W' (Fin.last r) = v := by simp [W']
                    have hBW'init : (fun j : Fin r => BW' j.castSucc) = BW := by funext j; simp [BW']
                    have hBW'last : BW' (Fin.last r) = Bv := by simp [BW']
                    have hW'inj : SpanInj W' := by
                      intro x hx
                      rw [<- vecSnoc_eta x, spanMap_snoc, hW'last, hW'init] at hx
                      cases hxl : x (Fin.last r)
                      next =>
                        rw [hxl, Bool.cond_false, vecAdd_zero_left] at hx
                        have hi := hW (vecInit x) hx
                        rw [<- vecSnoc_eta x, hi, hxl]
                        funext j; refine Fin.lastCases (by simp [vecZero]) (fun _ => by simp [vecZero]) j
                      next =>
                        rw [hxl, Bool.cond_true, vecAdd_comm] at hx
                        exfalso
                        exact hBv.1 (hWU (vecInit x) u hx).2
                    have hA0_ne_A1 : Not (A0 = A1) := by
                      intro heq
                      cases hA1.2 with
                      | intro w0 hw0 =>
                        apply hw0 w0
                        simp only [S0, heq]
                    let Rnext := rest'.eraseP (fun X => decEq X A1)
                    have hA1_in_rest' : List.Mem A1 rest' := by
                      have hm := hA1.1
                      rw [hR'eq] at hm
                      cases hm with
                      | head => exact False.elim (hA0_ne_A1 rfl)
                      | tail _ ht => exact ht
                    have hRnext_len : Rnext.length + 1 = rest'.length :=
                      list_eraseP_len_add_one A1 rest' hA1_in_rest'
                    have hR'eq_len : R'.length = rest'.length + 1 := by rw [hR'eq]; rfl
                    have hRnext_bound : Rnext.length <= k - c - 2 * ((r + 1) - 1) := by omega
                    have hRnext_in_R : forall A, List.Mem A Rnext -> List.Mem A R := by
                      intro A hm
                      apply hR'sub A
                      rw [hR'eq]
                      exact List.Mem.tail A0 (list_mem_of_mem_eraseP A1 A rest' hm)
                    have hW0_eq : W' (Fin.mk 0 (by omega)) = W (Fin.mk 0 (by omega)) := by
                      have hcast : (Fin.mk 0 (by omega) : Fin (r + 1)) = (Fin.mk 0 (by omega) : Fin r).castSucc := rfl
                      rw [hcast]; exact congrFun hW'init _
                    have hBW0_eq : BW' (Fin.mk 0 (by omega)) = BW (Fin.mk 0 (by omega)) := by
                      have hcast : (Fin.mk 0 (by omega) : Fin (r + 1)) = (Fin.mk 0 (by omega) : Fin r).castSucc := rfl
                      rw [hcast]; exact congrFun hBW'init _
                    have hRnext_nz : forall A, List.Mem A Rnext ->
                        Not (vecAdd (BW' (Fin.mk 0 (by omega))) (mulVec A (W' (Fin.mk 0 (by omega)))) = vecZero) := by
                      intro A hm; rw [hW0_eq, hBW0_eq]; exact hRnz A (hRnext_in_R A hm)
                    have hRnext_mult : forall z : Vec m,
                        (Rnext.filter (fun A => decEq (vecAdd (BW' (Fin.mk 0 (by omega))) (mulVec A (W' (Fin.mk 0 (by omega))))) z)).length <= c := by
                      intro z
                      let q := fun A : Mat m => decEq (vecAdd (BW (Fin.mk 0 (by omega))) (mulVec A (W (Fin.mk 0 (by omega))))) z
                      have hfeq : (fun A : Mat m => decEq (vecAdd (BW' (Fin.mk 0 (by omega))) (mulVec A (W' (Fin.mk 0 (by omega))))) z) = q := by
                        funext A; simp only [q, hW0_eq, hBW0_eq]
                      rw [hfeq]
                      have h1 : (Rnext.filter q).length <= (rest'.filter q).length :=
                        list_filter_eraseP_le A1 q rest'
                      have h2 : (rest'.filter q).length <= (R'.filter q).length := by
                        rw [hR'eq]; cases hq : q A0 <;> simp [List.filter, hq]
                      have h3 : (R'.filter q).length <= (R.filter q).length :=
                        list_filter_filter_le isAlive q R
                      exact Nat.le_trans h1 (Nat.le_trans h2 (Nat.le_trans h3 (hRmult z)))
                    cases ih (r + 1) (by omega) (by omega) W' BW' hW'inj Rnext hRnext_bound hRnext_nz hRnext_mult with
                    | intro B hB =>
                      have hBW : forall j : Fin r, mulVec B (W j) = BW j := by
                        intro j
                        have h1 := hB.1 j.castSucc
                        simpa [W', BW'] using h1
                      have hBv_eq : mulVec B v = Bv := by
                        have h1 := hB.1 (Fin.last r)
                        simpa [W', BW'] using h1
                      have hSing_A1 : IsSingular (matAdd B A1) := by
                        cases hBv.2.1 with
                        | intro wa hwa =>
                          refine Exists.intro (vecAdd v (spanMap W wa)) (And.intro ?_ ?_)
                          next =>
                            intro hz
                            rw [vecAdd_comm] at hz
                            exact hBv.1 (hWU wa u hz).2
                          next =>
                            rw [mulVec_matAdd, mulVec_add_right, mulVec_add_right, hBv_eq]
                            have hbw : mulVec B (spanMap W wa) = spanMap BW wa := by
                              rw [mulVec_spanMap]
                              have hfeq : (fun j => mulVec B (W j)) = BW := by funext j; exact hBW j
                              rw [hfeq]
                            rw [hbw, mulVec_spanMap A1 W wa]
                            have hre : vecAdd (vecAdd Bv (spanMap BW wa)) (vecAdd (mulVec A1 v) (spanMap (fun j => mulVec A1 (W j)) wa)) =
                                vecAdd (vecAdd Bv (mulVec A1 v)) (vecAdd (spanMap BW wa) (spanMap (fun j => mulVec A1 (W j)) wa)) := by
                              funext i; simp only [vecAdd]
                              cases Bv i <;> cases spanMap BW wa i <;> cases mulVec A1 v i <;>
                                cases spanMap (fun j => mulVec A1 (W j)) wa i <;> rfl
                            rw [hre, spanMap_add_fn BW (fun j => mulVec A1 (W j)) wa, hwa, vecAdd_self]
                      have hSing_A0 : IsSingular (matAdd B A0) := by
                        cases hBv.2.2 with
                        | intro wb hwb =>
                          refine Exists.intro (vecAdd v (spanMap W wb)) (And.intro ?_ ?_)
                          next =>
                            intro hz
                            rw [vecAdd_comm] at hz
                            exact hBv.1 (hWU wb u hz).2
                          next =>
                            rw [mulVec_matAdd, mulVec_add_right, mulVec_add_right, hBv_eq]
                            have hbw : mulVec B (spanMap W wb) = spanMap BW wb := by
                              rw [mulVec_spanMap]
                              have hfeq : (fun j => mulVec B (W j)) = BW := by funext j; exact hBW j
                              rw [hfeq]
                            rw [hbw, mulVec_spanMap A0 W wb]
                            have hre : vecAdd (vecAdd Bv (spanMap BW wb)) (vecAdd (mulVec A0 v) (spanMap (fun j => mulVec A0 (W j)) wb)) =
                                vecAdd (vecAdd Bv (mulVec A0 v)) (vecAdd (spanMap BW wb) (spanMap (fun j => mulVec A0 (W j)) wb)) := by
                              funext i; simp only [vecAdd]
                              cases Bv i <;> cases spanMap BW wb i <;> cases mulVec A0 v i <;>
                                cases spanMap (fun j => mulVec A0 (W j)) wb i <;> rfl
                            rw [hre, spanMap_add_fn BW (fun j => mulVec A0 (W j)) wb, hwb, vecAdd_self]
                      refine Exists.intro B (And.intro hBW ?_)
                      intro A hmem
                      by_cases hA_alive : List.Mem A R'
                      next =>
                        rw [hR'eq] at hA_alive
                        cases hA_alive with
                        | head => exact hSing_A0
                        | tail _ hrest =>
                            by_cases hEq1 : A = A1
                            next => rw [hEq1]; exact hSing_A1
                            next => exact hB.2 A (list_mem_eraseP_of_ne A1 A hEq1 rest' hrest)
                      next =>
                        exact hDead_sing B hBW A hmem hA_alive
          next =>
            -- CASE B: ALL A in R' have the EXACT SAME r-dim image S0!
            have hall_in_S0 : forall A, List.Mem A R' -> forall w : Vec r,
                Exists fun w' : Vec r => spanMap S0 w' = spanMap (fun j => vecAdd (BW j) (mulVec A (W j))) w := by
              intro A hmem w
              by_cases hex : Exists fun w' : Vec r => spanMap S0 w' = spanMap (fun j => vecAdd (BW j) (mulVec A (W j))) w
              next => exact hex
              next =>
                exfalso; apply hCaseA
                refine Exists.intro A (And.intro hmem (Exists.intro w (fun wb hwb => hex (Exists.intro wb hwb))))
            have hR'_eq_S0_surj : forall A, List.Mem A R' -> forall s : Vec r,
                Exists fun w : Vec r => spanMap (fun j => vecAdd (BW j) (mulVec A (W j))) w = spanMap S0 s := by
              intro A hmem s
              let Sa : Fin r -> Vec m := fun j => vecAdd (BW j) (mulVec A (W j))
              have hSaInj : SpanInj Sa := hR'alive A hmem
              let g : Vec r -> Vec r := fun w => Classical.choose (hall_in_S0 A hmem w)
              have hg_spec : forall w, spanMap S0 (g w) = spanMap Sa w :=
                fun w => Classical.choose_spec (hall_in_S0 A hmem w)
              have hginj : forall w1 w2, g w1 = g w2 -> w1 = w2 := by
                intro w1 w2 h12
                have h1 := congrArg (spanMap S0) h12
                rw [hg_spec, hg_spec] at h1
                exact spanInj_injective hSaInj _ _ h1
              cases vec_inj_surj g hginj s with
              | intro w hw =>
                exact Exists.intro w (by rw [<- hg_spec w, hw])
            let f0 : Mat m -> Vec m := fun A => vecAdd (BW (Fin.mk 0 (by omega))) (mulVec A (W (Fin.mk 0 (by omega))))
            have hR'count : R'.length <= c * (2 ^ r - 1) := by
              apply count_in_span_le S0 f0 c R'
              next => intro A hm; exact hRnz A (hR'sub A hm)
              next =>
                intro A hm
                cases hall_in_S0 A hm (basisVec (Fin.mk 0 (by omega))) with
                | intro w' hw' =>
                  rw [spanMap_basis] at hw'
                  exact Exists.intro w' hw'
              next =>
                intro z
                exact Nat.le_trans (list_filter_filter_le isAlive (fun A => decEq (f0 A) z) R) (hRmult z)
            have hgt : c + 2 * (r - 1) < k := by
              have hpos : 1 <= R'.length := by rw [hR'eq]; simp
              omega
            have hsafe_r := (hSafe.2 m k c r hm hk hc1 hck hr1 (by omega) hgt).2
            have hm_sub : m - r = d' + 1 := by omega
            have hR'_le_K : R'.length <= K (d' + 1) := by
              rw [<- hm_sub]
              have hmin : R'.length <= min (k - c - 2 * (r - 1)) (c * (2 ^ r - 1)) := by
                have h1 : R'.length <= k - c - 2 * (r - 1) := Nat.le_trans hR'len hRlen
                omega
              exact Nat.le_trans hmin hsafe_r
            cases extend_lin_indep (d' + 1) r hrm W hW with
            | intro U hWU =>
              cases extend_lin_indep (d' + 1) r hrm S0 hS0Inj with
              | intro T hST =>
                have hsurjST := jointInj_surjective hrm hST
                let projS : Vec m -> Vec r := fun y => Classical.choose (hsurjST y)
                let projT : Vec m -> Vec (d' + 1) := fun y => Classical.choose (Classical.choose_spec (hsurjST y))
                have hST_spec : forall y, vecAdd (spanMap S0 (projS y)) (spanMap T (projT y)) = y :=
                  fun y => Classical.choose_spec (Classical.choose_spec (hsurjST y))
                have hST_uniq : forall y s t, vecAdd (spanMap S0 s) (spanMap T t) = y ->
                    projS y = s /\ projT y = t :=
                  fun y s t h => jointInj_injective hST (projS y) s (projT y) t ((hST_spec y).trans h.symm)
                have hprojT_0 : projT vecZero = vecZero := by
                  have h0 : vecAdd (spanMap S0 vecZero) (spanMap T vecZero) = vecZero := by
                    rw [spanMap_zero, spanMap_zero, vecAdd_self]
                  exact (hST_uniq vecZero vecZero vecZero h0).2
                have hprojT_add : forall x y, projT (vecAdd x y) = vecAdd (projT x) (projT y) := by
                  intro x y
                  have hxy : vecAdd (spanMap S0 (vecAdd (projS x) (projS y)))
                                    (spanMap T (vecAdd (projT x) (projT y))) = vecAdd x y := by
                    rw [spanMap_add, spanMap_add]
                    have hre : vecAdd (vecAdd (spanMap S0 (projS x)) (spanMap S0 (projS y)))
                                      (vecAdd (spanMap T (projT x)) (spanMap T (projT y))) =
                        vecAdd (vecAdd (spanMap S0 (projS x)) (spanMap T (projT x)))
                               (vecAdd (spanMap S0 (projS y)) (spanMap T (projT y))) := by
                      funext i; simp only [vecAdd]
                      cases spanMap S0 (projS x) i <;> cases spanMap S0 (projS y) i <;>
                        cases spanMap T (projT x) i <;> cases spanMap T (projT y) i <;> rfl
                    rw [hre, hST_spec x, hST_spec y]
                  exact (hST_uniq (vecAdd x y) _ _ hxy).2
                have hprojT_T : forall t : Vec (d' + 1), projT (spanMap T t) = t := by
                  intro t
                  have h1 : vecAdd (spanMap S0 vecZero) (spanMap T t) = spanMap T t := by
                    rw [spanMap_zero, vecAdd_zero_left]
                  exact (hST_uniq (spanMap T t) vecZero t h1).2
                let projMat : Mat m -> Mat (d' + 1) :=
                  fun A => matOfLinear (fun u => projT (mulVec A (spanMap U u)))
                have hprojMat_apply : forall (A : Mat m) (u : Vec (d' + 1)),
                    mulVec (projMat A) u = projT (mulVec A (spanMap U u)) := by
                  intro A u
                  apply mulVec_matOfLinear
                  next => rw [spanMap_zero, mulVec_zero, hprojT_0]
                  next => intro x y; rw [spanMap_add, mulVec_add_right, hprojT_add]
                let Rbar : List (Mat (d' + 1)) := R'.map projMat
                have hRbar_len : Rbar.length <= K (d' + 1) := by
                  simp only [Rbar, List.length_map]; exact hR'_le_K
                cases hIH (d' + 1) (by omega) (by omega) Rbar hRbar_len with
                | intro Bbar hBbar =>
                  let BU : Fin (d' + 1) -> Vec m := fun j => spanMap T (mulVec Bbar (basisVec j))
                  cases exists_linear_on_joint hrm hWU BW BU with
                  | intro B hB =>
                    have hBW : forall j : Fin r, mulVec B (W j) = BW j := by
                      intro j; have h1 := hB.1 (basisVec j); rwa [spanMap_basis, spanMap_basis] at h1
                    have hBU : forall u : Vec (d' + 1), mulVec B (spanMap U u) = spanMap T (mulVec Bbar u) := by
                      intro u
                      rw [hB.2 u]
                      have h1 := linear_spanMap (spanMap T) (spanMap_zero T) (spanMap_add T) (fun j => mulVec Bbar (basisVec j)) u
                      have h2 := mulVec_spanMap Bbar basisVec u
                      rw [spanMap_basisVec_id u] at h2
                      rw [h2, h1]
                    refine Exists.intro B (And.intro hBW ?_)
                    intro A hmem
                    by_cases hA_alive : List.Mem A R'
                    next =>
                      have hmem_bar : List.Mem (projMat A) Rbar := List.mem_map_of_mem hA_alive
                      cases hBbar (projMat A) hmem_bar with
                      | intro u hu =>
                        have hpt0 : projT (mulVec (matAdd B A) (spanMap U u)) = vecZero := by
                          rw [mulVec_matAdd, hprojT_add, hBU u, hprojT_T, <- hprojMat_apply A u, <- mulVec_matAdd]
                          exact hu.2
                        have hinS0 : mulVec (matAdd B A) (spanMap U u) =
                            spanMap S0 (projS (mulVec (matAdd B A) (spanMap U u))) := by
                          have h1 := hST_spec (mulVec (matAdd B A) (spanMap U u))
                          rw [hpt0, spanMap_zero, vecAdd_zero_right] at h1
                          exact h1.symm
                        cases hR'_eq_S0_surj A hA_alive (projS (mulVec (matAdd B A) (spanMap U u))) with
                        | intro w hw =>
                          refine Exists.intro (vecAdd (spanMap W w) (spanMap U u)) (And.intro ?_ ?_)
                          next =>
                            intro hz
                            exact hu.1 (hWU w u hz).2
                          next =>
                            rw [mulVec_add_right, mulVec_spanMap]
                            have hfeq : (fun j => mulVec (matAdd B A) (W j)) =
                                (fun j => vecAdd (BW j) (mulVec A (W j))) := by
                              funext j; rw [mulVec_matAdd, hBW j]
                            rw [hfeq, hw, <- hinS0, vecAdd_self]
                    next =>
                      exact hDead_sing B hBW A hmem hA_alive

/-- MASTER COVERING THEOREM (ALL m >= 1, ANY SafeBound K):
    Every list L of <= K m matrices in M_m(F_2) admits a common singular trap shift B! -/
theorem safe_bound_kills_all (K : Nat -> Nat) (hSafe : SafeBound K) :
    forall (m : Nat), 1 <= m -> forall (L : List (Mat m)), L.length <= K m ->
      Exists fun B : Mat m => forall A, List.Mem A L -> IsSingular (matAdd B A) := by
  have hstrong : forall (bound m : Nat), m < bound -> 1 <= m ->
      forall (L : List (Mat m)), L.length <= K m ->
        Exists fun B : Mat m => forall A, List.Mem A L -> IsSingular (matAdd B A) := by
    intro bound
    induction bound with
    | zero => intro m hlt; omega
    | succ bound ih_b =>
      intro m hlt hm L hLen
      have ih : forall m' : Nat, 1 <= m' -> m' < m -> forall (L' : List (Mat m')), L'.length <= K m' ->
          Exists fun B' : Mat m' => forall A, List.Mem A L' -> IsSingular (matAdd B' A) :=
        fun m' hm' hlt' => ih_b m' (by omega) hm'
      cases L with
      | nil => exact Exists.intro (fun _ _ => false) (fun _ h => by cases h)
      | cons A0 rest =>
          by_cases hm1 : m = 1
          next =>
            subst hm1
            have hrest_nil : rest = [] := by
              have hK1 : K 1 = 1 := hSafe.1
              rw [hK1] at hLen
              cases rest with
              | nil => rfl
              | cons _ _ => simp at hLen
            refine Exists.intro A0 ?_
            intro A hmem
            cases hmem with
            | head =>
                refine Exists.intro (basisVec (Fin.mk 0 (by decide)))
                  (And.intro (basisVec_ne_zero _) ?_)
                rw [mulVec_matAdd, vecAdd_self]
            | tail _ ht => rw [hrest_nil] at ht; cases ht
          next =>
            have hm2 : 2 <= m := by omega
            let L' := A0 :: rest
            let e0 : Vec m := basisVec (Fin.mk 0 (by omega))
            have hL'pos : 1 <= L'.length := by simp [L']
            cases exists_max_fiber (fun A : Mat m => mulVec A e0) L' hL'pos with
            | intro yStar hyStar =>
              let pHit : Mat m -> Bool := fun A => decEq (mulVec A e0) yStar
              let c := (L'.filter pHit).length
              have hc1 : 1 <= c := hyStar.1
              have hck : c <= L'.length := List.length_filter_le pHit L'
              let R := L'.filter (fun A => !(pHit A))
              have hsplit := list_filter_split_len pHit L'
              have hc_def : c = (L'.filter pHit).length := rfl
              have hR_def : R.length = (L'.filter (fun A => !(pHit A))).length := rfl
              have hRlen : R.length <= L'.length - c - 2 * (1 - 1) := by omega
              let W1 : Fin 1 -> Vec m := fun _ => e0
              let BW1 : Fin 1 -> Vec m := fun _ => yStar
              have hW1inj : SpanInj W1 := by
                intro x hx
                have h1 : spanMap W1 x = cond (x (Fin.mk 0 (by decide))) e0 vecZero := by
                  simp only [spanMap, vecAdd_zero_right, W1]; rfl
                rw [h1] at hx
                cases h0 : x (Fin.mk 0 (by decide))
                next =>
                  funext i
                  have hi : i = Fin.mk 0 (by decide) := Fin.ext (by have := i.isLt; omega)
                  rw [hi, h0]; rfl
                next =>
                  rw [h0, Bool.cond_true] at hx
                  exact False.elim (basisVec_ne_zero _ hx)
              have hRnz : forall A, List.Mem A R ->
                  Not (vecAdd (BW1 (Fin.mk 0 (by decide))) (mulVec A (W1 (Fin.mk 0 (by decide)))) = vecZero) := by
                intro A hmem hz
                have hm' := List.mem_filter.mp hmem
                have heq : mulVec A e0 = yStar := ((vecAdd_eq_zero_iff yStar (mulVec A e0)).mp hz).symm
                have hpt : pHit A = true := (decEq_true_iff (mulVec A e0) yStar).mpr heq
                simp [hpt] at hm'
              have hRmult : forall z : Vec m,
                  (R.filter (fun A => decEq (vecAdd (BW1 (Fin.mk 0 (by decide))) (mulVec A (W1 (Fin.mk 0 (by decide))))) z)).length <= c := by
                intro z
                have hfeq : (fun A : Mat m => decEq (vecAdd yStar (mulVec A e0)) z) =
                    (fun A : Mat m => decEq (mulVec A e0) (vecAdd yStar z)) := by
                  funext A
                  cases h1 : decEq (vecAdd yStar (mulVec A e0)) z <;>
                    cases h2 : decEq (mulVec A e0) (vecAdd yStar z)
                  next => rfl
                  next =>
                    exfalso
                    have heq2 := (decEq_true_iff _ _).mp h2
                    have heq1 : vecAdd yStar (mulVec A e0) = z := by
                      rw [heq2, <- vecAdd_assoc, vecAdd_self, vecAdd_zero_left]
                    exact (decEq_false_iff _ _).mp h1 heq1
                  next =>
                    exfalso
                    have heq1 := (decEq_true_iff _ _).mp h1
                    have heq2 : mulVec A e0 = vecAdd yStar z := by
                      have h3 := congrArg (vecAdd yStar) heq1
                      rwa [<- vecAdd_assoc, vecAdd_self, vecAdd_zero_left] at h3
                    exact (decEq_false_iff _ _).mp h2 heq2
                  next => rfl
                have h1 := list_filter_filter_le (fun A => !(pHit A))
                    (fun A => decEq (vecAdd yStar (mulVec A e0)) z) L'
                simp only [R, BW1, W1]
                rw [hfeq]
                rw [hfeq] at h1
                exact Nat.le_trans h1 (hyStar.2 (vecAdd yStar z))
              cases loop_extend_trap K hSafe ih hm2 L'.length c hLen hc1 hck (m - 1) 1 (by omega) (by decide) W1 BW1 hW1inj R hRlen hRnz hRmult with
              | intro B hB =>
                refine Exists.intro B ?_
                intro A hmem
                by_cases hhit : mulVec A e0 = yStar
                next =>
                  refine Exists.intro e0 (And.intro (basisVec_ne_zero _) ?_)
                  rw [mulVec_matAdd, hB.1 (Fin.mk 0 (by decide)), hhit]
                  exact vecAdd_self _
                next =>
                  apply hB.2 A
                  have hpf : pHit A = false := (decEq_false_iff (mulVec A e0) yStar).mpr hhit
                  exact List.mem_filter.mpr (And.intro hmem (by simp [hpf]))
  exact fun m hm L hLen => hstrong (m + 1) m (Nat.lt_succ_self m) hm L hLen

-- =========================================================================
-- SECTION 6: Exact Diagonal-Sum Parity Theorem (reused from CatOS v4.28)
-- =========================================================================

def xorSumVec : {m : Nat} -> (Vec m -> Bool) -> Bool
  | 0, f => f (fun i => Fin.elim0 i)
  | _ + 1, f => xor (xorSumVec (fun v => f (vecSnoc v false)))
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
  | succ _ => simp only [xorSumVec]; exact xor_self_b _

theorem xorSumVec_const_false : forall (m : Nat),
    xorSumVec (fun _ : Vec m => false) = false
  | 0 => rfl
  | _ + 1 => by simp only [xorSumVec]; exact xor_self_b _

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
    funext j; simp
  rw [hrow, dot_vecSnoc]

theorem mulVec_blockMat_last {m : Nat} (M : Mat m) (u v : Vec m) (c : Bool)
    (z : Vec m) (t : Bool) :
    mulVec (blockMat M u v c) (vecSnoc z t) (Fin.last m) =
      xor (c && t) (dot v z) := by
  unfold mulVec
  have hrow : blockMat M u v c (Fin.last m) = vecSnoc v c := by
    funext j; simp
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
                simpa [vecZero] using this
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
                intro h; have := congrFun h (Fin.last m); simp [vecZero] at this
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
        next => intro h; have := congrFun h (Fin.last m); simp [vecZero] at this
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
              refine Fin.lastCases (by simp [vecZero]) (fun _ => by simp [vecZero]) i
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
  next => simp [matAdd, diagMat]
  next =>
    intro j'
    have hne : Not (Fin.last m = j'.castSucc) := fun h => fin_castSucc_ne_last j' h.symm
    simp [matAdd, diagMat, hne]
  next =>
    intro i'
    have hne : Not (i'.castSucc = Fin.last m) := fin_castSucc_ne_last i'
    simp [matAdd, diagMat, hne]
  next =>
    intro i' j'
    simp [matAdd, diagMat, Fin.castSucc_inj]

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
  | [] => by simpa [xorDetList] using xorSumVec_const_false m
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

def IsEvenWitness {m : Nat} (L : List (Mat m)) : Prop :=
  forall B : Mat m, xorDetList B L = true

def IsOddWitness {m : Nat} (L : List (Mat m)) : Prop :=
  forall B : Mat m, xorDetList B L = !(det2 B)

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

def evenCeil (n : Nat) : Nat := n + (n % 2)

theorem even_witness_lb_of_safe (K : Nat -> Nat) (hSafe : SafeBound K)
    {m : Nat} (hm : 1 <= m) (L : List (Mat m)) (hW : IsEvenWitness L) :
    evenCeil (K m + 1) <= L.length := by
  have hGt : K m + 1 <= L.length := by
    by_cases hle : L.length <= K m
    next =>
      cases safe_bound_kills_all K hSafe m hm L hle with
      | intro B hB =>
        have hF := xorDetList_false_of_all_singular B L hB
        have hT := hW B
        rw [hF] at hT
        cases hT
    next => omega
  have hEven := even_witness_length_even hm L hW
  unfold evenCeil
  omega

theorem odd_witness_lb_of_safe (K : Nat -> Nat) (hSafe : SafeBound K)
    {m : Nat} (hm : 1 <= m) (L : List (Mat m)) (hW : IsOddWitness L) :
    evenCeil (K m + 1) - 1 <= L.length := by
  let Z : Mat m := fun _ _ => false
  have hEvenW : IsEvenWitness (Z :: L) := by
    intro B
    have hBZ : matAdd B Z = B := by funext i j; exact xor_false_b _
    simp only [xorDetList, hBZ, hW B]
    cases det2 B <;> rfl
  have hLb := even_witness_lb_of_safe K hSafe hm (Z :: L) hEvenW
  simp only [List.length_cons] at hLb
  omega

-- =========================================================================
-- SECTION 7: UNIVERSAL ASYMPTOTIC (2 - o(1)) m FAMILY + EXACT K_safe LADDER!
-- =========================================================================

/-- Closed-form (2 - 1/s) m - 2^(s-1) family for EVERY integer s >= 2. -/
def KSlope (s m : Nat) : Nat :=
  if m = 0 then 0 else if m = 1 then 1 else max ((3 * m) / 2) (2 * m - m / s - 2 ^ (s - 1))

theorem KSlope_ge2 (s m : Nat) (hm : 2 <= m) :
    KSlope s m = max ((3 * m) / 2) (2 * m - m / s - 2 ^ (s - 1)) := by
  have h0 : Not (m = 0) := by omega
  have h1 : Not (m = 1) := by omega
  simp [KSlope, h0, h1]

theorem pow_two_ge_add_self : forall (n : Nat), 1 <= n -> 2 ^ (n - 1) + n <= 2 ^ n
  | 0, h => by omega
  | 1, _ => by decide
  | 2, _ => by decide
  | n + 2, _ => by
      have ih := pow_two_ge_add_self (n + 1) (by omega)
      have h1 : 2 ^ (n + 2) = 2 * 2 ^ (n + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      have h2 : 2 ^ (n + 1) = 2 * 2 ^ n := by rw [Nat.pow_succ, Nat.mul_comm]
      have hp : 1 <= 2 ^ n := Nat.pow_pos (by decide : 0 < 2)
      have hsub1 : n + 2 - 1 = n + 1 := by omega
      have hsub2 : n + 1 - 1 = n := by omega
      rw [hsub1]
      rw [hsub2] at ih
      omega

theorem safeBound_KSlope (s : Nat) (hs : 2 <= s) : SafeBound (KSlope s) := by
  constructor
  next => simp [KSlope]
  next =>
    intro m k c r hm hk hc1 hck hr1 hrm hgt
    rw [KSlope_ge2 s m hm] at hk
    have hpow_ge2 : 2 <= 2 ^ (s - 1) := by
      have h1 : 1 <= s - 1 := by omega
      have h2 : 2 ^ 1 <= 2 ^ (s - 1) := Nat.pow_le_pow_right (by decide : 0 < 2) h1
      simpa using h2
    have hsub_le_p : 2 * m - m / s - 2 ^ (s - 1) <= 2 * m - 2 ^ (s - 1) :=
      Nat.sub_le_sub_right (Nat.sub_le (2 * m) (m / s)) (2 ^ (s - 1))
    have hrl : r < m := by
      by_cases hm2 : m = 2
      next =>
        subst hm2
        have hkm : k <= 3 := by omega
        omega
      next =>
        have hkm : k <= 2 * m - 2 := by omega
        omega
    refine And.intro hrl ?_
    by_cases hmr1 : m - r = 1
    next =>
      have hK1 : KSlope s (m - r) = 1 := by rw [hmr1]; simp [KSlope]
      rw [hK1]
      by_cases hm2 : m = 2
      next =>
        have hr_eq : r = 1 := by omega
        subst hr_eq
        by_cases hc2 : c = 1
        next =>
          subst hc2
          have h1 : 1 * (2 ^ 1 - 1) = 1 := by decide
          omega
        next =>
          have hkm : k <= 3 := by omega
          omega
      next =>
        have hkm : k <= 2 * m - 2 := by omega
        omega
    next =>
      have hmr_ge2 : 2 <= m - r := by omega
      rw [KSlope_ge2 s (m - r) hmr_ge2]
      by_cases hc2 : 2 <= c
      next =>
        have hdiv_mono : (m - r) / s <= m / s := Nat.div_le_div_right (Nat.sub_le m r)
        omega
      next =>
        have hc_eq : c = 1 := by omega
        subst hc_eq
        by_cases hrs : s <= r
        next =>
          have hdiv_step : (m - r) / s + 1 <= m / s := by
            have h1 : (m - r) + s <= m := by omega
            have h2 : ((m - r) + s) / s <= m / s := Nat.div_le_div_right h1
            rw [Nat.add_div_right (m - r) (by omega : 0 < s)] at h2
            exact h2
          omega
        next =>
          by_cases h3m : k <= (3 * m) / 2
          next =>
            by_cases hr1' : r = 1
            next =>
              subst hr1'
              have h1 : 1 * (2 ^ 1 - 1) = 1 := by decide
              omega
            next =>
              omega
          next =>
            have hpow_s : 2 ^ s = 2 * 2 ^ (s - 1) := by
              cases s with
              | zero => omega
              | succ s' => rw [Nat.pow_succ, Nat.mul_comm]; simp
            have hm_big : 2 ^ s < m := by omega
            have hgap := pow_two_ge_add_self s (by omega)
            have hmr_big : 2 ^ (s - 1) <= m - r := by omega
            have hpow_r : 2 ^ r <= 2 ^ (s - 1) := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
            omega

/-- MASTER THEOREM 1 (ALL-m (2 - o(1)) m Covering & Even Determinant Lower Bound):
    For EVERY s >= 2, EVERY m >= 1, and EVERY exact even witness L in M_m(F_2):
      L.length >= evenCeil (max ((3 * m) / 2) (2 * m - m / s - 2 ^ (s - 1)) + 1). -/
theorem all_m_even_lb_slope_family (s : Nat) (hs : 2 <= s) {m : Nat} (hm : 1 <= m)
    (L : List (Mat m)) (hW : IsEvenWitness L) :
    evenCeil (KSlope s m + 1) <= L.length :=
  even_witness_lb_of_safe (KSlope s) (safeBound_KSlope s hs) hm L hW

theorem all_m_odd_lb_slope_family (s : Nat) (hs : 2 <= s) {m : Nat} (hm : 1 <= m)
    (L : List (Mat m)) (hW : IsOddWitness L) :
    evenCeil (KSlope s m + 1) - 1 <= L.length :=
  odd_witness_lb_of_safe (KSlope s) (safeBound_KSlope s hs) hm L hW

/-- Explicit concrete table function matching exact K_safe(m) for m <= 32,
    extending smoothly via KSlope 5 for all m > 32. -/
def KRecord (m : Nat) : Nat :=
  match m with
  | 0 => 0
  | 1 => 1
  | 2 => 3
  | 3 => 4
  | 4 => 6
  | 5 => 8
  | 6 => 9
  | 7 => 11
  | 8 => 13
  | 9 => 15
  | 10 => 16
  | 11 => 18
  | 12 => 20
  | 13 => 22
  | 14 => 24
  | 15 => 25
  | 16 => 27
  | 17 => 29
  | 18 => 31
  | 19 => 33
  | 20 => 34
  | 21 => 36
  | 22 => 38
  | 23 => 40
  | 24 => 42
  | 25 => 44
  | 26 => 45
  | 27 => 47
  | 28 => 49
  | 29 => 51
  | 30 => 53
  | 31 => 55
  | 32 => 56
  | n => KSlope 5 n

def checkSafeRow (K : Nat -> Nat) (m : Nat) : Bool :=
  let km := K m
  (List.range km).all fun c0 =>
    let c := c0 + 1
    (List.range m).all fun r0 =>
      let r := r0 + 1
      if c + 2 * (r - 1) < km then
        decide (r < m) && decide (min (km - c - 2 * (r - 1)) (c * (2 ^ r - 1)) <= K (m - r))
      else true

def checkSafeTable32 : Bool :=
  (List.range 31).all fun m0 => checkSafeRow KRecord (m0 + 2)

theorem checkSafeTable32_true : checkSafeTable32 = true := by decide

theorem KRecord_ge_KSlope5 (m : Nat) : KSlope 5 m <= KRecord m := by
  by_cases h : m <= 32
  next =>
    revert h
    have haux : forall n, n <= 32 -> KSlope 5 n <= KRecord n := by
      have hdec : (List.range 33).all (fun n => decide (KSlope 5 n <= KRecord n)) = true := by decide
      intro n hn
      have hmem : List.Mem n (List.range 33) := List.mem_range.mpr (by omega)
      exact of_decide_eq_true (List.all_eq_true.mp hdec n hmem)
    exact haux m
  next =>
    have hgt : 32 < m := by omega
    cases m with
    | zero => omega
    | succ m1 =>
      match m1 with
      | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 => omega
      | n + 32 => simp [KRecord]

theorem safeBound_KRecord : SafeBound KRecord := by
  constructor
  next => decide
  next =>
    intro m k c r hm hk hc1 hck hr1 hrm hgt
    by_cases hm32 : m <= 32
    next =>
      have hm_mem : List.Mem (m - 2) (List.range 31) := List.mem_range.mpr (by omega)
      have hrow := List.all_eq_true.mp checkSafeTable32_true (m - 2) hm_mem
      have hmeq : m - 2 + 2 = m := by omega
      rw [hmeq] at hrow
      unfold checkSafeRow at hrow
      have hc_mem : List.Mem (c - 1) (List.range (KRecord m)) := List.mem_range.mpr (by omega)
      have hr_mem : List.Mem (r - 1) (List.range m) := List.mem_range.mpr (by omega)
      have h1 := List.all_eq_true.mp (List.all_eq_true.mp hrow (c - 1) hc_mem) (r - 1) hr_mem
      have hce : c - 1 + 1 = c := by omega
      have hre : r - 1 + 1 = r := by omega
      rw [hce, hre] at h1
      have hgt' : c + 2 * (r - 1) < KRecord m := by omega
      simp only [hgt', ite_true, Bool.and_eq_true, decide_eq_true_eq] at h1
      refine And.intro h1.1 ?_
      have hmono : min (k - c - 2 * (r - 1)) (c * (2 ^ r - 1)) <=
          min (KRecord m - c - 2 * (r - 1)) (c * (2 ^ r - 1)) := by omega
      exact Nat.le_trans hmono h1.2
    next =>
      have hm_gt : 32 < m := by omega
      have hKeq : KRecord m = KSlope 5 m := by
        cases m with
        | zero => omega
        | succ m1 =>
          match m1 with
          | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 => omega
          | n + 32 => rfl
      rw [hKeq] at hk
      have hs5 := (safeBound_KSlope 5 (by decide)).2 m k c r hm hk hc1 hck hr1 hrm hgt
      exact And.intro hs5.1 (Nat.le_trans hs5.2 (KRecord_ge_KSlope5 (m - r)))

/-- MASTER THEOREM 2 (EXACT m = 4 WITHOUT bv_decide / SAT / GPU!):
    For EVERY exact even witness L in M_4(F_2), L.length >= 8 (and odd >= 7)! -/
theorem m4_even_lb_8_pure_algebra (L : List (Mat 4)) (hW : IsEvenWitness L) : 8 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m4_odd_lb_7_pure_algebra (L : List (Mat 4)) (hW : IsOddWitness L) : 7 <= L.length :=
  odd_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

/-- MASTER THEOREM 3 (NEW WORLD RECORDS m = 5, 6, 7, 8, 16, 32!):
    - m = 5:  t_even*(5) >= 10, t_odd*(5) >= 9  (eliminates t = 7, 8!)
    - m = 6:  t_even*(6) >= 10, t_odd*(6) >= 9
    - m = 7:  t_even*(7) >= 12, t_odd*(7) >= 11
    - m = 8:  t_even*(8) >= 14, t_odd*(8) >= 13
    - m = 16: t_even*(16) >= 28, t_odd*(16) >= 27
    - m = 32: t_even*(32) >= 58, t_odd*(32) >= 57 -/
theorem m5_even_lb_10 (L : List (Mat 5)) (hW : IsEvenWitness L) : 10 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m5_odd_lb_9 (L : List (Mat 5)) (hW : IsOddWitness L) : 9 <= L.length :=
  odd_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m6_even_lb_10 (L : List (Mat 6)) (hW : IsEvenWitness L) : 10 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m7_even_lb_12 (L : List (Mat 7)) (hW : IsEvenWitness L) : 12 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m8_even_lb_14 (L : List (Mat 8)) (hW : IsEvenWitness L) : 14 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m16_even_lb_28 (L : List (Mat 16)) (hW : IsEvenWitness L) : 28 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

theorem m32_even_lb_58 (L : List (Mat 32)) (hW : IsEvenWitness L) : 58 <= L.length :=
  even_witness_lb_of_safe KRecord safeBound_KRecord (by decide) L hW

#print axioms safe_bound_kills_all
#print axioms all_m_even_lb_slope_family
#print axioms all_m_odd_lb_slope_family
#print axioms m4_even_lb_8_pure_algebra
#print axioms m4_odd_lb_7_pure_algebra
#print axioms m5_even_lb_10
#print axioms m5_odd_lb_9
#print axioms m8_even_lb_14
#print axioms m16_even_lb_28
#print axioms m32_even_lb_58

end CatOSv430AllM2MLowerBound
