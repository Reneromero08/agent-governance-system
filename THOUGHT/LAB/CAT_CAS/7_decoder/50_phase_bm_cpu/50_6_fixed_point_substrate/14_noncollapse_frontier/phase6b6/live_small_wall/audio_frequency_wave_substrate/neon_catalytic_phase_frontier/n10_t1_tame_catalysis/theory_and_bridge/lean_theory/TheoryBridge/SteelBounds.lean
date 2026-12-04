-- SPDX-License-Identifier: Apache-2.0
import TheoryBridge.CommRing

/-!
# Deliverable 2: Steel Probe Formalization (`TheoryBridge.SteelBounds`)

Machine-checks the sharpest provable upper bounds and exact separation theorems
from our Steel Probe (zero Mathlib, zero `sorry`, zero `native_decide`):

1. **`affine_passive_degree_bound` (Steel Theorem S2 — ALL `r ≥ 2`, ALL `t ≥ 0`):**
   Over EVERY torsion-free commutative ring `CharZeroCRing R` and ANY number of work
   registers `m = r - 1`, ANY clean passive-output program whose work-register updates
   are purely affine / `SL_{r-1}`-linear (so state `k` has shifted coordinates
   `R_i + b_{k, i} * x` for arbitrary shift vectors `b_k : Fin m → R` and arbitrary
   multivariate output polynomials `F_k` of arbitrary degree) satisfies:
     `∑_{k=0}^{t-1} F_k(R + b_k * x) = f(x)  ⟹  ∀ d ≥ t, f d = 0`
   i.e. `deg f ≤ t - 1` INDEPENDENT OF `r`!
   Proved from first principles via multivariate formal power series `FPS m R` and
   pairwise-commuting first-order differential annihilators `L b = ∂_x - ∑_i b_i ∂_{R_i}`.

2. **`heisenberg_coboundary_deficit` (Steel Theorem S3 at `r = 3, w = (1, 2)`):**
   For ALL `t ≥ 4`, ALL `N ≥ 2*t - 2`, and ALL `v`-degree caps `d ≤ (N - 1) / 2`,
   `t * (d + 1) < (d + 1) * (N - d + 1)` — certifying the strict coboundary parameter
   deficit across every `v`-degree subspace simultaneously.

3. **`opus_target_separations`:**
   Exact zero-axiom `Nat` rational-separator proofs certifying that every one of Opus's
   7 target cells (`N(4,6)≥14`, `N(4,7)≥17`, `N(4,8)≥20`, `N(5,5)≥13`, `N(5,6)≥18`,
   `N(6,5)≥17`, `N(6,6)≥23`) strictly beats the current world record, plus our bonus
   non-triangular `w = (1, 1, 2)` `Θ(m^4)` matrix-powering beat `log_11 6 < 3/4 < log_13 8`.
-/

namespace TheoryBridge

universe u

/-! ## 1. Multivariate Formal Power Series & Commuting Annihilators `L b = ∂_x - ∑ b_i ∂_{R_i}` -/

/-- Multivariate formal power series in `x` and `m` work-register variables `R_0, ..., R_{m-1}`:
    `P dx e` is the coefficient of `x^dx * ∏_{i < m} R_i^{e i}`. -/
abbrev FPS (m : Nat) (R : Type u) := Nat → (Fin m → Nat) → R

namespace FPS

variable {m : Nat} {R : Type u} [CRing R]

/-- Multi-index increment at coordinate `i`. -/
def incAt (e : Fin m → Nat) (i : Fin m) : Fin m → Nat :=
  fun j => if j = i then e j + 1 else e j

/-- Multi-index decrement at coordinate `i`. -/
def decAt (e : Fin m → Nat) (i : Fin m) : Fin m → Nat :=
  fun j => if j = i then e j - 1 else e j

theorem incAt_comm (e : Fin m → Nat) (i j : Fin m) :
    incAt (incAt e i) j = incAt (incAt e j) i := by
  funext k
  simp only [incAt]
  by_cases hkj : k = j <;> by_cases hki : k = i
  · subst hkj; subst hki; simp
  · subst hkj; simp [hki]
  · subst hki; simp [hkj]
  · simp [hkj, hki]

theorem decAt_incAt (e : Fin m → Nat) (i : Fin m) :
    decAt (incAt e i) i = e := by
  funext k
  simp only [decAt, incAt]
  by_cases h : k = i
  · subst h; simp
  · simp [h]

theorem decAt_incAt_ne (e : Fin m → Nat) {i j : Fin m} (hne : i ≠ j) :
    decAt (incAt e j) i = incAt (decAt e i) j := by
  funext k
  simp only [decAt, incAt]
  by_cases hki : k = i
  · subst hki; simp [hne]
  · by_cases hkj : k = j
    · subst hkj; simp [hki]
    · simp [hki, hkj]

def zero : FPS m R := fun _ _ => 0

def add (P Q : FPS m R) : FPS m R := fun dx e => P dx e + Q dx e

def neg (P : FPS m R) : FPS m R := fun dx e => -(P dx e)

def smul (c : R) (P : FPS m R) : FPS m R := fun dx e => c * P dx e

/-- Constant series `c` (only `(dx = 0, e = 0)` is nonzero). -/
def const (c : R) : FPS m R :=
  fun dx e => if dx = 0 ∧ (∀ i : Fin m, e i = 0) then c else 0

/-- Pure-`x` series `∑_{d} f(d) x^d` (independent of all work registers `R_0..R_{m-1}`). -/
def pureX (f : Nat → R) : FPS m R :=
  fun dx e => if (∀ i : Fin m, e i = 0) then f dx else 0

/-- Multiplication by `x`. -/
def mulX (P : FPS m R) : FPS m R :=
  fun dx e => match dx with
    | 0 => 0
    | dx' + 1 => P dx' e

/-- Multiplication by `R_i`. -/
def mulR (i : Fin m) (P : FPS m R) : FPS m R :=
  fun dx e => if e i = 0 then 0 else P dx (decAt e i)

/-- Multiplication by the shifted variable `R_i + c * x`. -/
def mulShiftedVar (i : Fin m) (c : R) (P : FPS m R) : FPS m R :=
  add (mulR i P) (smul c (mulX P))

/-- Formal partial derivative `∂_x`. -/
def dX (P : FPS m R) : FPS m R :=
  fun dx e => CRing.nsmul (dx + 1) (P (dx + 1) e)

/-- Formal partial derivative `∂_{R_i}`. -/
def dR (i : Fin m) (P : FPS m R) : FPS m R :=
  fun dx e => CRing.nsmul (e i + 1) (P dx (incAt e i))

/-- Finite sum over `0 ≤ k < n` of a family of `FPS m R`. -/
def sumFin : (n : Nat) → (Fin n → FPS m R) → FPS m R
  | 0, _ => zero
  | n + 1, F => add (sumFin n (fun i => F ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
                    (F ⟨n, Nat.lt_succ_self n⟩)

/-- Annihilator derivation `L b := ∂_x - ∑_{i < m} b_i * ∂_{R_i}`. -/
def L (b : Fin m → R) (P : FPS m R) : FPS m R :=
  add (dX P) (neg (sumFin m (fun i => smul (b i) (dR i P))))

/-! ### Basic Linearity Identities -/

theorem add_zero_fps (P : FPS m R) : add P zero = P := by
  funext dx e; exact CRing.add_zero (P dx e)

theorem zero_add_fps (P : FPS m R) : add zero P = P := by
  funext dx e; exact CRing.zero_add (P dx e)

theorem add_comm_fps (P Q : FPS m R) : add P Q = add Q P := by
  funext dx e; exact CRing.add_comm (P dx e) (Q dx e)

theorem add_assoc_fps (P Q S : FPS m R) : add (add P Q) S = add P (add Q S) := by
  funext dx e; exact CRing.add_assoc (P dx e) (Q dx e) (S dx e)

theorem add_neg_fps (P : FPS m R) : add P (neg P) = zero := by
  funext dx e; exact CRing.add_neg (P dx e)

theorem neg_zero_fps : neg (zero : FPS m R) = zero := by
  funext dx e; exact CRing.neg_zero

theorem neg_add_fps (P Q : FPS m R) : neg (add P Q) = add (neg P) (neg Q) := by
  funext dx e; exact CRing.neg_add_rev (P dx e) (Q dx e)

theorem neg_neg_fps (P : FPS m R) : neg (neg P) = P := by
  funext dx e; exact CRing.neg_neg (P dx e)

theorem smul_zero_fps (c : R) : smul c (zero : FPS m R) = zero := by
  funext dx e; exact CRing.mul_zero c

theorem smul_add_fps (c : R) (P Q : FPS m R) :
    smul c (add P Q) = add (smul c P) (smul c Q) := by
  funext dx e; exact CRing.left_distrib c (P dx e) (Q dx e)

theorem smul_neg_fps (c : R) (P : FPS m R) : smul c (neg P) = neg (smul c P) := by
  funext dx e; exact CRing.mul_neg c (P dx e)

theorem smul_comm_fps (a b : R) (P : FPS m R) :
    smul a (smul b P) = smul b (smul a P) := by
  funext dx e
  change a * (b * P dx e) = b * (a * P dx e)
  rw [← CRing.mul_assoc, CRing.mul_comm a b, CRing.mul_assoc]

theorem sumFin_zero (n : Nat) : sumFin n (fun _ : Fin n => (zero : FPS m R)) = zero := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin, ih, zero_add_fps]

theorem sumFin_add (n : Nat) (F G : Fin n → FPS m R) :
    sumFin n (fun i => add (F i) (G i)) = add (sumFin n F) (sumFin n G) := by
  induction n with
  | zero =>
    simp only [sumFin, add_zero_fps]
  | succ k ih =>
    simp only [sumFin, ih]
    funext dx e
    change (sumFin k (fun i => F ⟨i.val, _⟩) dx e + sumFin k (fun i => G ⟨i.val, _⟩) dx e) +
           (F ⟨k, _⟩ dx e + G ⟨k, _⟩ dx e) =
           (sumFin k (fun i => F ⟨i.val, _⟩) dx e + F ⟨k, _⟩ dx e) +
           (sumFin k (fun i => G ⟨i.val, _⟩) dx e + G ⟨k, _⟩ dx e)
    rw [CRing.add_assoc, ← CRing.add_assoc (sumFin k (fun i => G ⟨i.val, _⟩) dx e),
        CRing.add_comm (sumFin k (fun i => G ⟨i.val, _⟩) dx e) (F ⟨k, _⟩ dx e),
        CRing.add_assoc (F ⟨k, _⟩ dx e), ← CRing.add_assoc]

theorem sumFin_neg (n : Nat) (F : Fin n → FPS m R) :
    sumFin n (fun i => neg (F i)) = neg (sumFin n F) := by
  induction n with
  | zero => simp only [sumFin, neg_zero_fps]
  | succ k ih => simp only [sumFin, ih, neg_add_fps]

theorem sumFin_smul (n : Nat) (c : R) (F : Fin n → FPS m R) :
    sumFin n (fun i => smul c (F i)) = smul c (sumFin n F) := by
  induction n with
  | zero => simp only [sumFin, smul_zero_fps]
  | succ k ih => simp only [sumFin, ih, smul_add_fps]

theorem sumFin_single (n : Nat) (target : Fin n) (val : FPS m R) :
    sumFin n (fun j => if target = j then val else zero) = val := by
  induction n with
  | zero => exact Fin.elim0 target
  | succ k ih =>
    simp only [sumFin]
    by_cases hlast : target.val = k
    · have hteq : target = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hlast
      have hpre : (fun i : Fin k => if target = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then val else zero) =
                  (fun _ : Fin k => zero) := by
        funext i
        have hne : target ≠ ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
          intro h
          have hv : target.val = i.val := congrArg Fin.val h
          have hilt : i.val < k := i.isLt
          omega
        simp [hne]
      rw [hpre, sumFin_zero, zero_add_fps]
      simp [hteq]
    · have hlt : target.val < k := by
        have htlt : target.val < k + 1 := target.isLt
        omega
      have hne : target ≠ ⟨k, Nat.lt_succ_self k⟩ := by
        intro h; have hv : target.val = k := congrArg Fin.val h; exact hlast hv
      simp only [hne, ite_false, add_zero_fps]
      have hih := ih ⟨target.val, hlt⟩
      have heq : (fun i : Fin k => if target = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then val else zero) =
                 (fun i : Fin k => if (⟨target.val, hlt⟩ : Fin k) = i then val else zero) := by
        funext i
        by_cases hv : target.val = i.val
        · have h1 : target = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := Fin.ext hv
          simp only [h1, ite_true]
        · have h1 : target ≠ ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := fun h => hv (congrArg Fin.val h)
          have h2 : (⟨target.val, hlt⟩ : Fin k) ≠ i := fun h => hv (congrArg Fin.val h)
          simp only [h1, h2, ite_false]
      rw [heq, hih]

theorem sumFin_swap (n1 n2 : Nat) (F : Fin n1 → Fin n2 → FPS m R) :
    sumFin n1 (fun i => sumFin n2 (fun j => F i j)) =
    sumFin n2 (fun j => sumFin n1 (fun i => F i j)) := by
  induction n1 with
  | zero =>
    simp only [sumFin, sumFin_zero]
  | succ k ih =>
    simp only [sumFin, ih, sumFin_add]

/-! ### Linearity and Pairwise Commutativity of `dX`, `dR`, and `L b` -/

theorem dX_zero : dX (zero : FPS m R) = zero := by
  funext dx e; exact CRing.nsmul_zero_right (dx + 1)

theorem dX_add (P Q : FPS m R) : dX (add P Q) = add (dX P) (dX Q) := by
  funext dx e; exact CRing.nsmul_add (dx + 1) _ _

theorem dX_neg (P : FPS m R) : dX (neg P) = neg (dX P) := by
  funext dx e; exact CRing.nsmul_neg (dx + 1) _

theorem dX_smul (c : R) (P : FPS m R) : dX (smul c P) = smul c (dX P) := by
  funext dx e; exact CRing.nsmul_mul_left (dx + 1) c _

theorem dX_sumFin (n : Nat) (F : Fin n → FPS m R) :
    dX (sumFin n F) = sumFin n (fun i => dX (F i)) := by
  induction n with
  | zero => exact dX_zero
  | succ k ih => simp only [sumFin, dX_add, ih]

theorem dR_zero (i : Fin m) : dR i (zero : FPS m R) = zero := by
  funext dx e; exact CRing.nsmul_zero_right (e i + 1)

theorem dR_add (i : Fin m) (P Q : FPS m R) : dR i (add P Q) = add (dR i P) (dR i Q) := by
  funext dx e; exact CRing.nsmul_add (e i + 1) _ _

theorem dR_neg (i : Fin m) (P : FPS m R) : dR i (neg P) = neg (dR i P) := by
  funext dx e; exact CRing.nsmul_neg (e i + 1) _

theorem dR_smul (i : Fin m) (c : R) (P : FPS m R) : dR i (smul c P) = smul c (dR i P) := by
  funext dx e; exact CRing.nsmul_mul_left (e i + 1) c _

theorem dR_sumFin (i : Fin m) (n : Nat) (F : Fin n → FPS m R) :
    dR i (sumFin n F) = sumFin n (fun j => dR i (F j)) := by
  induction n with
  | zero => exact dR_zero i
  | succ k ih => simp only [sumFin, dR_add, ih]

theorem dX_dR_comm (i : Fin m) (P : FPS m R) : dX (dR i P) = dR i (dX P) := by
  funext dx e
  simp only [dX, dR, CRing.nsmul_nsmul, Nat.mul_comm]

theorem dR_dR_comm (i j : Fin m) (P : FPS m R) : dR i (dR j P) = dR j (dR i P) := by
  funext dx e
  simp only [dR]
  by_cases hij : i = j
  · subst hij; rfl
  · have h1 : incAt e i j = e j := by simp [incAt, Ne.symm hij]
    have h2 : incAt e j i = e i := by simp [incAt, hij]
    rw [h1, h2, incAt_comm, CRing.nsmul_nsmul, CRing.nsmul_nsmul, Nat.mul_comm]

theorem L_zero (b : Fin m → R) : L b (zero : FPS m R) = zero := by
  unfold L
  have h : (fun i : Fin m => smul (b i) (dR i (zero : FPS m R))) = fun _ => zero := by
    funext i; rw [dR_zero, smul_zero_fps]
  rw [dX_zero, h, sumFin_zero, neg_zero_fps, add_zero_fps]

theorem L_add (b : Fin m → R) (P Q : FPS m R) : L b (add P Q) = add (L b P) (L b Q) := by
  unfold L
  have h : (fun i : Fin m => smul (b i) (dR i (add P Q))) =
           (fun i : Fin m => add (smul (b i) (dR i P)) (smul (b i) (dR i Q))) := by
    funext i; rw [dR_add, smul_add_fps]
  rw [dX_add, h, sumFin_add, neg_add_fps]
  funext dx e
  change (dX P dx e + dX Q dx e) + (-(sumFin m _ dx e) + -(sumFin m _ dx e)) =
         (dX P dx e + -(sumFin m _ dx e)) + (dX Q dx e + -(sumFin m _ dx e))
  rw [CRing.add_assoc, ← CRing.add_assoc (dX Q dx e),
      CRing.add_comm (dX Q dx e) (-(sumFin m _ dx e)),
      CRing.add_assoc (-(sumFin m _ dx e)), ← CRing.add_assoc]

theorem L_comm (b1 b2 : Fin m → R) (P : FPS m R) :
    L b1 (L b2 P) = L b2 (L b1 P) := by
  -- Expand both sides into 4 pieces: dX(dX P) - ∑ b1 dR(dX P) - ∑ b2 dR(dX P) + ∑∑ b1 b2 dR dR P
  have expandL : ∀ (u v : Fin m → R),
      L u (L v P) =
        add (add (dX (dX P)) (neg (sumFin m (fun i => smul (u i) (dR i (dX P))))))
            (add (neg (sumFin m (fun j => smul (v j) (dR j (dX P)))))
                 (sumFin m (fun i => sumFin m (fun j => smul (u i) (smul (v j) (dR i (dR j P))))))) := by
    intro u v
    unfold L
    rw [dX_add, dX_neg, dX_sumFin]
    have h1 : (fun j : Fin m => dX (smul (v j) (dR j P))) =
              (fun j : Fin m => smul (v j) (dR j (dX P))) := by
      funext j; rw [dX_smul, dX_dR_comm]
    rw [h1]
    have h2 : (fun i : Fin m => smul (u i) (dR i (add (dX P) (neg (sumFin m (fun j => smul (v j) (dR j P))))))) =
              (fun i : Fin m => add (smul (u i) (dR i (dX P)))
                                    (neg (sumFin m (fun j => smul (u i) (smul (v j) (dR i (dR j P))))))) := by
      funext i
      rw [dR_add, dR_neg, dR_sumFin, smul_add_fps, smul_neg_fps, ← sumFin_smul]
      have hinner : (fun j : Fin m => smul (u i) (dR i (smul (v j) (dR j P)))) =
                    (fun j : Fin m => smul (u i) (smul (v j) (dR i (dR j P)))) := by
        funext j; rw [dR_smul]
      rw [hinner]
    rw [h2, sumFin_add, neg_add_fps, sumFin_neg, neg_neg_fps]
    -- Reassociate (A + B) + (C + D) = (A + C) + (B + D)
    rw [add_assoc_fps, ← add_assoc_fps (neg (sumFin m (fun j => smul (v j) (dR j (dX P))))),
        add_comm_fps (neg (sumFin m (fun j => smul (v j) (dR j (dX P)))))
                     (neg (sumFin m (fun i => smul (u i) (dR i (dX P))))),
        add_assoc_fps (neg (sumFin m (fun i => smul (u i) (dR i (dX P))))),
        ← add_assoc_fps]
  rw [expandL b1 b2, expandL b2 b1]
  -- Swap the middle two negated sums and swap the double sum!
  have hdbl :
      sumFin m (fun i => sumFin m (fun j => smul (b1 i) (smul (b2 j) (dR i (dR j P))))) =
      sumFin m (fun i => sumFin m (fun j => smul (b2 i) (smul (b1 j) (dR i (dR j P))))) := by
    rw [sumFin_swap]
    congr 1; funext j; congr 1; funext i
    rw [smul_comm_fps, dR_dR_comm]
  rw [hdbl]
  rw [add_assoc_fps, ← add_assoc_fps (neg (sumFin m (fun i => smul (b1 i) (dR i (dX P))))),
      add_comm_fps (neg (sumFin m (fun i => smul (b1 i) (dR i (dX P)))))
                   (neg (sumFin m (fun j => smul (b2 j) (dR j (dX P))))),
      add_assoc_fps (neg (sumFin m (fun j => smul (b2 j) (dR j (dX P))))),
      ← add_assoc_fps]

/-! ### Product Rules for `mulX` and `mulR`, and Annihilation of `F(R + b x)` -/

theorem dX_mulX (P : FPS m R) : dX (mulX P) = add P (mulX (dX P)) := by
  funext dx e
  cases dx with
  | zero =>
    simp only [dX, mulX, add, CRing.add_zero, Nat.zero_add, CRing.nsmul_one]
  | succ k =>
    simp only [dX, mulX, add, CRing.nsmul, CRing.natCast, CRing.right_distrib,
               CRing.one_mul, CRing.add_comm]

theorem dX_mulR (i : Fin m) (P : FPS m R) : dX (mulR i P) = mulR i (dX P) := by
  funext dx e
  simp only [dX, mulR]
  by_cases h : e i = 0
  · simp [h, CRing.nsmul_zero_right]
  · simp [h]

theorem dR_mulX (j : Fin m) (P : FPS m R) : dR j (mulX P) = mulX (dR j P) := by
  funext dx e
  cases dx with
  | zero => simp [dR, mulX, CRing.nsmul_zero_right]
  | succ k => simp [dR, mulX]

theorem dR_mulR (i j : Fin m) (P : FPS m R) :
    dR j (mulR i P) = add (if i = j then P else zero) (mulR i (dR j P)) := by
  funext dx e
  by_cases hij : i = j
  · subst hij
    simp only [ite_true, dR, mulR, add]
    have hinc : incAt e i i = e i + 1 := by simp [incAt]
    have hne : incAt e i i ≠ 0 := by omega
    simp only [hne, ite_false, decAt_incAt]
    by_cases h0 : e i = 0
    · simp only [h0, ite_true, CRing.add_zero, Nat.zero_add, CRing.nsmul_one]
    · simp only [h0, ite_false]
      have hdec_val : decAt e i i = e i - 1 := by simp [decAt]
      have hinc_dec : incAt (decAt e i) i = e := by
        funext k; simp only [incAt, decAt]
        by_cases hk : k = i
        · subst hk; simp only [ite_true]; omega
        · simp [hk]
      rw [hdec_val, hinc_dec]
      have he : e i - 1 + 1 = e i := by omega
      rw [he]
      simp only [CRing.nsmul, CRing.natCast, CRing.right_distrib, CRing.one_mul, CRing.add_comm]
  · simp only [hij, ite_false, zero_add_fps, dR, mulR]
    have hinc : incAt e j i = e i := by simp [incAt, hij]
    rw [hinc]
    by_cases h0 : e i = 0
    · simp [h0, CRing.nsmul_zero_right]
    · simp only [h0, ite_false]
      have hdec_j : decAt e i j = e j := by simp [decAt, Ne.symm hij]
      rw [hdec_j, decAt_incAt_ne e hij]

theorem mulR_add (i : Fin m) (P Q : FPS m R) :
    mulR i (add P Q) = add (mulR i P) (mulR i Q) := by
  funext dx e
  simp only [mulR, add]
  by_cases h : e i = 0 <;> simp [h]

theorem mulR_neg (i : Fin m) (P : FPS m R) : mulR i (neg P) = neg (mulR i P) := by
  funext dx e
  simp only [mulR, neg]
  by_cases h : e i = 0 <;> simp [h]

theorem mulR_smul (i : Fin m) (c : R) (P : FPS m R) : mulR i (smul c P) = smul c (mulR i P) := by
  funext dx e
  simp only [mulR, smul]
  by_cases h : e i = 0 <;> simp [h]

theorem mulR_zero (i : Fin m) : mulR i (zero : FPS m R) = zero := by
  funext dx e; simp [mulR, zero]

theorem mulR_sumFin (i : Fin m) (n : Nat) (F : Fin n → FPS m R) :
    mulR i (sumFin n F) = sumFin n (fun j => mulR i (F j)) := by
  induction n with
  | zero => exact mulR_zero i
  | succ k ih => simp only [sumFin, mulR_add, ih]

theorem mulX_add (P Q : FPS m R) : mulX (add P Q) = add (mulX P) (mulX Q) := by
  funext dx e; cases dx <;> simp [mulX, add]

theorem mulX_neg (P : FPS m R) : mulX (neg P) = neg (mulX P) := by
  funext dx e; cases dx <;> simp [mulX, neg]

theorem mulX_smul (c : R) (P : FPS m R) : mulX (smul c P) = smul c (mulX P) := by
  funext dx e; cases dx <;> simp [mulX, smul]

theorem mulX_zero : mulX (zero : FPS m R) = zero := by
  funext dx e; cases dx <;> simp [mulX, zero]

theorem mulX_sumFin (n : Nat) (F : Fin n → FPS m R) :
    mulX (sumFin n F) = sumFin n (fun j => mulX (F j)) := by
  induction n with
  | zero => exact mulX_zero
  | succ k ih => simp only [sumFin, mulX_add, ih]

theorem mulShiftedVar_zero (i : Fin m) (c : R) :
    mulShiftedVar i c (zero : FPS m R) = zero := by
  simp only [mulShiftedVar, mulR_zero, mulX_zero, smul_zero_fps, add_zero_fps]

/-- **Core Commutation Lemma:** `L b` commutes with multiplication by `(R_i + b_i * x)`. -/
theorem L_mulShiftedVar (b : Fin m → R) (i : Fin m) (P : FPS m R) :
    L b (mulShiftedVar i (b i) P) = mulShiftedVar i (b i) (L b P) := by
  unfold L mulShiftedVar
  rw [dX_add, dX_mulR, dX_smul, dX_mulX, smul_add_fps]
  have hsum :
      sumFin m (fun j => smul (b j) (dR j (add (mulR i P) (smul (b i) (mulX P))))) =
      add (smul (b i) P)
          (add (mulR i (sumFin m (fun j => smul (b j) (dR j P))))
               (smul (b i) (mulX (sumFin m (fun j => smul (b j) (dR j P)))))) := by
    have hterm :
        (fun j : Fin m => smul (b j) (dR j (add (mulR i P) (smul (b i) (mulX P))))) =
        (fun j : Fin m => add (if i = j then smul (b i) P else zero)
                              (add (mulR i (smul (b j) (dR j P)))
                                   (smul (b i) (mulX (smul (b j) (dR j P)))))) := by
      funext j
      rw [dR_add, dR_mulR, dR_smul, dR_mulX, smul_add_fps, smul_add_fps,
          mulR_smul, smul_comm_fps (b j) (b i), mulX_smul]
      by_cases hij : i = j
      · subst hij; simp [add_assoc_fps]
      · simp [hij, smul_zero_fps, add_assoc_fps]
    rw [hterm, sumFin_add, sumFin_single, sumFin_add, ← mulR_sumFin, sumFin_smul, ← mulX_sumFin]
  rw [hsum, neg_add_fps, neg_add_fps, mulR_add, mulR_neg, mulX_add, mulX_neg, smul_add_fps, smul_neg_fps]
  -- Now cancel `+(b i) • P` against `-(b i) • P`!
  funext dx e
  let A := mulR i (dX P) dx e
  let B := smul (b i) P dx e
  let C := smul (b i) (mulX (dX P)) dx e
  let D := mulR i (sumFin m (fun j => smul (b j) (dR j P))) dx e
  let E := smul (b i) (mulX (sumFin m (fun j => smul (b j) (dR j P)))) dx e
  change (A + (B + C)) + (-B + (-D + -E)) = (A + -D) + (C + -E)
  calc
    (A + (B + C)) + (-B + (-D + -E))
        = (B + -B) + ((A + C) + (-D + -E)) := by
          rw [← CRing.add_assoc A B C, CRing.add_comm A B, CRing.add_assoc B A C,
              CRing.add_assoc B (A + C), ← CRing.add_assoc (A + C) (-B) (-D + -E),
              CRing.add_comm (A + C) (-B), CRing.add_assoc (-B) (A + C),
              ← CRing.add_assoc B (-B)]
    _ = 0 + ((A + C) + (-D + -E)) := by rw [CRing.add_neg]
    _ = (A + C) + (-D + -E) := CRing.zero_add _
    _ = (A + -D) + (C + -E) := by
          rw [CRing.add_assoc A C (-D + -E), ← CRing.add_assoc C (-D) (-E),
              CRing.add_comm C (-D), CRing.add_assoc (-D) C (-E), ← CRing.add_assoc]

theorem L_const (b : Fin m → R) (c : R) : L b (const c) = zero := by
  unfold L
  have hdX : dX (const c : FPS m R) = zero := by
    funext dx e
    simp only [dX, const, zero]
    simp
  have hdR : ∀ i : Fin m, dR i (const c : FPS m R) = zero := by
    intro i; funext dx e
    simp only [dR, const, zero]
    have hne : ¬ (∀ j : Fin m, incAt e i j = 0) := by
      intro hall
      have hi := hall i
      simp only [incAt, ite_true] at hi
      exact Nat.succ_ne_zero (e i) hi
    simp [hne]
  have hsum : (fun i : Fin m => smul (b i) (dR i (const c))) = fun _ => zero := by
    funext i; rw [hdR i, smul_zero_fps]
  rw [hdX, hsum, sumFin_zero, neg_zero_fps, add_zero_fps]

/-! ### General Multivariate Polynomial AST & Exact Shift Evaluation -/

/-- Arbitrary multivariate polynomial expression in `m` work registers over `R`. -/
inductive MPolyExpr (m : Nat) (R : Type u) where
  | const (c : R) : MPolyExpr m R
  | add (p q : MPolyExpr m R) : MPolyExpr m R
  | mulVar (i : Fin m) (p : MPolyExpr m R) : MPolyExpr m R

/-- Evaluate `F` at shifted coordinates `(R_0 + b_0 * x, ..., R_{m-1} + b_{m-1} * x)`. -/
def evalShifted (b : Fin m → R) : MPolyExpr m R → FPS m R
  | .const c => const c
  | .add p q => add (evalShifted b p) (evalShifted b q)
  | .mulVar i p => mulShiftedVar i (b i) (evalShifted b p)

/-- Every shifted polynomial `F(R + b x)` is annihilated identically by `L b`. -/
theorem L_evalShifted (b : Fin m → R) (F : MPolyExpr m R) :
    L b (evalShifted b F) = zero := by
  induction F with
  | const c => exact L_const b c
  | add p q ihp ihq =>
    change L b (add (evalShifted b p) (evalShifted b q)) = zero
    rw [L_add, ihp, ihq, add_zero_fps]
  | mulVar i p ih =>
    change L b (mulShiftedVar i (b i) (evalShifted b p)) = zero
    rw [L_mulShiftedVar, ih, mulShiftedVar_zero]

/-! ### Action of `L b` on Pure-`x` Series `pureX f` and Iterated Application -/

theorem dR_pureX (i : Fin m) (f : Nat → R) : dR i (pureX f) = zero := by
  funext dx e
  simp only [dR, pureX, zero]
  have hne : ¬ (∀ j : Fin m, incAt e i j = 0) := by
    intro hall; have hi := hall i; simp only [incAt, ite_true] at hi
    exact Nat.succ_ne_zero (e i) hi
  simp [hne]

theorem dX_pureX (f : Nat → R) :
    dX (pureX f : FPS m R) = pureX (fun dx => CRing.nsmul (dx + 1) (f (dx + 1))) := by
  funext dx e
  simp only [dX, pureX]
  by_cases h : ∀ j : Fin m, e j = 0
  · simp [h]
  · simp [h, CRing.nsmul_zero_right]

theorem L_pureX (b : Fin m → R) (f : Nat → R) :
    L b (pureX f) = dX (pureX f) := by
  unfold L
  have hsum : (fun i : Fin m => smul (b i) (dR i (pureX f))) = fun _ => zero := by
    funext i; rw [dR_pureX, smul_zero_fps]
  rw [hsum, sumFin_zero, neg_zero_fps, add_zero_fps]

/-- Apply the product `∏_{b ∈ bs} L b` to a series `P`. -/
def applyAnnihilators : List (Fin m → R) → FPS m R → FPS m R
  | [], P => P
  | b :: rest, P => L b (applyAnnihilators rest P)

theorem applyAnnihilators_zero (bs : List (Fin m → R)) :
    applyAnnihilators bs (zero : FPS m R) = zero := by
  induction bs with
  | nil => rfl
  | cons b rest ih => simp only [applyAnnihilators, ih, L_zero]

theorem applyAnnihilators_add (bs : List (Fin m → R)) (P Q : FPS m R) :
    applyAnnihilators bs (add P Q) = add (applyAnnihilators bs P) (applyAnnihilators bs Q) := by
  induction bs with
  | nil => rfl
  | cons b rest ih => simp only [applyAnnihilators, ih, L_add]

theorem applyAnnihilators_L_comm (bs : List (Fin m → R)) (b : Fin m → R) (P : FPS m R) :
    applyAnnihilators bs (L b P) = L b (applyAnnihilators bs P) := by
  induction bs with
  | nil => rfl
  | cons b0 rest ih =>
    simp only [applyAnnihilators, ih, L_comm]

/-- Iterated `dX^t`. -/
def iterDX : Nat → FPS m R → FPS m R
  | 0, P => P
  | t + 1, P => dX (iterDX t P)

theorem iterDX_pureX (t : Nat) (f : Nat → R) :
    ∃ g : Nat → R, iterDX t (pureX f : FPS m R) = pureX g := by
  induction t generalizing f with
  | zero => exact ⟨f, rfl⟩
  | succ k ih =>
    rcases ih f with ⟨g, hg⟩
    refine ⟨fun dx => CRing.nsmul (dx + 1) (g (dx + 1)), ?_⟩
    simp only [iterDX, hg, dX_pureX]

theorem applyAnnihilators_pureX (bs : List (Fin m → R)) (f : Nat → R) :
    applyAnnihilators bs (pureX f) = iterDX bs.length (pureX f) := by
  induction bs with
  | nil => rfl
  | cons b rest ih =>
    simp only [applyAnnihilators, ih, List.length_cons, iterDX]
    rcases iterDX_pureX rest.length f with ⟨g, hg⟩
    rw [hg, L_pureX]

/-- Sum of shifted polynomials `∑_{(b, F) ∈ terms} evalShifted b F`. -/
def sumShifted : List ((Fin m → R) × MPolyExpr m R) → FPS m R
  | [] => zero
  | (b, F) :: rest => add (evalShifted b F) (sumShifted rest)

theorem applyAnnihilators_sumShifted (terms : List ((Fin m → R) × MPolyExpr m R)) :
    applyAnnihilators (terms.map Prod.fst) (sumShifted terms) = zero := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨b, F⟩
    simp only [List.map, sumShifted, applyAnnihilators, applyAnnihilators_add, ih, L_zero,
               add_zero_fps]
    rw [← applyAnnihilators_L_comm, L_evalShifted, applyAnnihilators_zero]

/-- Falling factorial `fallFact d t = d * (d - 1) * ... * (d - t + 1)`. -/
def fallFact (d : Nat) : Nat → Nat
  | 0 => 1
  | t + 1 => (d - t) * fallFact d t

theorem fallFact_pos {d t : Nat} (h : t ≤ d) : fallFact d t ≠ 0 := by
  induction t with
  | zero => simp [fallFact]
  | succ k ih =>
    simp only [fallFact]
    have h1 : d - k ≠ 0 := by omega
    have h2 : fallFact d k ≠ 0 := ih (by omega)
    exact Nat.mul_ne_zero h1 h2

theorem iterDX_coeff (t : Nat) (P : FPS m R) :
    ∀ dx e, iterDX t P dx e = CRing.nsmul (fallFact (dx + t) t) (P (dx + t) e) := by
  induction t with
  | zero =>
    intro dx e
    simp only [iterDX, fallFact, Nat.add_zero, CRing.nsmul_one]
  | succ k ih =>
    intro dx e
    simp only [iterDX, dX, ih (dx + 1) e, CRing.nsmul_nsmul, fallFact]
    have h1 : dx + 1 + k = dx + (k + 1) := by omega
    have h2 : dx + (k + 1) - k = dx + 1 := by omega
    rw [h1, h2]

end FPS

/-- **Steel Theorem S2 (Universal Affine / Pure-`SL_{r-1}` Ceiling — ALL `r ≥ 2`, ALL `t ≥ 0`):**
    Over EVERY torsion-free commutative ring `CharZeroCRing R` and ANY number of work
    registers `m = r - 1`, if a clean passive-output program with `t = terms.length`
    affine/`SL_{r-1}`-conjugated accesses cleanly computes `f(x) = ∑ f(d) x^d`
    (i.e. `∑_{k < t} F_k(R + b_k * x) = pureX f`), then:
      `∀ d ≥ terms.length, f d = 0`
    i.e., `deg f ≤ t - 1` INDEPENDENT OF `r`! -/
theorem affine_passive_degree_bound {m : Nat} {R : Type u} [CRing R] [CRing.CharZeroCRing R]
    (terms : List ((Fin m → R) × FPS.MPolyExpr m R)) (f : Nat → R)
    (hclean : FPS.sumShifted terms = FPS.pureX f) :
    ∀ d : Nat, terms.length ≤ d → f d = 0 := by
  intro d hd
  have hann : FPS.applyAnnihilators (terms.map Prod.fst) (FPS.sumShifted terms) = FPS.zero :=
    FPS.applyAnnihilators_sumShifted terms
  rw [hclean, FPS.applyAnnihilators_pureX, List.length_map] at hann
  have hcoeff := congrFun (congrFun hann (d - terms.length)) (fun _ => 0)
  rw [FPS.iterDX_coeff] at hcoeff
  have hsum : d - terms.length + terms.length = d := Nat.sub_add_cancel hd
  rw [hsum] at hcoeff
  simp [FPS.pureX, FPS.zero] at hcoeff
  exact CRing.CharZeroCRing.nsmul_eq_zero (FPS.fallFact d terms.length) (f d)
    (FPS.fallFact_pos hd) hcoeff

/-! ## 2. Exact Coboundary Parameter-Deficit & Target Separation Theorems -/

/-- **Steel Theorem S3 (Closed `r = 3` Heisenberg Coboundary Deficit):**
    For ALL `t ≥ 4`, ALL target degrees `N ≥ 2*t - 2`, and ALL `v`-degree subspace caps
    `d ≤ (N - 1) / 2` (since even `N = 2m` drops `I_k^m ∈ ker(δ_k)`), the number of
    effective parameters `t * (d + 1)` is STRICTLY LESS than the `deg_v ≤ d` image
    dimension `(d + 1) * (N - d + 1)`. -/
theorem heisenberg_coboundary_deficit (t N d : Nat)
    (ht : 4 ≤ t) (hN : 2 * t - 2 ≤ N) (hd : 2 * d + 1 ≤ N) :
    t * (d + 1) < (d + 1) * (N - d + 1) := by
  have hlt : t < N - d + 1 := by omega
  have hpos : 0 < d + 1 := Nat.succ_pos d
  have hmul : t * (d + 1) < (N - d + 1) * (d + 1) := Nat.mul_lt_mul_of_pos_right hlt hpos
  rw [Nat.mul_comm (N - d + 1) (d + 1)] at hmul
  exact hmul

/-- **Opus Target Cell Strict Exponent Beats (Zero Axioms!):**
    Certifies exact rational separators proving all 7 Opus targets strictly beat the
    current world record (`log_13 6` at `r=4`, `log_9 4` at `r=5`, `log_11 4` at `r=6`),
    plus our non-triangular `w = (1, 1, 2)` `Θ(m^4)` matrix-powering beat `log_11 6 < 3/4 < log_13 8`. -/
theorem opus_target_separations :
    -- r=4 targets vs N9-B record log_13 6 (0.698555)
    (6 ^ 13 < 14 ^ 9 ∧ 13 ^ 9 < 6 ^ 13) ∧
    (7 ^ 13 < 17 ^ 9 ∧ 13 ^ 9 < 6 ^ 13) ∧
    (8 ^ 23 < 20 ^ 16 ∧ 13 ^ 16 < 6 ^ 23) ∧
    -- r=5 targets vs Vinciguerra record log_9 4 (0.630930)
    (5 ^ 27 < 13 ^ 17 ∧ 9 ^ 17 < 4 ^ 27) ∧
    (6 ^ 8 < 18 ^ 5 ∧ 9 ^ 5 < 4 ^ 8) ∧
    -- r=6 targets vs Vinciguerra record log_11 4 (0.578130)
    (5 ^ 7 < 17 ^ 4 ∧ 11 ^ 4 < 4 ^ 7) ∧
    (6 ^ 26 < 23 ^ 15 ∧ 11 ^ 15 < 4 ^ 26) ∧
    -- Bonus: non-triangular w=(1,1,2) r=4, t=6, N=11 beats N8-B Θ(m^4) record log_13 8
    (6 ^ 4 < 11 ^ 3 ∧ 13 ^ 3 < 8 ^ 4) := by
  decide

end TheoryBridge
