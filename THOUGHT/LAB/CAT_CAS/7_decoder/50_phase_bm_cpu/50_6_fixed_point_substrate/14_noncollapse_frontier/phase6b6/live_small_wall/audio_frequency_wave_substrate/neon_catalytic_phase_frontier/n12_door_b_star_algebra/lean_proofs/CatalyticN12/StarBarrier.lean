-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.Barrier
import CatalyticN12.TruncPoly

/-!
# Theorem C: Unconditional `*-Algebra` (`R^T`) + `diag(R)` + Hadamard (`A ∘ B`) Barrier (`CatalyticN12.StarBarrier`)

Proves TWO unconditional barrier theorems over ANY commutative unital base ring `K`
for arbitrary (ungraded, unbounded-degree, unbounded-register) clean catalytic register
programs over `Mat R (N + 1)` equipped with ALL of:
  * Matrix addition `+`, scalar multiplication `•`, matrix multiplication `*`
  * Transpose `R^T` (`*-algebra` involution, breaking `Barrier.lean`'s `IsUpper`!)
  * Diagonal projection `diag(R)`
  * Entrywise Hadamard product `A ∘ B`
  * Input accesses allowing BOTH `X` AND `X^T`: `R_i ← R_i + λ • X + μ • X^T`!

Method:
  Evaluate on `Mat (TruncPoly K (N + 1)) (N + 1)` with `X = ε • J_N` (so `X * X^T = ε^2 • (J_N J_N^T)`
  NEVER feeds back to `ε^0`!), paired off-diagonal linearization on `Fin m → K × K`, and the
  symmetric block-diagonal cut subalgebra `InSymCut cut = M_{cut+1} ⊕ M_{N-cut}` (which IS closed
  under ALL of `{+, *, •, R^T, diag, Hadamard}`!).

Main theorems:
  1. **`star_passive_barrier`**: Any clean passive `{+, *, R^T, diag, Hadamard}` register program
     with `t` accesses computing `O ← O + f(X)` satisfies `KAlg.coeff f N = 0` for EVERY `N ≥ max(2, t)`.
  2. **`star_nonpassive_pure_power_barrier`**: EVEN DROPPING PASSIVITY, any clean general
     `{+, *, R^T, diag, Hadamard}` register program with `t` accesses computing
     `O ← O + c0 • 1 + c • X^N` satisfies `c = 0` for EVERY `N ≥ max(2, t)`.
  3. Non-vacuity witnesses certifying genuine non-degeneracy of `R^T`, `diag`, `∘`, and
     concrete impossibility at `t = 4, N = 4` over `Int`.
-/

namespace CatalyticN12
namespace StarBarrier

universe u

-- =========================================================================
-- 1. Matrix Operators (`transpose`, `diagMat`, `hadamard`) & `StarExpr` Syntax
-- =========================================================================

/-- Matrix transpose `(transpose M) i j = M j i`. -/
def matTrans {R : Type u} {n : Nat} (M : Mat R n) : Mat R n :=
  fun i j => M j i

/-- Diagonal projection `(matDiag M) i j = if i = j then M i i else 0`. -/
def matDiag {R : Type u} [CRing R] {n : Nat} (M : Mat R n) : Mat R n :=
  fun i j => if i = j then M i i else 0

/-- Entrywise Hadamard product `(matHad A B) i j = A i j * B i j`. -/
def matHad {R : Type u} [CRing R] {n : Nat} (A B : Mat R n) : Mat R n :=
  fun i j => A i j * B i j

/-- Expressions in `m` matrix registers built from `{0, 1, •, +, *, R^T, diag(R), A ∘ B}`. -/
inductive StarExpr (K : Type u) (m : Nat) where
  | zero
  | one
  | var (r : Fin m)
  | smul (c : K) (e : StarExpr K m)
  | add (e1 e2 : StarExpr K m)
  | mul (e1 e2 : StarExpr K m)
  | trans (e : StarExpr K m)
  | diag (e : StarExpr K m)
  | had (e1 e2 : StarExpr K m)

section StarSyntax

variable {K : Type u} [CRing K]

/-- Variable `i` does not occur anywhere in `e`. -/
def NoVarStar {m : Nat} (i : Fin m) : StarExpr K m → Prop
  | StarExpr.zero => True
  | StarExpr.one => True
  | StarExpr.var r => r ≠ i
  | StarExpr.smul _ e => NoVarStar i e
  | StarExpr.add e1 e2 => NoVarStar i e1 ∧ NoVarStar i e2
  | StarExpr.mul e1 e2 => NoVarStar i e1 ∧ NoVarStar i e2
  | StarExpr.trans e => NoVarStar i e
  | StarExpr.diag e => NoVarStar i e
  | StarExpr.had e1 e2 => NoVarStar i e1 ∧ NoVarStar i e2

/-- Evaluate a `StarExpr K m` on matrices `Mat S n` over ANY commutative `K`-algebra `S`. -/
def evalStar {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (e : StarExpr K m) (regs : Fin m → Mat S n) : Mat S n :=
  match e with
  | StarExpr.zero => 0
  | StarExpr.one => 1
  | StarExpr.var r => regs r
  | StarExpr.smul c e1 => KAlg.act c (evalStar e1 regs)
  | StarExpr.add e1 e2 => evalStar e1 regs + evalStar e2 regs
  | StarExpr.mul e1 e2 => evalStar e1 regs * evalStar e2 regs
  | StarExpr.trans e1 => matTrans (evalStar e1 regs)
  | StarExpr.diag e1 => matDiag (evalStar e1 regs)
  | StarExpr.had e1 e2 => matHad (evalStar e1 regs) (evalStar e2 regs)

/-- Scalar constant-term evaluation (`ε^0` diagonal value) at `μ : Fin m → K`. -/
def evalStarScalar {m : Nat} (e : StarExpr K m) (μ : Fin m → K) : K :=
  match e with
  | StarExpr.zero => 0
  | StarExpr.one => 1
  | StarExpr.var r => μ r
  | StarExpr.smul c e1 => c * evalStarScalar e1 μ
  | StarExpr.add e1 e2 => evalStarScalar e1 μ + evalStarScalar e2 μ
  | StarExpr.mul e1 e2 => evalStarScalar e1 μ * evalStarScalar e2 μ
  | StarExpr.trans e1 => evalStarScalar e1 μ
  | StarExpr.diag e1 => evalStarScalar e1 μ
  | StarExpr.had e1 e2 => evalStarScalar e1 μ * evalStarScalar e2 μ

/-- Paired off-diagonal formal derivatives `(deriv1, derivT)` with respect to `R_r` and `R_r^T`. -/
def derivPair {m : Nat} (r : Fin m) (e : StarExpr K m) (μ : Fin m → K) : K × K :=
  match e with
  | StarExpr.zero => (0, 0)
  | StarExpr.one => (0, 0)
  | StarExpr.var s => (if s = r then 1 else 0, 0)
  | StarExpr.smul c e1 =>
    let d1 := derivPair r e1 μ
    (c * d1.1, c * d1.2)
  | StarExpr.add e1 e2 =>
    let d1 := derivPair r e1 μ
    let d2 := derivPair r e2 μ
    (d1.1 + d2.1, d1.2 + d2.2)
  | StarExpr.mul e1 e2 =>
    let d1 := derivPair r e1 μ
    let d2 := derivPair r e2 μ
    let m1 := evalStarScalar e1 μ
    let m2 := evalStarScalar e2 μ
    (m1 * d2.1 + d1.1 * m2, m1 * d2.2 + d1.2 * m2)
  | StarExpr.trans e1 =>
    let d1 := derivPair r e1 μ
    (d1.2, d1.1)
  | StarExpr.diag _ => (0, 0)
  | StarExpr.had _ _ => (0, 0)

theorem derivPair_noVar {m : Nat} {r : Fin m} {e : StarExpr K m} (h : NoVarStar r e)
    (μ : Fin m → K) : derivPair r e μ = (0, 0) := by
  induction e with
  | zero => rfl
  | one => rfl
  | var s =>
    have hne : s ≠ r := h
    simp [derivPair, hne]
  | smul c e1 ih =>
    simp [derivPair, ih h, NRing.mul_zero]
  | add e1 e2 ih1 ih2 =>
    simp [derivPair, ih1 h.1, ih2 h.2, NRing.add_zero]
  | mul e1 e2 ih1 ih2 =>
    simp [derivPair, ih1 h.1, ih2 h.2, NRing.mul_zero, NRing.zero_mul, NRing.add_zero]
  | trans e1 ih =>
    simp [derivPair, ih h]
  | diag _ => rfl
  | had _ _ => rfl

/-- General (possibly NON-PASSIVE) `{+, *, R^T, diag, Hadamard}` register instruction,
    allowing BOTH `X` and `X^T` in each input access! -/
inductive StarGenInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (e : StarExpr K m) (hNoVar : NoVarStar i e)
  | access (i : Fin m) (lam mu : K)

def starGenAccessCount {m : Nat} : List (StarGenInstr K m) → Nat
  | [] => 0
  | StarGenInstr.shear _ _ _ :: rest => starGenAccessCount rest
  | StarGenInstr.access _ _ _ :: rest => 1 + starGenAccessCount rest

omit [CRing K] in
theorem starGenAccessCount_append {m : Nat} (p1 p2 : List (StarGenInstr K m)) :
    starGenAccessCount (p1 ++ p2) = starGenAccessCount p1 + starGenAccessCount p2 := by
  induction p1 with
  | nil => simp [starGenAccessCount]
  | cons ins rest ih =>
    cases ins <;> simp [starGenAccessCount, ih] <;> omega

def execStarGenInstr {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (ins : StarGenInstr K m) (X : Mat S n) (regs : Fin m → Mat S n) : Fin m → Mat S n :=
  match ins with
  | StarGenInstr.shear i e _ => upd regs i (regs i + evalStar e regs)
  | StarGenInstr.access i lam mu =>
    upd regs i (regs i + KAlg.act lam X + KAlg.act mu (matTrans X))

def execStarGenProg {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (prog : List (StarGenInstr K m)) (X : Mat S n) (regs : Fin m → Mat S n) : Fin m → Mat S n :=
  match prog with
  | [] => regs
  | ins :: rest => execStarGenProg rest X (execStarGenInstr ins X regs)

theorem execStarGenProg_append {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (p1 p2 : List (StarGenInstr K m)) (X : Mat S n) (regs : Fin m → Mat S n) :
    execStarGenProg (p1 ++ p2) X regs = execStarGenProg p2 X (execStarGenProg p1 X regs) := by
  induction p1 generalizing regs with
  | nil => rfl
  | cons ins rest ih => exact ih (execStarGenInstr ins X regs)

/-- Passive-output `{+, *, R^T, diag, Hadamard}` register instruction. -/
inductive StarPassInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (e : StarExpr K m) (hNoVar : NoVarStar i e)
  | accessWork (i : Fin m) (lam mu : K)
  | accessOut (lam mu : K)
  | output (e : StarExpr K m)

def starPassAccessCount {m : Nat} : List (StarPassInstr K m) → Nat
  | [] => 0
  | StarPassInstr.shear _ _ _ :: rest => starPassAccessCount rest
  | StarPassInstr.accessWork _ _ _ :: rest => 1 + starPassAccessCount rest
  | StarPassInstr.accessOut _ _ :: rest => 1 + starPassAccessCount rest
  | StarPassInstr.output _ :: rest => starPassAccessCount rest

def starPassWorkProg {m : Nat} : List (StarPassInstr K m) → List (StarGenInstr K m)
  | [] => []
  | StarPassInstr.shear i e h :: rest => StarGenInstr.shear i e h :: starPassWorkProg rest
  | StarPassInstr.accessWork i lam mu :: rest => StarGenInstr.access i lam mu :: starPassWorkProg rest
  | StarPassInstr.accessOut _ _ :: rest => starPassWorkProg rest
  | StarPassInstr.output _ :: rest => starPassWorkProg rest

omit [CRing K] in
theorem starPassWorkProg_accessCount_le {m : Nat} (prog : List (StarPassInstr K m)) :
    starGenAccessCount (starPassWorkProg prog) ≤ starPassAccessCount prog := by
  induction prog with
  | nil => exact Nat.le_refl 0
  | cons ins rest ih =>
    cases ins <;> simp [starPassWorkProg, starGenAccessCount, starPassAccessCount] <;> omega

def execStarPassInstr {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (ins : StarPassInstr K m) (X : Mat S n) (st : (Fin m → Mat S n) × Mat S n) :
    (Fin m → Mat S n) × Mat S n :=
  match ins with
  | StarPassInstr.shear i e _ => (upd st.1 i (st.1 i + evalStar e st.1), st.2)
  | StarPassInstr.accessWork i lam mu =>
    (upd st.1 i (st.1 i + KAlg.act lam X + KAlg.act mu (matTrans X)), st.2)
  | StarPassInstr.accessOut lam mu =>
    (st.1, st.2 + KAlg.act lam X + KAlg.act mu (matTrans X))
  | StarPassInstr.output e => (st.1, st.2 + evalStar e st.1)

def execStarPassProg {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (prog : List (StarPassInstr K m)) (X : Mat S n) (R0 : Fin m → Mat S n) (O0 : Mat S n) :
    (Fin m → Mat S n) × Mat S n :=
  match prog with
  | [] => (R0, O0)
  | ins :: rest =>
    let st' := execStarPassInstr ins X (R0, O0)
    execStarPassProg rest X st'.1 st'.2

theorem execStarPassProg_work {S : Type u} [CRing S] [KAlg K S] {n m : Nat} [KAlg K (Mat S n)]
    (prog : List (StarPassInstr K m)) (X : Mat S n) (R0 : Fin m → Mat S n) (O0 : Mat S n) :
    (execStarPassProg prog X R0 O0).1 = execStarGenProg (starPassWorkProg prog) X R0 := by
  induction prog generalizing R0 O0 with
  | nil => rfl
  | cons ins rest ih =>
    cases ins <;>
      simp [execStarPassProg, execStarPassInstr, starPassWorkProg,
        execStarGenProg, execStarGenInstr, ih]

end StarSyntax

-- =========================================================================
-- 2. Paired Linearized Transvections on `Fin m → K × K`
-- =========================================================================

section PairedLinear

variable {K : Type u} [CRing K]

def pairAdd (a b : K × K) : K × K := (a.1 + b.1, a.2 + b.2)
def pairZero : K × K := (0, 0)

def transv2 {m : Nat} (i : Fin m) (g : Fin m → K × K) (v : Fin m → K × K) : Fin m → K × K :=
  upd v i
    ( (v i).1 + NRing.finSum (fun r => (g r).1 * (v r).1 + (g r).2 * (v r).2),
      (v i).2 + NRing.finSum (fun r => (g r).1 * (v r).2 + (g r).2 * (v r).1) )

def transv2Inv {m : Nat} (i : Fin m) (g : Fin m → K × K) (v : Fin m → K × K) : Fin m → K × K :=
  upd v i
    ( (v i).1 + -(NRing.finSum (fun r => (g r).1 * (v r).1 + (g r).2 * (v r).2)),
      (v i).2 + -(NRing.finSum (fun r => (g r).1 * (v r).2 + (g r).2 * (v r).1)) )

theorem finSum_upd2_zero_at {m : Nat} (i : Fin m) (g v : Fin m → K × K) (w : K × K)
    (hgi : g i = (0, 0)) :
    NRing.finSum (fun r => (g r).1 * (upd v i w r).1 + (g r).2 * (upd v i w r).2) =
      NRing.finSum (fun r => (g r).1 * (v r).1 + (g r).2 * (v r).2) ∧
    NRing.finSum (fun r => (g r).1 * (upd v i w r).2 + (g r).2 * (upd v i w r).1) =
      NRing.finSum (fun r => (g r).1 * (v r).2 + (g r).2 * (v r).1) := by
  have hg1 : (g i).1 = 0 := congrArg Prod.fst hgi
  have hg2 : (g i).2 = 0 := congrArg Prod.snd hgi
  constructor
  · apply NRing.finSum_congr
    intro r
    by_cases hri : r = i
    · subst hri; rw [hg1, hg2, NRing.zero_mul, NRing.zero_mul, NRing.zero_mul, NRing.zero_mul]
    · rw [upd_ne v w hri]
  · apply NRing.finSum_congr
    intro r
    by_cases hri : r = i
    · subst hri; rw [hg1, hg2, NRing.zero_mul, NRing.zero_mul, NRing.zero_mul, NRing.zero_mul]
    · rw [upd_ne v w hri]

theorem transv2_inv_left {m : Nat} (i : Fin m) (g v : Fin m → K × K) (hgi : g i = (0, 0)) :
    transv2Inv i g (transv2 i g v) = v := by
  funext j
  unfold transv2Inv transv2
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hupd := finSum_upd2_zero_at j g v
      ((v j).1 + NRing.finSum (fun r => (g r).1 * (v r).1 + (g r).2 * (v r).2),
       (v j).2 + NRing.finSum (fun r => (g r).1 * (v r).2 + (g r).2 * (v r).1)) hgi
    rw [hupd.1, hupd.2]
    apply Prod.ext
    · simp only [CRing.add_assoc, CRing.add_neg, NRing.add_zero]
    · simp only [CRing.add_assoc, CRing.add_neg, NRing.add_zero]
  · simp only [upd_ne _ _ hji]

theorem transv2_inv_right {m : Nat} (i : Fin m) (g v : Fin m → K × K) (hgi : g i = (0, 0)) :
    transv2 i g (transv2Inv i g v) = v := by
  funext j
  unfold transv2 transv2Inv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hupd := finSum_upd2_zero_at j g v
      ((v j).1 + -(NRing.finSum (fun r => (g r).1 * (v r).1 + (g r).2 * (v r).2)),
       (v j).2 + -(NRing.finSum (fun r => (g r).1 * (v r).2 + (g r).2 * (v r).1))) hgi
    rw [hupd.1, hupd.2]
    apply Prod.ext
    · simp only [CRing.add_assoc, NRing.neg_add, NRing.add_zero]
    · simp only [CRing.add_assoc, NRing.neg_add, NRing.add_zero]
  · simp only [upd_ne _ _ hji]

theorem transv2_zero {m : Nat} (i : Fin m) (g : Fin m → K × K) :
    transv2 i g (fun _ => (0, 0)) = (fun _ => (0, 0)) := by
  funext j
  unfold transv2
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hz : NRing.finSum (fun r : Fin m => (g r).1 * (0 : K) + (g r).2 * (0 : K)) = 0 :=
      NRing.finSum_eq_zero _ (fun r => by rw [NRing.mul_zero, NRing.mul_zero, NRing.add_zero])
    apply Prod.ext <;> simp only [hz, CRing.zero_add]
  · simp only [upd_ne _ _ hji]

theorem transv2Inv_zero {m : Nat} (i : Fin m) (g : Fin m → K × K) :
    transv2Inv i g (fun _ => (0, 0)) = (fun _ => (0, 0)) := by
  funext j
  unfold transv2Inv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hz : NRing.finSum (fun r : Fin m => (g r).1 * (0 : K) + (g r).2 * (0 : K)) = 0 :=
      NRing.finSum_eq_zero _ (fun r => by rw [NRing.mul_zero, NRing.mul_zero, NRing.add_zero])
    apply Prod.ext <;> simp only [hz, NRing.neg_zero, CRing.zero_add]
  · simp only [upd_ne _ _ hji]

theorem add4_rearrange (a b c d : K) : (a + b) + (c + d) = (a + c) + (b + d) := by
  calc
    (a + b) + (c + d) = ((a + b) + c) + d := (CRing.add_assoc (a + b) c d).symm
    _ = (a + (b + c)) + d := by rw [CRing.add_assoc a b c]
    _ = (a + (c + b)) + d := by rw [CRing.add_comm b c]
    _ = ((a + c) + b) + d := by rw [← CRing.add_assoc a c b]
    _ = (a + c) + (b + d) := CRing.add_assoc (a + c) b d

theorem transv2_add {m : Nat} (i : Fin m) (g v w : Fin m → K × K) :
    transv2 i g (fun r => pairAdd (v r) (w r)) =
      fun r => pairAdd (transv2 i g v r) (transv2 i g w r) := by
  funext j
  unfold transv2 pairAdd
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hsum1 :
        NRing.finSum (fun r => (g r).1 * ((v r).1 + (w r).1) + (g r).2 * ((v r).2 + (w r).2)) =
          NRing.finSum (fun r => (g r).1 * (v r).1 + (g r).2 * (v r).2) +
            NRing.finSum (fun r => (g r).1 * (w r).1 + (g r).2 * (w r).2) := by
      rw [← NRing.finSum_add]
      apply NRing.finSum_congr
      intro r
      rw [CRing.left_distrib, CRing.left_distrib, add4_rearrange]
    have hsum2 :
        NRing.finSum (fun r => (g r).1 * ((v r).2 + (w r).2) + (g r).2 * ((v r).1 + (w r).1)) =
          NRing.finSum (fun r => (g r).1 * (v r).2 + (g r).2 * (v r).1) +
            NRing.finSum (fun r => (g r).1 * (w r).2 + (g r).2 * (w r).1) := by
      rw [← NRing.finSum_add]
      apply NRing.finSum_congr
      intro r
      rw [CRing.left_distrib, CRing.left_distrib, add4_rearrange]
    apply Prod.ext
    · simp only [hsum1, add4_rearrange]
    · simp only [hsum2, add4_rearrange]
  · simp only [upd_ne _ _ hji]

def diagStepStar {m : Nat} (ins : StarGenInstr K m) (μ : Fin m → K) : Fin m → K :=
  match ins with
  | StarGenInstr.shear i e _ => upd μ i (μ i + evalStarScalar e μ)
  | StarGenInstr.access _ _ _ => μ

def diagExecStar {m : Nat} (prog : List (StarGenInstr K m)) (μ : Fin m → K) : Fin m → K :=
  match prog with
  | [] => μ
  | ins :: rest => diagExecStar rest (diagStepStar ins μ)

def linStarInstr {m : Nat} (ins : StarGenInstr K m) (μ : Fin m → K) (v : Fin m → K × K) :
    Fin m → K × K :=
  match ins with
  | StarGenInstr.shear i e _ => transv2 i (fun r => derivPair r e μ) v
  | StarGenInstr.access _ _ _ => v

def linStarInstrInv {m : Nat} (ins : StarGenInstr K m) (μ : Fin m → K) (v : Fin m → K × K) :
    Fin m → K × K :=
  match ins with
  | StarGenInstr.shear i e _ => transv2Inv i (fun r => derivPair r e μ) v
  | StarGenInstr.access _ _ _ => v

theorem linStarInstr_inv_left {m : Nat} (ins : StarGenInstr K m) (μ : Fin m → K) (v : Fin m → K × K) :
    linStarInstrInv ins μ (linStarInstr ins μ v) = v := by
  cases ins with
  | shear i e h => exact transv2_inv_left i _ v (derivPair_noVar h μ)
  | access _ _ _ => rfl

theorem linStarInstr_inv_right {m : Nat} (ins : StarGenInstr K m) (μ : Fin m → K) (v : Fin m → K × K) :
    linStarInstr ins μ (linStarInstrInv ins μ v) = v := by
  cases ins with
  | shear i e h => exact transv2_inv_right i _ v (derivPair_noVar h μ)
  | access _ _ _ => rfl

def linStarExec {m : Nat} (prog : List (StarGenInstr K m)) (μ : Fin m → K) (v : Fin m → K × K) :
    Fin m → K × K :=
  match prog with
  | [] => v
  | ins :: rest => linStarExec rest (diagStepStar ins μ) (linStarInstr ins μ v)

def linStarExecInv {m : Nat} (prog : List (StarGenInstr K m)) (μ : Fin m → K) (v : Fin m → K × K) :
    Fin m → K × K :=
  match prog with
  | [] => v
  | ins :: rest => linStarInstrInv ins μ (linStarExecInv rest (diagStepStar ins μ) v)

theorem linStarExecInv_append {m : Nat} (p1 p2 : List (StarGenInstr K m))
    (μ : Fin m → K) (v : Fin m → K × K) :
    linStarExecInv (p1 ++ p2) μ v = linStarExecInv p1 μ (linStarExecInv p2 (diagExecStar p1 μ) v) := by
  induction p1 generalizing μ v with
  | nil => rfl
  | cons ins rest ih =>
    simp only [List.cons_append, linStarExecInv, diagExecStar]
    rw [ih (diagStepStar ins μ) v]

theorem linStarExec_inv_right {m : Nat} (prog : List (StarGenInstr K m))
    (μ : Fin m → K) (v : Fin m → K × K) :
    linStarExec prog μ (linStarExecInv prog μ v) = v := by
  induction prog generalizing μ v with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linStarExec, linStarExecInv]
    rw [linStarInstr_inv_right, ih]

theorem linStarExec_zero {m : Nat} (prog : List (StarGenInstr K m)) (μ : Fin m → K) :
    linStarExec prog μ (fun _ => (0, 0)) = (fun _ => (0, 0)) := by
  induction prog generalizing μ with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linStarExec]
    have h0 : linStarInstr ins μ (fun _ => (0, 0)) = (fun _ => (0, 0)) := by
      cases ins with
      | shear i e _ => exact transv2_zero i _
      | access _ _ _ => rfl
    rw [h0]
    exact ih (diagStepStar ins μ)

theorem linStarExecInv_zero {m : Nat} (prog : List (StarGenInstr K m)) (μ : Fin m → K) :
    linStarExecInv prog μ (fun _ => (0, 0)) = (fun _ => (0, 0)) := by
  induction prog generalizing μ with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linStarExecInv, ih]
    cases ins with
    | shear i e _ => exact transv2Inv_zero i _
    | access _ _ _ => rfl

theorem linStarExec_add {m : Nat} (prog : List (StarGenInstr K m))
    (μ : Fin m → K) (v w : Fin m → K × K) :
    linStarExec prog μ (fun r => pairAdd (v r) (w r)) =
      fun r => pairAdd (linStarExec prog μ v r) (linStarExec prog μ w r) := by
  induction prog generalizing μ v w with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linStarExec]
    have hadd : linStarInstr ins μ (fun r => pairAdd (v r) (w r)) =
        fun r => pairAdd (linStarInstr ins μ v r) (linStarInstr ins μ w r) := by
      cases ins with
      | shear i e _ => exact transv2_add i _ v w
      | access _ _ _ => rfl
    rw [hadd]
    exact ih (diagStepStar ins μ) _ _

/-- Split `StarGenInstr` program right after the `seg`-th `access` instruction. -/
def splitAtStarAccess {m : Nat} (seg : Nat) (prog : List (StarGenInstr K m)) :
    List (StarGenInstr K m) × List (StarGenInstr K m) :=
  match seg with
  | 0 => ([], prog)
  | k + 1 =>
    match prog with
    | [] => ([], [])
    | StarGenInstr.shear i e h :: rest =>
      let (l, r) := splitAtStarAccess (k + 1) rest
      (StarGenInstr.shear i e h :: l, r)
    | StarGenInstr.access i lam mu :: rest =>
      let (l, r) := splitAtStarAccess k rest
      (StarGenInstr.access i lam mu :: l, r)

omit [CRing K] in
theorem splitAtStarAccess_count {m : Nat} (seg : Nat) (prog : List (StarGenInstr K m))
    (h : seg ≤ starGenAccessCount prog) :
    starGenAccessCount (splitAtStarAccess seg prog).1 = seg := by
  induction seg generalizing prog with
  | zero => simp [splitAtStarAccess, starGenAccessCount]
  | succ k ihk =>
    induction prog with
    | nil => simp [starGenAccessCount] at h
    | cons ins rest ihr =>
      cases ins with
      | shear i e he =>
        simp only [splitAtStarAccess, starGenAccessCount] at h ⊢
        exact ihr h
      | access i lam mu =>
        simp only [splitAtStarAccess, starGenAccessCount] at h ⊢
        have h' : k ≤ starGenAccessCount rest := by omega
        rw [ihk rest h']
        omega

omit [CRing K] in
theorem splitAtStarAccess_prefix_of_ge {m : Nat} (seg : Nat)
    {p1 p2 prog : List (StarGenInstr K m)} (happ : p1 ++ p2 = prog)
    (hge : seg ≤ starGenAccessCount p1) :
    ∃ mid, (splitAtStarAccess seg prog).1 ++ mid = p1 := by
  induction seg generalizing p1 p2 prog with
  | zero => exact ⟨p1, by simp [splitAtStarAccess]⟩
  | succ k ihk =>
    induction p1 generalizing prog with
    | nil => simp [starGenAccessCount] at hge
    | cons ins rest ihr =>
      subst happ
      cases ins with
      | shear i e he =>
        simp only [List.cons_append, splitAtStarAccess, starGenAccessCount] at hge ⊢
        rcases ihr rfl hge with ⟨mid, hmid⟩
        exact ⟨mid, by simp [hmid]⟩
      | access i lam mu =>
        simp only [List.cons_append, splitAtStarAccess, starGenAccessCount] at hge ⊢
        have hge' : k ≤ starGenAccessCount rest := by omega
        rcases ihk (p2 := p2) rfl hge' with ⟨mid, hmid⟩
        exact ⟨mid, by simp [hmid]⟩

end PairedLinear

-- =========================================================================
-- 3. Symmetric Block-Diagonal Cut `InSymCut`, `HasScalarConstDiag`, and `epsJordan`
-- =========================================================================

section SymCut

variable {K : Type u} [CRing K]

/-- Test input `X = ε • J_N` in `Mat (TruncPoly K (N + 1)) (N + 1)`. -/
def epsJordan (K : Type u) [CRing K] (N : Nat) : Mat (TruncPoly K (N + 1)) (N + 1) :=
  fun i j => ⟨fun d => if j.val = i.val + 1 ∧ d.val = 1 then 1 else 0⟩

/-- Constant (`ε^0`) term is scalar `μ • I_{N+1}` (vanishes off-diagonal and equals `μ` on diagonal). -/
def HasScalarConstDiag {N : Nat} (M : Mat (TruncPoly K (N + 1)) (N + 1)) (μ : K) : Prop :=
  ∀ i j : Fin (N + 1), (M i j).coeff ⟨0, Nat.zero_lt_succ N⟩ = if i = j then μ else 0

/-- Symmetric block-diagonal cut subalgebra `S_sym(cut) = M_{cut+1} ⊕ M_{N-cut}`:
    vanishes whenever `(i ≤ cut < j)` OR `(j ≤ cut < i)`. -/
def InSymCut {N : Nat} (cut : Nat) (M : Mat (TruncPoly K (N + 1)) (N + 1)) : Prop :=
  ∀ (i j : Fin (N + 1)) (d : Fin (N + 1)),
    ((i.val ≤ cut ∧ cut < j.val) ∨ (j.val ≤ cut ∧ cut < i.val)) → (M i j).coeff d = 0

theorem epsJordan_hasScalarConstDiag (N : Nat) : HasScalarConstDiag (epsJordan K N) 0 := by
  intro i j
  simp [epsJordan]

theorem epsJordan_npow_coeff (N : Nat) (k : Nat) (hk : k ≤ N)
    (i j : Fin (N + 1)) (d : Fin (N + 1)) :
    (NRing.npow (epsJordan K N) k i j).coeff d =
      if j.val = i.val + k ∧ d.val = k then 1 else 0 := by
  induction k generalizing j d with
  | zero =>
    simp only [NRing.npow_zero, Mat.one_apply, Nat.add_zero]
    by_cases hij : i = j
    · subst hij; simp [TruncPoly.one_coeff]
    · have hne : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
      simp [hij, hne]
  | succ m ih =>
    simp only [NRing.npow_succ, Mat.mul_apply, TruncPoly.finSum_coeff]
    by_cases hj : 0 < j.val
    · let jm1 : Fin (N + 1) := ⟨j.val - 1, by omega⟩
      rw [NRing.finSum_single jm1]
      · simp only [TruncPoly.mul_coeff]
        by_cases hd0 : d.val = 0
        · have hne : ¬ (j.val = i.val + (m + 1) ∧ d.val = m + 1) := by omega
          simp only [hd0, sumRange, CRing.zero_add, Nat.sub_zero]
          rw [TruncPoly.coeffAt_lt (epsJordan K N jm1 j) (Nat.zero_lt_succ N)]
          simp [epsJordan, NRing.mul_zero]
        · rw [sumRange_single (d.val + 1) (d.val - 1) (by omega)]
          · have hsub : d.val - (d.val - 1) = 1 := by omega
            have hdm1 : d.val - 1 < N + 1 := by have := d.isLt; omega
            have h1lt : 1 < N + 1 := by omega
            rw [hsub, TruncPoly.coeffAt_lt _ hdm1, TruncPoly.coeffAt_lt _ h1lt]
            rw [ih (by omega) jm1 ⟨d.val - 1, hdm1⟩]
            have hstep : j.val = jm1.val + 1 := by dsimp [jm1]; omega
            have hej : (epsJordan K N jm1 j).coeff ⟨1, h1lt⟩ = 1 := by simp [epsJordan, hstep]
            rw [hej, NRing.mul_one]
            by_cases hcond : jm1.val = i.val + m ∧ d.val - 1 = m
            · have hcond' : j.val = i.val + (m + 1) ∧ d.val = m + 1 := by
                dsimp [jm1] at hcond; omega
              simp [hcond, hcond']
            · have hcond' : ¬ (j.val = i.val + (m + 1) ∧ d.val = m + 1) := by
                dsimp [jm1] at hcond; omega
              simp [hcond, hcond']
          · intro e he hne
            have hsub_ne : d.val - e ≠ 1 := by omega
            have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
            rw [TruncPoly.coeffAt_lt (epsJordan K N jm1 j) hsub_lt]
            simp [epsJordan, hsub_ne, NRing.mul_zero]
      · intro r hr
        simp only [TruncPoly.mul_coeff]
        apply sumRange_eq_zero
        intro e he
        have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
        rw [TruncPoly.coeffAt_lt (epsJordan K N r j) hsub_lt]
        have hne : j.val ≠ r.val + 1 := by
          intro heq; apply hr; apply Fin.ext; dsimp [jm1]; omega
        simp [epsJordan, hne, NRing.mul_zero]
    · have hj0 : j.val = 0 := by omega
      have hne_rhs : ¬ (j.val = i.val + (m + 1) ∧ d.val = m + 1) := by omega
      rw [if_neg_local hne_rhs]
      apply NRing.finSum_eq_zero
      intro r
      simp only [TruncPoly.mul_coeff]
      apply sumRange_eq_zero
      intro e he
      have hsub_lt : d.val - e < N + 1 := by have := d.isLt; omega
      rw [TruncPoly.coeffAt_lt (epsJordan K N r j) hsub_lt]
      have hne : j.val ≠ r.val + 1 := by omega
      simp [epsJordan, hne, NRing.mul_zero]
where
  if_neg_local {α : Type u} {p : Prop} [Decidable p] {a b : α} (h : ¬ p) :
      (if p then a else b) = b := by
    simp [h]

theorem epsJordan_evalUnivar_coeff (N : Nat) (f : List K) (k : Nat) (hk : k ≤ N)
    (i j : Fin (N + 1)) (hij : j.val = i.val + k) :
    (KAlg.evalUnivar f (epsJordan K N) i j).coeff ⟨k, by omega⟩ = KAlg.coeff f k := by
  induction f generalizing k i j with
  | nil => simp [KAlg.evalUnivar, KAlg.coeff]
  | cons c cs ih =>
    simp only [KAlg.evalUnivar, Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff,
      Mat.one_apply]
    cases k with
    | zero =>
      have heq : i = j := Fin.ext (by omega)
      subst heq
      simp only [↓reduceIte, TruncPoly.one_coeff, KAlg.coeff]
      have hmul0 : ((epsJordan K N * KAlg.evalUnivar cs (epsJordan K N)) i i).coeff ⟨0, by omega⟩ = 0 := by
        simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
        apply NRing.finSum_eq_zero
        intro r
        rw [TruncPoly.mul_zero_deg _ _ rfl]
        simp [epsJordan, NRing.zero_mul]
      rw [hmul0, NRing.mul_one, NRing.add_zero]
    | succ m =>
      have hne : i ≠ j := fun h => by subst h; omega
      simp only [hne, ↓reduceIte, TruncPoly.zero_coeff, NRing.mul_zero, CRing.zero_add, KAlg.coeff]
      have hi1 : i.val + 1 < N + 1 := by have := j.isLt; omega
      let i1 : Fin (N + 1) := ⟨i.val + 1, hi1⟩
      simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
      rw [NRing.finSum_single i1]
      · simp only [TruncPoly.mul_coeff]
        rw [sumRange_single (m + 1 + 1) 1 (by omega)]
        · have h1lt : 1 < N + 1 := by omega
          have hsub : m + 1 - 1 = m := by omega
          have hmlt : m < N + 1 := by omega
          rw [hsub, TruncPoly.coeffAt_lt _ h1lt, TruncPoly.coeffAt_lt _ hmlt]
          have hej : (epsJordan K N i i1).coeff ⟨1, h1lt⟩ = 1 := by simp [epsJordan, i1]
          rw [hej, CRing.one_mul]
          exact ih m (by omega) i1 j (by simp [i1]; omega)
        · intro e he hne1
          have helt : e < N + 1 := by omega
          rw [TruncPoly.coeffAt_lt (epsJordan K N i i1) helt]
          simp [epsJordan, hne1, NRing.zero_mul]
      · intro r hr
        simp only [TruncPoly.mul_coeff]
        apply sumRange_eq_zero
        intro e he
        have helt : e < N + 1 := by omega
        rw [TruncPoly.coeffAt_lt (epsJordan K N i r) helt]
        have hne_r : r.val ≠ i.val + 1 := fun hv => hr (Fin.ext (by simpa [i1] using hv))
        simp [epsJordan, hne_r, NRing.zero_mul]

theorem epsJordan_evalUnivar_corner (N : Nat) (f : List K) :
    (KAlg.evalUnivar f (epsJordan K N) ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩).coeff
        ⟨N, Nat.lt_succ_self N⟩ = KAlg.coeff f N :=
  epsJordan_evalUnivar_coeff N f N (Nat.le_refl N)
    ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ (by simp)

-- Closure of HasScalarConstDiag under ALL 9 StarExpr operations!
theorem hasScalarConstDiag_zero {N : Nat} :
    HasScalarConstDiag (0 : Mat (TruncPoly K (N + 1)) (N + 1)) 0 := by
  intro i j; by_cases h : i = j <;> simp [h]

theorem hasScalarConstDiag_one {N : Nat} :
    HasScalarConstDiag (1 : Mat (TruncPoly K (N + 1)) (N + 1)) 1 := by
  intro i j; by_cases h : i = j <;> simp [Mat.one_apply, h]

theorem hasScalarConstDiag_smul {N : Nat} (c : K) {A : Mat (TruncPoly K (N + 1)) (N + 1)} {μ : K}
    (hA : HasScalarConstDiag A μ) : HasScalarConstDiag (KAlg.act c A) (c * μ) := by
  intro i j
  simp only [Mat.kalgTrunc_smul_coeff, hA i j]
  by_cases h : i = j <;> simp [h, NRing.mul_zero]

theorem hasScalarConstDiag_add {N : Nat} {A B : Mat (TruncPoly K (N + 1)) (N + 1)} {μA μB : K}
    (hA : HasScalarConstDiag A μA) (hB : HasScalarConstDiag B μB) :
    HasScalarConstDiag (A + B) (μA + μB) := by
  intro i j
  simp only [Mat.add_apply, TruncPoly.add_coeff, hA i j, hB i j]
  by_cases h : i = j <;> simp [h, NRing.add_zero]

theorem hasScalarConstDiag_mul {N : Nat} {A B : Mat (TruncPoly K (N + 1)) (N + 1)} {μA μB : K}
    (hA : HasScalarConstDiag A μA) (hB : HasScalarConstDiag B μB) :
    HasScalarConstDiag (A * B) (μA * μB) := by
  intro i j
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  rw [NRing.finSum_single i]
  · rw [TruncPoly.mul_zero_deg _ _ rfl, hA i i, hB i j]
    simp only [↓reduceIte]
    by_cases h : i = j <;> simp [h, NRing.mul_zero]
  · intro r hr
    rw [TruncPoly.mul_zero_deg _ _ rfl, hA i r]
    have hne : i ≠ r := Ne.symm hr
    simp [hne, NRing.zero_mul]

theorem hasScalarConstDiag_trans {N : Nat} {A : Mat (TruncPoly K (N + 1)) (N + 1)} {μ : K}
    (hA : HasScalarConstDiag A μ) : HasScalarConstDiag (matTrans A) μ := by
  intro i j
  simp only [matTrans, hA j i]
  by_cases h : i = j
  · subst h; simp
  · have h' : j ≠ i := Ne.symm h
    simp [h, h']

theorem hasScalarConstDiag_diag {N : Nat} {A : Mat (TruncPoly K (N + 1)) (N + 1)} {μ : K}
    (hA : HasScalarConstDiag A μ) : HasScalarConstDiag (matDiag A) μ := by
  intro i j
  by_cases h : i = j
  · subst h
    simp only [matDiag, ↓reduceIte]
    have h1 := hA i i
    simp only [↓reduceIte] at h1
    exact h1
  · simp [matDiag, h]

theorem hasScalarConstDiag_had {N : Nat} {A B : Mat (TruncPoly K (N + 1)) (N + 1)} {μA μB : K}
    (hA : HasScalarConstDiag A μA) (hB : HasScalarConstDiag B μB) :
    HasScalarConstDiag (matHad A B) (μA * μB) := by
  intro i j
  simp only [matHad]
  rw [TruncPoly.mul_zero_deg _ _ rfl, hA i j, hB i j]
  by_cases h : i = j <;> simp [h, NRing.mul_zero]

theorem evalStar_hasScalarConstDiag {m N : Nat} (e : StarExpr K m)
    (regs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)) (μ : Fin m → K)
    (h : ∀ r, HasScalarConstDiag (regs r) (μ r)) :
    HasScalarConstDiag (evalStar e regs) (evalStarScalar e μ) := by
  induction e with
  | zero => exact hasScalarConstDiag_zero
  | one => exact hasScalarConstDiag_one
  | var r => exact h r
  | smul c e1 ih => exact hasScalarConstDiag_smul c ih
  | add e1 e2 ih1 ih2 => exact hasScalarConstDiag_add ih1 ih2
  | mul e1 e2 ih1 ih2 => exact hasScalarConstDiag_mul ih1 ih2
  | trans e1 ih => exact hasScalarConstDiag_trans ih
  | diag e1 ih => exact hasScalarConstDiag_diag ih
  | had e1 e2 ih1 ih2 => exact hasScalarConstDiag_had ih1 ih2

-- Closure of InSymCut under ALL 9 StarExpr operations!
theorem inSymCut_zero {N : Nat} (cut : Nat) :
    InSymCut cut (0 : Mat (TruncPoly K (N + 1)) (N + 1)) := fun _ _ _ _ => rfl

theorem inSymCut_one {N : Nat} (cut : Nat) :
    InSymCut cut (1 : Mat (TruncPoly K (N + 1)) (N + 1)) := by
  intro i j d hcr
  have hne : i ≠ j := by rintro rfl; omega
  simp [Mat.one_apply, hne]

theorem inSymCut_smul {N : Nat} (cut : Nat) (c : K) {A : Mat (TruncPoly K (N + 1)) (N + 1)}
    (hA : InSymCut cut A) : InSymCut cut (KAlg.act c A) := by
  intro i j d hcr
  simp only [Mat.kalgTrunc_smul_coeff, hA i j d hcr, NRing.mul_zero]

theorem inSymCut_add {N : Nat} (cut : Nat) {A B : Mat (TruncPoly K (N + 1)) (N + 1)}
    (hA : InSymCut cut A) (hB : InSymCut cut B) : InSymCut cut (A + B) := by
  intro i j d hcr
  simp only [Mat.add_apply, TruncPoly.add_coeff, hA i j d hcr, hB i j d hcr, NRing.add_zero]

theorem inSymCut_mul {N : Nat} (cut : Nat) {A B : Mat (TruncPoly K (N + 1)) (N + 1)}
    (hA : InSymCut cut A) (hB : InSymCut cut B) : InSymCut cut (A * B) := by
  intro i j d hcr
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  apply NRing.finSum_eq_zero
  intro r
  simp only [TruncPoly.mul_coeff]
  apply sumRange_eq_zero
  intro e he
  have helt : e < N + 1 := by have := d.isLt; omega
  have hsub : d.val - e < N + 1 := by have := d.isLt; omega
  rw [TruncPoly.coeffAt_lt (A i r) helt, TruncPoly.coeffAt_lt (B r j) hsub]
  rcases hcr with ⟨hi, hj⟩ | ⟨hj, hi⟩
  · by_cases hr : r.val ≤ cut
    · rw [hB r j ⟨d.val - e, hsub⟩ (Or.inl ⟨hr, hj⟩), NRing.mul_zero]
    · rw [hA i r ⟨e, helt⟩ (Or.inl ⟨hi, by omega⟩), NRing.zero_mul]
  · by_cases hr : r.val ≤ cut
    · rw [hA i r ⟨e, helt⟩ (Or.inr ⟨hr, hi⟩), NRing.zero_mul]
    · rw [hB r j ⟨d.val - e, hsub⟩ (Or.inr ⟨hj, by omega⟩), NRing.mul_zero]

theorem inSymCut_trans {N : Nat} (cut : Nat) {A : Mat (TruncPoly K (N + 1)) (N + 1)}
    (hA : InSymCut cut A) : InSymCut cut (matTrans A) := by
  intro i j d hcr
  simp only [matTrans]
  exact hA j i d (Or.symm hcr)

theorem inSymCut_diag {N : Nat} (cut : Nat) (A : Mat (TruncPoly K (N + 1)) (N + 1)) :
    InSymCut cut (matDiag A) := by
  intro i j d hcr
  have hne : i ≠ j := by rintro rfl; omega
  simp [matDiag, hne]

theorem inSymCut_had {N : Nat} (cut : Nat) {A B : Mat (TruncPoly K (N + 1)) (N + 1)}
    (hA : InSymCut cut A) : InSymCut cut (matHad A B) := by
  intro i j d hcr
  simp only [matHad, TruncPoly.mul_coeff]
  apply sumRange_eq_zero
  intro e he
  have helt : e < N + 1 := by have := d.isLt; omega
  rw [TruncPoly.coeffAt_lt (A i j) helt, hA i j ⟨e, helt⟩ hcr, NRing.zero_mul]

theorem evalStar_inSymCut {m N : Nat} (cut : Nat) (e : StarExpr K m)
    (regs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (h : ∀ r, InSymCut cut (regs r)) : InSymCut cut (evalStar e regs) := by
  induction e with
  | zero => exact inSymCut_zero cut
  | one => exact inSymCut_one cut
  | var r => exact h r
  | smul c e1 ih => exact inSymCut_smul cut c ih
  | add e1 e2 ih1 ih2 => exact inSymCut_add cut ih1 ih2
  | mul e1 e2 ih1 ih2 => exact inSymCut_mul cut ih1 ih2
  | trans e1 ih => exact inSymCut_trans cut ih
  | diag e1 _ => exact inSymCut_diag cut _
  | had e1 _ ih1 _ => exact inSymCut_had cut ih1

-- =========================================================================
-- 4. Degree-`d` Truncation, Agreement, and Exact Paired Off-Diagonal Linearization
-- =========================================================================

theorem truncPolyMat_hasScalarConstDiag {N d : Nat} (hd : 1 ≤ d)
    {M : Mat (TruncPoly K (N + 1)) (N + 1)} {μ : K}
    (hM : HasScalarConstDiag M μ) : HasScalarConstDiag (Mat.truncPolyMat d M) μ := by
  intro i j
  rw [Mat.truncPolyMat_lt d M i j (by simp; omega)]
  exact hM i j

theorem evalStar_agree_lt {m N : Nat} (d : Nat) (e : StarExpr K m)
    (regs regs' : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (hag : ∀ r i j (k : Fin (N + 1)), k.val < d → (regs r i j).coeff k = (regs' r i j).coeff k) :
    ∀ i j (k : Fin (N + 1)), k.val < d →
      (evalStar e regs i j).coeff k = (evalStar e regs' i j).coeff k := by
  induction e with
  | zero => intro _ _ _ _; rfl
  | one => intro _ _ _ _; rfl
  | var r => exact hag r
  | smul c e1 ih =>
    intro i j k hk
    simp only [evalStar, Mat.kalgTrunc_smul_coeff, ih i j k hk]
  | add e1 e2 ih1 ih2 =>
    intro i j k hk
    simp only [evalStar, Mat.add_apply, TruncPoly.add_coeff, ih1 i j k hk, ih2 i j k hk]
  | mul e1 e2 ih1 ih2 =>
    intro i j k hk
    simp only [evalStar, Mat.mul_apply, TruncPoly.finSum_coeff]
    apply NRing.finSum_congr
    intro r
    exact TruncPoly.mul_agree_lt d (ih1 i r) (ih2 r j) k hk
  | trans e1 ih =>
    intro i j k hk
    simp only [evalStar, matTrans]
    exact ih j i k hk
  | diag e1 ih =>
    intro i j k hk
    simp only [evalStar, matDiag]
    by_cases hij : i = j
    · subst hij; simp [ih i i k hk]
    · simp [hij]
  | had e1 e2 ih1 ih2 =>
    intro i j k hk
    simp only [evalStar, matHad]
    exact TruncPoly.mul_agree_lt d (ih1 i j) (ih2 i j) k hk

theorem mul_star_deg_linear {N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    {A B : Mat (TruncPoly K (N + 1)) (N + 1)} {μA μB : K}
    (hAd : HasScalarConstDiag A μA) (hBd : HasScalarConstDiag B μB)
    (i j : Fin (N + 1)) :
    ((A * B) i j).coeff d =
      ((Mat.truncPolyMat d.val A * Mat.truncPolyMat d.val B) i j).coeff d +
        μA * (B i j).coeff d + (A i j).coeff d * μB := by
  simp only [Mat.mul_apply, TruncPoly.finSum_coeff]
  have hpt : ∀ r : Fin (N + 1),
      (A i r * B r j).coeff d =
        (Mat.truncPolyMat d.val A i r * Mat.truncPolyMat d.val B r j).coeff d +
          (A i r).coeff ⟨0, Nat.zero_lt_succ N⟩ * (B r j).coeff d +
            (A i r).coeff d * (B r j).coeff ⟨0, Nat.zero_lt_succ N⟩ :=
    fun r => TruncPoly.mul_deg_linear hd (A i r) (B r j)
  rw [NRing.finSum_congr hpt, NRing.finSum_add, NRing.finSum_add]
  have hS1 :
      NRing.finSum (fun r : Fin (N + 1) => (A i r).coeff ⟨0, Nat.zero_lt_succ N⟩ * (B r j).coeff d) =
        μA * (B i j).coeff d := by
    rw [NRing.finSum_single i]
    · rw [hAd i i]; simp
    · intro r hr
      have hne : i ≠ r := Ne.symm hr
      rw [hAd i r]; simp [hne, NRing.zero_mul]
  have hS2 :
      NRing.finSum (fun r : Fin (N + 1) => (A i r).coeff d * (B r j).coeff ⟨0, Nat.zero_lt_succ N⟩) =
        (A i j).coeff d * μB := by
    rw [NRing.finSum_single j]
    · rw [hBd j j]; simp
    · intro r hr
      rw [hBd r j]; simp [hr, NRing.mul_zero]
  rw [hS1, hS2]

/-- **EXACT PAIRED OFF-DIAGONAL LINEARIZATION** for EVERY `StarExpr K m` (`a ≠ b`, `1 ≤ d`)! -/
theorem evalStar_offdiag_linear {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (e : StarExpr K m) (regs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)) (μ : Fin m → K)
    (hdiag : ∀ r, HasScalarConstDiag (regs r) (μ r))
    {a b : Fin (N + 1)} (hab : a ≠ b) :
    (evalStar e regs a b).coeff d =
      (evalStar e (fun r => Mat.truncPolyMat d.val (regs r)) a b).coeff d +
        NRing.finSum (fun r : Fin m =>
          (derivPair r e μ).1 * (regs r a b).coeff d +
          (derivPair r e μ).2 * (regs r b a).coeff d) := by
  let tregs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1) := fun r => Mat.truncPolyMat d.val (regs r)
  have htd : ∀ r, HasScalarConstDiag (tregs r) (μ r) :=
    fun r => truncPolyMat_hasScalarConstDiag hd (hdiag r)
  have hag : ∀ r x y (k : Fin (N + 1)), k.val < d.val →
      (regs r x y).coeff k = (tregs r x y).coeff k :=
    fun r x y _ hk => (Mat.truncPolyMat_lt d.val (regs r) x y hk).symm
  induction e generalizing a b with
  | zero =>
    simp only [evalStar, derivPair, NRing.zero_mul, NRing.add_zero]
    rw [NRing.finSum_zero, NRing.add_zero]
  | one =>
    simp only [evalStar, derivPair, NRing.zero_mul, NRing.add_zero]
    rw [NRing.finSum_zero, NRing.add_zero]
  | var s =>
    simp only [evalStar, derivPair]
    have hts0 : (tregs s a b).coeff d = 0 := Mat.truncPolyMat_ge d.val (regs s) a b (Nat.le_refl _)
    rw [hts0, CRing.zero_add]
    rw [NRing.finSum_single s]
    · simp [CRing.one_mul, NRing.zero_mul, NRing.add_zero]
    · intro r hr
      have hne : s ≠ r := Ne.symm hr
      simp [hne, NRing.zero_mul, NRing.add_zero]
  | smul c e1 ih =>
    simp only [evalStar, derivPair, Mat.kalgTrunc_smul_coeff]
    rw [ih hab, CRing.left_distrib]
    congr 1
    rw [NRing.finSum_mul_left]
    apply NRing.finSum_congr
    intro r
    rw [CRing.left_distrib, CRing.mul_assoc, CRing.mul_assoc]
  | add e1 e2 ih1 ih2 =>
    simp only [evalStar, derivPair, Mat.add_apply, TruncPoly.add_coeff]
    rw [ih1 hab, ih2 hab, add4_rearrange]
    congr 1
    rw [← NRing.finSum_add]
    apply NRing.finSum_congr
    intro r
    rw [NRing.right_distrib, NRing.right_distrib, add4_rearrange]
  | mul e1 e2 ih1 ih2 =>
    simp only [evalStar, derivPair]
    have hmul := mul_star_deg_linear hd
      (evalStar_hasScalarConstDiag e1 regs μ hdiag)
      (evalStar_hasScalarConstDiag e2 regs μ hdiag) a b
    have hmul_t := mul_star_deg_linear hd
      (evalStar_hasScalarConstDiag e1 tregs μ htd)
      (evalStar_hasScalarConstDiag e2 tregs μ htd) a b
    have hteq1 : Mat.truncPolyMat d.val (evalStar e1 regs) =
        Mat.truncPolyMat d.val (evalStar e1 tregs) := by
      apply Mat.ext; intro x y; apply TruncPoly.ext; intro k
      by_cases hlt : k.val < d.val
      · rw [Mat.truncPolyMat_lt d.val _ x y hlt, Mat.truncPolyMat_lt d.val _ x y hlt]
        exact evalStar_agree_lt d.val e1 regs tregs hag x y k hlt
      · rw [Mat.truncPolyMat_ge d.val _ x y (by omega), Mat.truncPolyMat_ge d.val _ x y (by omega)]
    have hteq2 : Mat.truncPolyMat d.val (evalStar e2 regs) =
        Mat.truncPolyMat d.val (evalStar e2 tregs) := by
      apply Mat.ext; intro x y; apply TruncPoly.ext; intro k
      by_cases hlt : k.val < d.val
      · rw [Mat.truncPolyMat_lt d.val _ x y hlt, Mat.truncPolyMat_lt d.val _ x y hlt]
        exact evalStar_agree_lt d.val e2 regs tregs hag x y k hlt
      · rw [Mat.truncPolyMat_ge d.val _ x y (by omega), Mat.truncPolyMat_ge d.val _ x y (by omega)]
    rw [hteq1, hteq2] at hmul
    rw [hmul, ih1 hab, ih2 hab, CRing.left_distrib, NRing.right_distrib]
    have hsum :
        NRing.finSum (fun r : Fin m =>
          (evalStarScalar e1 μ * (derivPair r e2 μ).1 + (derivPair r e1 μ).1 * evalStarScalar e2 μ) *
            (regs r a b).coeff d +
          (evalStarScalar e1 μ * (derivPair r e2 μ).2 + (derivPair r e1 μ).2 * evalStarScalar e2 μ) *
            (regs r b a).coeff d) =
        evalStarScalar e1 μ *
          NRing.finSum (fun r => (derivPair r e2 μ).1 * (regs r a b).coeff d +
            (derivPair r e2 μ).2 * (regs r b a).coeff d) +
        NRing.finSum (fun r => (derivPair r e1 μ).1 * (regs r a b).coeff d +
            (derivPair r e1 μ).2 * (regs r b a).coeff d) * evalStarScalar e2 μ := by
      rw [NRing.finSum_mul_left, NRing.finSum_mul_right, ← NRing.finSum_add]
      apply NRing.finSum_congr
      intro r
      rw [NRing.right_distrib, NRing.right_distrib, CRing.left_distrib, NRing.right_distrib,
        CRing.mul_assoc, CRing.mul_assoc, CRing.mul_assoc, CRing.mul_assoc,
        CRing.mul_comm (evalStarScalar e2 μ) ((regs r a b).coeff d),
        CRing.mul_comm (evalStarScalar e2 μ) ((regs r b a).coeff d),
        add4_rearrange,
        ← CRing.mul_assoc ((derivPair r e1 μ).1), ← CRing.mul_assoc ((derivPair r e1 μ).2)]
    rw [hsum, hmul_t]
    let p0 := ((Mat.truncPolyMat d.val (evalStar e1 tregs) * Mat.truncPolyMat d.val (evalStar e2 tregs)) a b).coeff d
    let q1 := evalStarScalar e1 μ * (evalStar e2 tregs a b).coeff d
    let q2 := evalStarScalar e1 μ *
      NRing.finSum (fun r => (derivPair r e2 μ).1 * (regs r a b).coeff d +
        (derivPair r e2 μ).2 * (regs r b a).coeff d)
    let r1 := (evalStar e1 tregs a b).coeff d * evalStarScalar e2 μ
    let r2 := NRing.finSum (fun r => (derivPair r e1 μ).1 * (regs r a b).coeff d +
        (derivPair r e1 μ).2 * (regs r b a).coeff d) * evalStarScalar e2 μ
    change (p0 + (q1 + q2)) + (r1 + r2) = ((p0 + q1) + r1) + (q2 + r2)
    calc
      (p0 + (q1 + q2)) + (r1 + r2)
          = ((p0 + q1) + q2) + (r1 + r2) := by rw [← CRing.add_assoc p0 q1 q2]
      _ = ((p0 + q1) + r1) + (q2 + r2) := add4_rearrange (p0 + q1) q2 r1 r2
  | trans e1 ih =>
    simp only [evalStar, matTrans, derivPair]
    rw [ih (Ne.symm hab)]
    congr 1
    apply NRing.finSum_congr
    intro r
    exact CRing.add_comm _ _
  | diag e1 _ =>
    simp only [evalStar, matDiag, hab, ↓reduceIte, TruncPoly.zero_coeff, derivPair,
      NRing.zero_mul, NRing.add_zero]
    rw [NRing.finSum_zero, NRing.add_zero]
  | had e1 e2 _ _ =>
    simp only [evalStar, matHad, derivPair, NRing.zero_mul, NRing.add_zero]
    rw [NRing.finSum_zero, NRing.add_zero]
    rw [TruncPoly.mul_deg_linear hd]
    have h10 : (evalStar e1 regs a b).coeff ⟨0, by omega⟩ = 0 := by
      have h := evalStar_hasScalarConstDiag e1 regs μ hdiag a b
      simp [hab] at h; exact h
    have h20 : (evalStar e2 regs a b).coeff ⟨0, by omega⟩ = 0 := by
      have h := evalStar_hasScalarConstDiag e2 regs μ hdiag a b
      simp [hab] at h; exact h
    rw [h10, h20, NRing.zero_mul, NRing.mul_zero, NRing.add_zero, NRing.add_zero]
    have heq1 : TruncPoly.truncPoly d.val (evalStar e1 regs a b) =
        TruncPoly.truncPoly d.val (evalStar e1 tregs a b) := by
      apply TruncPoly.ext; intro k
      by_cases hlt : k.val < d.val
      · rw [TruncPoly.truncPoly_lt d.val _ hlt, TruncPoly.truncPoly_lt d.val _ hlt]
        exact evalStar_agree_lt d.val e1 regs tregs hag a b k hlt
      · rw [TruncPoly.truncPoly_ge d.val _ (by omega), TruncPoly.truncPoly_ge d.val _ (by omega)]
    have heq2 : TruncPoly.truncPoly d.val (evalStar e2 regs a b) =
        TruncPoly.truncPoly d.val (evalStar e2 tregs a b) := by
      apply TruncPoly.ext; intro k
      by_cases hlt : k.val < d.val
      · rw [TruncPoly.truncPoly_lt d.val _ hlt, TruncPoly.truncPoly_lt d.val _ hlt]
        exact evalStar_agree_lt d.val e2 regs tregs hag a b k hlt
      · rw [TruncPoly.truncPoly_ge d.val _ (by omega), TruncPoly.truncPoly_ge d.val _ (by omega)]
    rw [heq1, heq2]
    symm
    rw [TruncPoly.mul_deg_linear hd]
    have ht10 : (evalStar e1 tregs a b).coeff ⟨0, by omega⟩ = 0 := by
      have h := evalStar_hasScalarConstDiag e1 tregs μ htd a b
      simp [hab] at h; exact h
    have ht20 : (evalStar e2 tregs a b).coeff ⟨0, by omega⟩ = 0 := by
      have h := evalStar_hasScalarConstDiag e2 tregs μ htd a b
      simp [hab] at h; exact h
    rw [ht10, ht20, NRing.zero_mul, NRing.mul_zero, NRing.add_zero, NRing.add_zero]

-- Program execution invariants & paired off-diagonal perturbation linearity
theorem execStarGenInstr_hasScalarConstDiag {m N : Nat} (ins : StarGenInstr K m)
    {regs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)} {μ : Fin m → K}
    (hd : ∀ r, HasScalarConstDiag (regs r) (μ r)) :
    ∀ r, HasScalarConstDiag (execStarGenInstr ins (epsJordan K N) regs r) (diagStepStar ins μ r) := by
  intro r
  cases ins with
  | shear i e _ =>
    simp only [execStarGenInstr, diagStepStar]
    by_cases hri : r = i
    · subst hri; rw [upd_same, upd_same]
      exact hasScalarConstDiag_add (hd r) (evalStar_hasScalarConstDiag e regs μ hd)
    · rw [upd_ne _ _ hri, upd_ne _ _ hri]; exact hd r
  | access i lam mu =>
    simp only [execStarGenInstr, diagStepStar]
    by_cases hri : r = i
    · subst hri; rw [upd_same]
      have h1 : HasScalarConstDiag (KAlg.act lam (epsJordan K N)) (lam * 0) :=
        hasScalarConstDiag_smul lam (epsJordan_hasScalarConstDiag N)
      have h2 : HasScalarConstDiag (KAlg.act mu (matTrans (epsJordan K N))) (mu * 0) :=
        hasScalarConstDiag_smul mu (hasScalarConstDiag_trans (epsJordan_hasScalarConstDiag N))
      rw [NRing.mul_zero] at h1 h2
      have hadd := hasScalarConstDiag_add (hasScalarConstDiag_add (hd r) h1) h2
      rw [NRing.add_zero, NRing.add_zero] at hadd
      exact hadd
    · rw [upd_ne _ _ hri]; exact hd r

theorem execStarGenProg_hasScalarConstDiag {m N : Nat} (prog : List (StarGenInstr K m))
    {regs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)} {μ : Fin m → K}
    (hd : ∀ r, HasScalarConstDiag (regs r) (μ r)) :
    ∀ r, HasScalarConstDiag (execStarGenProg prog (epsJordan K N) regs r) (diagExecStar prog μ r) := by
  induction prog generalizing regs μ with
  | nil => exact hd
  | cons ins rest ih => exact ih (execStarGenInstr_hasScalarConstDiag ins hd)

theorem execStarGenInstr_agree_lt {m N : Nat} (d : Nat) (ins : StarGenInstr K m)
    {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)}
    (hag : ∀ r i j (k : Fin (N + 1)), k.val < d → (regs r i j).coeff k = (regs' r i j).coeff k) :
    ∀ r i j (k : Fin (N + 1)), k.val < d →
      (execStarGenInstr ins (epsJordan K N) regs r i j).coeff k =
        (execStarGenInstr ins (epsJordan K N) regs' r i j).coeff k := by
  intro r i j k hk
  cases ins with
  | shear idx e _ =>
    simp only [execStarGenInstr]
    by_cases hri : r = idx
    · subst hri; simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
      rw [hag r i j k hk, evalStar_agree_lt d e regs regs' hag i j k hk]
    · simp only [upd_ne _ _ hri]; exact hag r i j k hk
  | access idx lam mu =>
    simp only [execStarGenInstr]
    by_cases hri : r = idx
    · subst hri; simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]; rw [hag r i j k hk]
    · simp only [upd_ne _ _ hri]; exact hag r i j k hk

theorem execStarGenProg_agree_lt {m N : Nat} (d : Nat) (prog : List (StarGenInstr K m))
    {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)}
    (hag : ∀ r i j (k : Fin (N + 1)), k.val < d → (regs r i j).coeff k = (regs' r i j).coeff k) :
    ∀ r i j (k : Fin (N + 1)), k.val < d →
      (execStarGenProg prog (epsJordan K N) regs r i j).coeff k =
        (execStarGenProg prog (epsJordan K N) regs' r i j).coeff k := by
  induction prog generalizing regs regs' with
  | nil => exact hag
  | cons ins rest ih => exact ih (execStarGenInstr_agree_lt d ins hag)

def pairAt {m N : Nat} (regs : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (a b : Fin (N + 1)) (d : Fin (N + 1)) : Fin m → K × K :=
  fun r => ((regs r a b).coeff d, (regs r b a).coeff d)

theorem execStarGenInstr_offdiag_shift {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (ins : StarGenInstr K m) {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)} {μ : Fin m → K}
    (hdiag : ∀ r, HasScalarConstDiag (regs r) (μ r))
    (hag : ∀ r i j (k : Fin (N + 1)), k.val < d.val → (regs r i j).coeff k = (regs' r i j).coeff k)
    {a b : Fin (N + 1)} (hab : a ≠ b) {Δ : Fin m → K × K}
    (hΔ : ∀ r, pairAt regs' a b d r = pairAdd (pairAt regs a b d r) (Δ r)) :
    ∀ r, pairAt (execStarGenInstr ins (epsJordan K N) regs') a b d r =
      pairAdd (pairAt (execStarGenInstr ins (epsJordan K N) regs) a b d r)
        (linStarInstr ins μ Δ r) := by
  have hdiag' : ∀ r, HasScalarConstDiag (regs' r) (μ r) := fun r x y => by
    rw [← hag r x y ⟨0, Nat.zero_lt_succ N⟩ (by simp; omega)]; exact hdiag r x y
  have htrunc_eq :
      (fun r => Mat.truncPolyMat d.val (regs' r)) = (fun r => Mat.truncPolyMat d.val (regs r)) := by
    funext r; apply Mat.ext; intro x y; apply TruncPoly.ext; intro k
    by_cases hlt : k.val < d.val
    · rw [Mat.truncPolyMat_lt d.val _ x y hlt, Mat.truncPolyMat_lt d.val _ x y hlt]
      exact (hag r x y k hlt).symm
    · rw [Mat.truncPolyMat_ge d.val _ x y (by omega), Mat.truncPolyMat_ge d.val _ x y (by omega)]
  have hΔ1 : ∀ r, (regs' r a b).coeff d = (regs r a b).coeff d + (Δ r).1 :=
    fun r => congrArg Prod.fst (hΔ r)
  have hΔ2 : ∀ r, (regs' r b a).coeff d = (regs r b a).coeff d + (Δ r).2 :=
    fun r => congrArg Prod.snd (hΔ r)
  intro r
  cases ins with
  | shear idx e _ =>
    simp only [pairAt, pairAdd, execStarGenInstr, linStarInstr, transv2]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
      apply Prod.ext
      · rw [hΔ1 r, evalStar_offdiag_linear hd e regs' μ hdiag' hab,
          evalStar_offdiag_linear hd e regs μ hdiag hab, htrunc_eq]
        have hsum :
            NRing.finSum (fun s => (derivPair s e μ).1 * (regs' s a b).coeff d +
                (derivPair s e μ).2 * (regs' s b a).coeff d) =
              NRing.finSum (fun s => (derivPair s e μ).1 * (regs s a b).coeff d +
                (derivPair s e μ).2 * (regs s b a).coeff d) +
              NRing.finSum (fun s => (derivPair s e μ).1 * (Δ s).1 +
                (derivPair s e μ).2 * (Δ s).2) := by
          rw [← NRing.finSum_add]
          apply NRing.finSum_congr
          intro s
          rw [hΔ1 s, hΔ2 s, CRing.left_distrib, CRing.left_distrib, add4_rearrange]
        rw [hsum]
        let x1 := (regs r a b).coeff d; let x2 := (Δ r).1
        let y1 := (evalStar e (fun s => Mat.truncPolyMat d.val (regs s)) a b).coeff d
        let y2 := NRing.finSum (fun s => (derivPair s e μ).1 * (regs s a b).coeff d +
          (derivPair s e μ).2 * (regs s b a).coeff d)
        let y3 := NRing.finSum (fun s => (derivPair s e μ).1 * (Δ s).1 +
          (derivPair s e μ).2 * (Δ s).2)
        change (x1 + x2) + (y1 + (y2 + y3)) = (x1 + (y1 + y2)) + (x2 + y3)
        calc
          (x1 + x2) + (y1 + (y2 + y3)) = (x1 + x2) + ((y1 + y2) + y3) := by rw [← CRing.add_assoc y1 y2 y3]
          _ = (x1 + (y1 + y2)) + (x2 + y3) := add4_rearrange x1 x2 (y1 + y2) y3
      · rw [hΔ2 r, evalStar_offdiag_linear hd e regs' μ hdiag' (Ne.symm hab),
          evalStar_offdiag_linear hd e regs μ hdiag (Ne.symm hab), htrunc_eq]
        have hsum :
            NRing.finSum (fun s => (derivPair s e μ).1 * (regs' s b a).coeff d +
                (derivPair s e μ).2 * (regs' s a b).coeff d) =
              NRing.finSum (fun s => (derivPair s e μ).1 * (regs s b a).coeff d +
                (derivPair s e μ).2 * (regs s a b).coeff d) +
              NRing.finSum (fun s => (derivPair s e μ).1 * (Δ s).2 +
                (derivPair s e μ).2 * (Δ s).1) := by
          rw [← NRing.finSum_add]
          apply NRing.finSum_congr
          intro s
          rw [hΔ1 s, hΔ2 s, CRing.left_distrib, CRing.left_distrib, add4_rearrange]
        rw [hsum]
        let x1 := (regs r b a).coeff d; let x2 := (Δ r).2
        let y1 := (evalStar e (fun s => Mat.truncPolyMat d.val (regs s)) b a).coeff d
        let y2 := NRing.finSum (fun s => (derivPair s e μ).1 * (regs s b a).coeff d +
          (derivPair s e μ).2 * (regs s a b).coeff d)
        let y3 := NRing.finSum (fun s => (derivPair s e μ).1 * (Δ s).2 +
          (derivPair s e μ).2 * (Δ s).1)
        change (x1 + x2) + (y1 + (y2 + y3)) = (x1 + (y1 + y2)) + (x2 + y3)
        calc
          (x1 + x2) + (y1 + (y2 + y3)) = (x1 + x2) + ((y1 + y2) + y3) := by rw [← CRing.add_assoc y1 y2 y3]
          _ = (x1 + (y1 + y2)) + (x2 + y3) := add4_rearrange x1 x2 (y1 + y2) y3
    · simp only [upd_ne _ _ hri]; exact hΔ r
  | access idx lam mu =>
    simp only [pairAt, pairAdd, execStarGenInstr, linStarInstr]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
      apply Prod.ext
      · rw [hΔ1 r]
        let x1 := (regs r a b).coeff d; let x2 := (Δ r).1
        let c1 := (KAlg.act lam (epsJordan K N) a b).coeff d
        let c2 := (KAlg.act mu (matTrans (epsJordan K N)) a b).coeff d
        change ((x1 + x2) + c1) + c2 = ((x1 + c1) + c2) + x2
        calc
          ((x1 + x2) + c1) + c2 = (x1 + (x2 + c1)) + c2 := by rw [CRing.add_assoc x1 x2 c1]
          _ = (x1 + (c1 + x2)) + c2 := by rw [CRing.add_comm x2 c1]
          _ = ((x1 + c1) + x2) + c2 := by rw [← CRing.add_assoc x1 c1 x2]
          _ = (x1 + c1) + (x2 + c2) := CRing.add_assoc (x1 + c1) x2 c2
          _ = (x1 + c1) + (c2 + x2) := by rw [CRing.add_comm x2 c2]
          _ = ((x1 + c1) + c2) + x2 := (CRing.add_assoc (x1 + c1) c2 x2).symm
      · rw [hΔ2 r]
        let x1 := (regs r b a).coeff d; let x2 := (Δ r).2
        let c1 := (KAlg.act lam (epsJordan K N) b a).coeff d
        let c2 := (KAlg.act mu (matTrans (epsJordan K N)) b a).coeff d
        change ((x1 + x2) + c1) + c2 = ((x1 + c1) + c2) + x2
        calc
          ((x1 + x2) + c1) + c2 = (x1 + (x2 + c1)) + c2 := by rw [CRing.add_assoc x1 x2 c1]
          _ = (x1 + (c1 + x2)) + c2 := by rw [CRing.add_comm x2 c1]
          _ = ((x1 + c1) + x2) + c2 := by rw [← CRing.add_assoc x1 c1 x2]
          _ = (x1 + c1) + (x2 + c2) := CRing.add_assoc (x1 + c1) x2 c2
          _ = (x1 + c1) + (c2 + x2) := by rw [CRing.add_comm x2 c2]
          _ = ((x1 + c1) + c2) + x2 := (CRing.add_assoc (x1 + c1) c2 x2).symm
    · simp only [upd_ne _ _ hri]; exact hΔ r

theorem execStarGenProg_offdiag_shift {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    (prog : List (StarGenInstr K m))
    {regs regs' : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)} {μ : Fin m → K}
    (hdiag : ∀ r, HasScalarConstDiag (regs r) (μ r))
    (hag : ∀ r i j (k : Fin (N + 1)), k.val < d.val → (regs r i j).coeff k = (regs' r i j).coeff k)
    {a b : Fin (N + 1)} (hab : a ≠ b) {Δ : Fin m → K × K}
    (hΔ : ∀ r, pairAt regs' a b d r = pairAdd (pairAt regs a b d r) (Δ r)) :
    ∀ r, pairAt (execStarGenProg prog (epsJordan K N) regs') a b d r =
      pairAdd (pairAt (execStarGenProg prog (epsJordan K N) regs) a b d r)
        (linStarExec prog μ Δ r) := by
  induction prog generalizing regs regs' μ Δ with
  | nil => exact hΔ
  | cons ins rest ih =>
    exact ih
      (execStarGenInstr_hasScalarConstDiag ins hdiag)
      (execStarGenInstr_agree_lt d.val ins hag)
      (execStarGenInstr_offdiag_shift hd ins hdiag hag hab hΔ)

-- =========================================================================
-- 5. Inductive Construction of `GoodStarUpTo` under Wrapped Schedule `wrapCut t`
-- =========================================================================

def GoodStarUpTo {m N : Nat} (prog : List (StarGenInstr K m)) (cutFn : Nat → Nat)
    (d : Nat) (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)) : Prop :=
  (∀ r, HasScalarConstDiag (R0 r) 0) ∧
  (∀ p1 p2, p1 ++ p2 = prog →
    ∀ r, InSymCut (cutFn (starGenAccessCount p1))
      (Mat.truncPolyMat d (execStarGenProg p1 (epsJordan K N) R0 r)))

def pullZStar {m N : Nat} (p : List (StarGenInstr K m))
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (a b : Fin (N + 1)) (d : Fin (N + 1)) : Fin m → K × K :=
  linStarExecInv p (fun _ => 0) (pairAt (execStarGenProg p (epsJordan K N) R0) a b d)

def accessOkStar {m N : Nat} (a b : Fin (N + 1)) (d : Nat) : StarGenInstr K m → Prop
  | StarGenInstr.shear _ _ _ => True
  | StarGenInstr.access _ _ _ => 2 ≤ d ∨ a.val + 1 < b.val

theorem pullZStar_step_const {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    {prog p1 p2 : List (StarGenInstr K m)} {ins : StarGenInstr K m}
    (hsplit : p1 ++ (ins :: p2) = prog)
    {cutFn : Nat → Nat} {R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)}
    (hgood : GoodStarUpTo prog cutFn d.val R0)
    {a b : Fin (N + 1)} (hab_lt : a.val < b.val)
    (hcross : a.val ≤ cutFn (starGenAccessCount p1) ∧ cutFn (starGenAccessCount p1) < b.val)
    (hacc : accessOkStar a b d.val ins) :
    pullZStar (p1 ++ [ins]) R0 a b d = pullZStar p1 R0 a b d := by
  have hab : a ≠ b := fun h => by subst h; omega
  rcases hgood with ⟨hd0, hcut⟩
  let st := execStarGenProg p1 (epsJordan K N) R0
  let μ := diagExecStar p1 (fun _ => 0)
  have hdst : ∀ r, HasScalarConstDiag (st r) (μ r) := execStarGenProg_hasScalarConstDiag p1 hd0
  have hst_cut : ∀ r, InSymCut (cutFn (starGenAccessCount p1)) (Mat.truncPolyMat d.val (st r)) :=
    hcut p1 (ins :: p2) hsplit
  have hstep :
      pairAt (execStarGenInstr ins (epsJordan K N) st) a b d =
        linStarInstr ins μ (pairAt st a b d) := by
    funext r
    cases ins with
    | shear idx e _ =>
      simp only [pairAt, execStarGenInstr, linStarInstr, transv2]
      by_cases hri : r = idx
      · subst hri
        simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff]
        apply Prod.ext
        · rw [evalStar_offdiag_linear hd e st μ hdst hab]
          have h0 : (evalStar e (fun s => Mat.truncPolyMat d.val (st s)) a b).coeff d = 0 :=
            evalStar_inSymCut (cutFn (starGenAccessCount p1)) e _ hst_cut a b d (Or.inl hcross)
          rw [h0, CRing.zero_add]
        · rw [evalStar_offdiag_linear hd e st μ hdst (Ne.symm hab)]
          have h0 : (evalStar e (fun s => Mat.truncPolyMat d.val (st s)) b a).coeff d = 0 :=
            evalStar_inSymCut (cutFn (starGenAccessCount p1)) e _ hst_cut b a d (Or.inr hcross)
          rw [h0, CRing.zero_add]
      · simp only [upd_ne _ _ hri]; rfl
    | access idx lam mu =>
      simp only [pairAt, execStarGenInstr, linStarInstr]
      by_cases hri : r = idx
      · subst hri
        simp only [upd_same, Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff,
          matTrans, epsJordan]
        have h1 : ¬ (b.val = a.val + 1 ∧ d.val = 1) := by rcases hacc with h | h <;> omega
        have h2 : ¬ (a.val = b.val + 1 ∧ d.val = 1) := by omega
        apply Prod.ext <;> simp [h1, h2, NRing.mul_zero, NRing.add_zero]
      · simp only [upd_ne _ _ hri]
  unfold pullZStar
  rw [execStarGenProg_append, linStarExecInv_append]
  have h1 : execStarGenProg [ins] (epsJordan K N) st = execStarGenInstr ins (epsJordan K N) st := rfl
  rw [h1, hstep]
  have h2 : linStarExecInv [ins] μ (linStarInstr ins μ (pairAt st a b d)) = pairAt st a b d := by
    simp only [linStarExecInv, linStarInstr_inv_left]
  rw [h2]

theorem pullZStar_slice_const {m N : Nat} {d : Fin (N + 1)} (hd : 1 ≤ d.val)
    {prog p1 mid p2 : List (StarGenInstr K m)}
    (hsplit : (p1 ++ mid) ++ p2 = prog)
    {cutFn : Nat → Nat} {R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)}
    (hgood : GoodStarUpTo prog cutFn d.val R0)
    {a b : Fin (N + 1)} (hab_lt : a.val < b.val)
    (hcross : ∀ q1 ins q2, q1 ++ (ins :: q2) = mid →
      a.val ≤ cutFn (starGenAccessCount (p1 ++ q1)) ∧
      cutFn (starGenAccessCount (p1 ++ q1)) < b.val)
    (hacc : d.val = 1 → b.val = a.val + 1 → starGenAccessCount mid = 0) :
    pullZStar (p1 ++ mid) R0 a b d = pullZStar p1 R0 a b d := by
  induction mid generalizing p1 with
  | nil => simp
  | cons ins rest ih =>
    have hsplit1 : p1 ++ (ins :: (rest ++ p2)) = prog := by simpa [List.append_assoc] using hsplit
    have hcr0 := hcross [] ins rest rfl
    simp only [List.append_nil] at hcr0
    have hacc_ins : accessOkStar a b d.val ins := by
      cases ins with
      | shear _ _ _ => trivial
      | access _ _ _ =>
        by_cases hd1 : d.val = 1
        · by_cases hb1 : b.val = a.val + 1
          · have hz := hacc hd1 hb1; simp [starGenAccessCount] at hz
          · right; omega
        · left; omega
    have hstep := pullZStar_step_const hd hsplit1 hgood hab_lt hcr0 hacc_ins
    have hsplit2 : ((p1 ++ [ins]) ++ rest) ++ p2 = prog := by simpa [List.append_assoc] using hsplit
    have hcross2 : ∀ q1 ins' q2, q1 ++ (ins' :: q2) = rest →
        a.val ≤ cutFn (starGenAccessCount ((p1 ++ [ins]) ++ q1)) ∧
        cutFn (starGenAccessCount ((p1 ++ [ins]) ++ q1)) < b.val := by
      intro q1 ins' q2 hq
      have hq' : (ins :: q1) ++ (ins' :: q2) = ins :: rest := by simp [hq]
      simpa [List.append_assoc] using hcross (ins :: q1) ins' q2 hq'
    have hacc2 : d.val = 1 → b.val = a.val + 1 → starGenAccessCount rest = 0 := by
      intro hd1 hb1
      have hz := hacc hd1 hb1
      cases ins with
      | shear _ _ _ => simpa [starGenAccessCount] using hz
      | access _ _ _ => simp [starGenAccessCount] at hz
    have hrest := ih hsplit2 hcross2 hacc2
    simpa [List.append_assoc, hstep] using hrest

/-- Add a paired off-diagonal degree-`d` perturbation (`a < b` gets `.1`, `b > a` gets `.2`). -/
def addOffdiagDeg {m N : Nat} (d : Nat) (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (delta : Fin (N + 1) → Fin (N + 1) → Fin m → K × K) :
    Fin m → Mat (TruncPoly K (N + 1)) (N + 1) :=
  fun r i j => ⟨fun e =>
    if e.val = d then
      if i.val < j.val then (R0 r i j).coeff e + (delta i j r).1
      else if j.val < i.val then (R0 r i j).coeff e + (delta j i r).2
      else (R0 r i j).coeff e
    else (R0 r i j).coeff e⟩

theorem addOffdiagDeg_hasScalarConstDiag {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (delta : Fin (N + 1) → Fin (N + 1) → Fin m → K × K)
    (hdiag : ∀ r, HasScalarConstDiag (R0 r) 0) :
    ∀ r, HasScalarConstDiag (addOffdiagDeg d R0 delta r) 0 := by
  intro r i j
  dsimp only [addOffdiagDeg]
  have hne : ¬ ((0 : Nat) = d) := by omega
  simp only [hne, ↓reduceIte]
  exact hdiag r i j

theorem addOffdiagDeg_agree_lt {m N : Nat} (d : Nat)
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (delta : Fin (N + 1) → Fin (N + 1) → Fin m → K × K) :
    ∀ r i j (e : Fin (N + 1)), e.val < d →
      (R0 r i j).coeff e = (addOffdiagDeg d R0 delta r i j).coeff e := by
  intro r i j e he
  dsimp only [addOffdiagDeg]
  have hne : e.val ≠ d := by omega
  simp [hne]

theorem addOffdiagDeg_pairAt {m N : Nat} {d : Fin (N + 1)}
    (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (delta : Fin (N + 1) → Fin (N + 1) → Fin m → K × K)
    {a b : Fin (N + 1)} (hab : a.val < b.val) :
    ∀ r, pairAt (addOffdiagDeg d.val R0 delta) a b d r =
      pairAdd (pairAt R0 a b d r) (delta a b r) := by
  intro r
  have hnot : ¬ (b.val < a.val) := by omega
  apply Prod.ext
  · simp [pairAt, pairAdd, addOffdiagDeg, hab]
  · simp [pairAt, pairAdd, addOffdiagDeg, hab, hnot]

theorem goodStarUpTo_one_zero {m N : Nat} (prog : List (StarGenInstr K m)) (cutFn : Nat → Nat) :
    GoodStarUpTo prog cutFn 1 (fun _ => (0 : Mat (TruncPoly K (N + 1)) (N + 1))) := by
  refine ⟨fun _ => hasScalarConstDiag_zero, ?_⟩
  intro p1 p2 _ r i j d hcr
  by_cases hd0 : d.val = 0
  · rw [Mat.truncPolyMat_lt 1 _ i j (by omega)]
    have hdiag := execStarGenProg_hasScalarConstDiag p1 (fun _ => hasScalarConstDiag_zero) r i j
    have hdeq : d = ⟨0, Nat.zero_lt_succ N⟩ := Fin.ext hd0
    rw [hdeq, hdiag]
    have hne : i ≠ j := by rintro rfl; omega
    simp [hne]
  · exact Mat.truncPolyMat_ge 1 _ i j (by omega)

theorem step_star {m N : Nat} (prog : List (StarGenInstr K m))
    {d : Nat} (hd1 : 1 ≤ d) (hdN : d ≤ N)
    (hrestore : ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
      (∀ r, HasScalarConstDiag (R0 r) 0) →
      ∀ r (a b : Fin (N + 1)),
        (execStarGenProg prog (epsJordan K N) R0 r a b).coeff ⟨d, by omega⟩ =
          (R0 r a b).coeff ⟨d, by omega⟩)
    {R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1)}
    (hgood : GoodStarUpTo prog (Barrier.wrapCut (starGenAccessCount prog)) d R0)
    (hzero_ge : ∀ r (a b : Fin (N + 1)) (e : Fin (N + 1)), d ≤ e.val → (R0 r a b).coeff e = 0) :
    ∃ R1 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
      GoodStarUpTo prog (Barrier.wrapCut (starGenAccessCount prog)) (d + 1) R1 ∧
      (∀ r (a b : Fin (N + 1)) (e : Fin (N + 1)), d + 1 ≤ e.val → (R1 r a b).coeff e = 0) := by
  let t := starGenAccessCount prog
  let cutFn := Barrier.wrapCut t
  let dFin : Fin (N + 1) := ⟨d, by omega⟩
  rcases hgood with ⟨hd0, hcut0⟩
  have hgood_full : GoodStarUpTo prog cutFn d R0 := ⟨hd0, hcut0⟩
  have hzero_d : ∀ r (a b : Fin (N + 1)), (R0 r a b).coeff dFin = 0 :=
    fun r a b => hzero_ge r a b dFin (Nat.le_refl d)
  let delta : Fin (N + 1) → Fin (N + 1) → Fin m → K × K := fun a b r =>
    if 1 ≤ a.val ∧ a.val < b.val ∧ a.val < t then
      let z := pullZStar (splitAtStarAccess a.val prog).1 R0 a b dFin r
      (-z.1, -z.2)
    else (0, 0)
  let R1 := addOffdiagDeg d R0 delta
  have hd1' : ∀ r, HasScalarConstDiag (R1 r) 0 := addOffdiagDeg_hasScalarConstDiag hd1 R0 delta hd0
  have hag : ∀ r i j (e : Fin (N + 1)), e.val < d → (R0 r i j).coeff e = (R1 r i j).coeff e :=
    addOffdiagDeg_agree_lt d R0 delta
  -- Key helper: for any p1 ++ p2 = prog and ANY ordered pair a < b crossing cutFn(p1),
  -- pairAt (execStarGenProg p1 X R1) a b dFin = fun _ => (0, 0)!
  have hpair_zero : ∀ p1 p2, p1 ++ p2 = prog →
      ∀ (a b : Fin (N + 1)), a.val < b.val →
        a.val ≤ cutFn (starGenAccessCount p1) → cutFn (starGenAccessCount p1) < b.val →
        ∀ r, pairAt (execStarGenProg p1 (epsJordan K N) R1) a b dFin r = (0, 0) := by
    intro p1 p2 hsplit a b hab_lt ha hb r
    have hab : a ≠ b := fun h => by subst h; omega
    have hk_le : starGenAccessCount p1 ≤ t := by
      have := starGenAccessCount_append p1 p2; rw [hsplit] at this; omega
    have hshift := execStarGenProg_offdiag_shift (d := dFin) hd1 p1 hd0 hag hab
      (addOffdiagDeg_pairAt (d := dFin) R0 delta hab_lt) r
    rw [hshift]
    have hpull :
        pairAt (execStarGenProg p1 (epsJordan K N) R0) a b dFin r =
          linStarExec p1 (fun _ => 0) (pullZStar p1 R0 a b dFin) r := by
      have := congrFun (linStarExec_inv_right p1 (fun _ => 0)
        (pairAt (execStarGenProg p1 (epsJordan K N) R0) a b dFin)) r
      exact this.symm
    rw [hpull]
    rw [← congrFun (linStarExec_add p1 (fun _ => 0) (pullZStar p1 R0 a b dFin) (delta a b)) r]
    suffices hz : (fun s => pairAdd (pullZStar p1 R0 a b dFin s) (delta a b s)) = (fun _ => (0, 0)) by
      rw [hz, linStarExec_zero]
    by_cases ha0 : a.val = 0
    · have hdelta0 : delta a b = (fun _ => (0, 0)) := by funext s; simp [delta, ha0]
      rw [hdelta0]
      funext s
      have hpa : pairAdd (pullZStar p1 R0 a b dFin s) (0, 0) = pullZStar p1 R0 a b dFin s := by
        apply Prod.ext <;> simp [pairAdd]
      rw [hpa]
      by_cases hk_lt : starGenAccessCount p1 < t
      · have hcp1 : cutFn (starGenAccessCount p1) = starGenAccessCount p1 := by
          simp [cutFn, Barrier.wrapCut, hk_lt]
        rw [hcp1] at hb
        have hconst := pullZStar_slice_const (d := dFin) hd1
          (p1 := []) (mid := p1) (p2 := p2) (by simpa using hsplit) hgood_full hab_lt
          (by
            intro q1 ins q2 hq
            have hq_le : starGenAccessCount q1 ≤ starGenAccessCount p1 := by
              have h1 := starGenAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
            have hq_lt : starGenAccessCount q1 < t := by omega
            have hcw : cutFn (starGenAccessCount ([] ++ q1)) = starGenAccessCount q1 := by
              simp [cutFn, Barrier.wrapCut, hq_lt]
            rw [hcw]; omega)
          (by intro _ hb1; omega)
        simp only [List.nil_append] at hconst
        rw [hconst]
        apply Prod.ext
        · exact hzero_d s a b
        · exact hzero_d s b a
      · have hkt : starGenAccessCount p1 = t := by omega
        have hp2_acc : starGenAccessCount p2 = 0 := by
          have h1 := starGenAccessCount_append p1 p2; rw [hsplit] at h1; omega
        have hconst := pullZStar_slice_const (d := dFin) hd1
          (p1 := p1) (mid := p2) (p2 := []) (by simpa using hsplit) hgood_full hab_lt
          (by
            intro q1 ins q2 hq
            have hq1_acc : starGenAccessCount q1 = 0 := by
              have h1 := starGenAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
            have htot : starGenAccessCount (p1 ++ q1) = t := by
              rw [starGenAccessCount_append, hkt, hq1_acc, Nat.add_zero]
            have hcw : cutFn (starGenAccessCount (p1 ++ q1)) = 0 := by
              simp [cutFn, Barrier.wrapCut, htot]
            rw [hcw]; omega)
          (by intro _ _; exact hp2_acc)
        rw [hsplit] at hconst
        rw [← hconst]
        have hrest_eq :
            pairAt (execStarGenProg prog (epsJordan K N) R0) a b dFin = (fun _ => (0, 0)) := by
          funext r'
          apply Prod.ext
          · simp only [pairAt]; rw [hrestore R0 hd0 r' a b, hzero_d r' a b]
          · simp only [pairAt]; rw [hrestore R0 hd0 r' b a, hzero_d r' b a]
        unfold pullZStar
        rw [hrest_eq, linStarExecInv_zero]
    · have ha1 : 1 ≤ a.val := by omega
      have hk_lt : starGenAccessCount p1 < t := by
        by_cases hlt_t : starGenAccessCount p1 < t
        · exact hlt_t
        · have hcw : cutFn (starGenAccessCount p1) = 0 := by
            simp [cutFn, Barrier.wrapCut, hlt_t]
          rw [hcw] at ha; omega
      have hcp1 : cutFn (starGenAccessCount p1) = starGenAccessCount p1 := by
        simp [cutFn, Barrier.wrapCut, hk_lt]
      rw [hcp1] at ha hb
      have ha_lt_t : a.val < t := by omega
      rcases splitAtStarAccess_prefix_of_ge a.val hsplit ha with ⟨mid, hmid⟩
      have hstart_acc : starGenAccessCount (splitAtStarAccess a.val prog).1 = a.val :=
        splitAtStarAccess_count a.val prog (by omega)
      have hconst := pullZStar_slice_const (d := dFin) hd1
        (p1 := (splitAtStarAccess a.val prog).1) (mid := mid) (p2 := p2)
        (by rw [hmid, hsplit]) hgood_full hab_lt
        (by
          intro q1 ins q2 hq
          have hq1_le : starGenAccessCount q1 ≤ starGenAccessCount mid := by
            have h1 := starGenAccessCount_append q1 (ins :: q2); rw [hq] at h1; omega
          have hmid_acc : a.val + starGenAccessCount mid = starGenAccessCount p1 := by
            have h1 := starGenAccessCount_append (splitAtStarAccess a.val prog).1 mid
            rw [hmid, hstart_acc] at h1; omega
          have htot : starGenAccessCount ((splitAtStarAccess a.val prog).1 ++ q1) =
              a.val + starGenAccessCount q1 := by
            rw [starGenAccessCount_append, hstart_acc]
          have hlt_t : a.val + starGenAccessCount q1 < t := by omega
          have hcw : cutFn (starGenAccessCount ((splitAtStarAccess a.val prog).1 ++ q1)) =
              a.val + starGenAccessCount q1 := by
            simp [cutFn, Barrier.wrapCut, htot, hlt_t]
          rw [hcw]; omega)
        (by
          intro _ hb1
          have h1 := starGenAccessCount_append (splitAtStarAccess a.val prog).1 mid
          rw [hmid, hstart_acc] at h1; omega)
      rw [hmid] at hconst
      funext s
      have hcond : 1 ≤ a.val ∧ a.val < b.val ∧ a.val < t := ⟨ha1, hab_lt, ha_lt_t⟩
      have hdel : delta a b s =
          (-(pullZStar (splitAtStarAccess a.val prog).1 R0 a b dFin s).1,
           -(pullZStar (splitAtStarAccess a.val prog).1 R0 a b dFin s).2) := by
        simp only [delta, hcond, and_self, ↓reduceIte]
      rw [hdel, hconst]
      apply Prod.ext
      · simp only [pairAdd, CRing.add_neg]
      · simp only [pairAdd, CRing.add_neg]
  refine ⟨R1, ⟨hd1', ?_⟩, ?_⟩
  · intro p1 p2 hsplit r i j e hcr
    by_cases hge : d + 1 ≤ e.val
    · exact Mat.truncPolyMat_ge (d + 1) _ i j hge
    · rw [Mat.truncPolyMat_lt (d + 1) _ i j (by omega)]
      by_cases hlt : e.val < d
      · rw [← execStarGenProg_agree_lt d p1 hag r i j e hlt]
        have hprev := hcut0 p1 p2 hsplit r i j e hcr
        rw [Mat.truncPolyMat_lt d _ i j hlt] at hprev
        exact hprev
      · have he_eq : e = dFin := Fin.ext (by dsimp [dFin]; omega)
        subst he_eq
        rcases hcr with ⟨hi, hj⟩ | ⟨hj, hi⟩
        · exact congrArg Prod.fst (hpair_zero p1 p2 hsplit i j (by omega) hi hj r)
        · exact congrArg Prod.snd (hpair_zero p1 p2 hsplit j i (by omega) hj hi r)
  · intro r a b e hge
    dsimp only [R1, addOffdiagDeg]
    have hne : e.val ≠ d := by omega
    simp only [hne, ↓reduceIte]
    exact hzero_ge r a b e (by omega)

theorem exists_good_star {m N : Nat} (prog : List (StarGenInstr K m)) (dMax : Nat)
    (hd1 : 1 ≤ dMax) (hdMax : dMax ≤ N + 1)
    (hrestore : ∀ d, 1 ≤ d → d < dMax →
      ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
        (∀ r, HasScalarConstDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)) (hdlt : d < N + 1),
          (execStarGenProg prog (epsJordan K N) R0 r a b).coeff ⟨d, hdlt⟩ =
            (R0 r a b).coeff ⟨d, hdlt⟩) :
    ∃ R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
      GoodStarUpTo prog (Barrier.wrapCut (starGenAccessCount prog)) dMax R0 ∧
      (∀ r (a b : Fin (N + 1)) (e : Fin (N + 1)), dMax ≤ e.val → (R0 r a b).coeff e = 0) := by
  induction dMax with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      refine ⟨fun _ => 0, goodStarUpTo_one_zero prog _, ?_⟩
      intro _ _ _ _ _; rfl
    | succ k' =>
      have hk1 : 1 ≤ k' + 1 := by omega
      rcases ih hk1 (by omega) (fun d hd1' hdlt => hrestore d hd1' (by omega)) with ⟨R0, hgood, hzero⟩
      exact step_star prog hk1 (by omega)
        (fun R0 hd r a b => hrestore (k' + 1) hk1 (by omega) R0 hd r a b (by omega))
        hgood hzero

-- =========================================================================
-- 6. THEOREM C1 (Passive) & THEOREM C2 (Non-Passive Pure Power)
-- =========================================================================

theorem execStarPassProg_corner_preserved {m N : Nat} (hN2 : 2 ≤ N)
    (prog : List (StarPassInstr K m)) (cutFn : Nat → Nat) (k0 : Nat)
    (hcut_lt : ∀ k, k0 ≤ k → k ≤ k0 + starGenAccessCount (starPassWorkProg prog) → cutFn k < N)
    (Rcur : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
    (Ocur : Mat (TruncPoly K (N + 1)) (N + 1))
    (hstep_cut : ∀ p1 p2, p1 ++ p2 = starPassWorkProg prog →
      ∀ r, InSymCut (cutFn (k0 + starGenAccessCount p1))
        (execStarGenProg p1 (epsJordan K N) Rcur r)) :
    ((execStarPassProg prog (epsJordan K N) Rcur Ocur).2
        ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩).coeff ⟨N, Nat.lt_succ_self N⟩ =
      (Ocur ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩).coeff ⟨N, Nat.lt_succ_self N⟩ := by
  induction prog generalizing k0 Rcur Ocur with
  | nil => rfl
  | cons ins rest ih =>
    cases ins with
    | shear i e h =>
      simp only [execStarPassProg, execStarPassInstr]
      apply ih k0
      · intro k hk1 hk2
        exact hcut_lt k hk1 (by simpa [starPassWorkProg, starGenAccessCount] using hk2)
      · intro p1 p2 hsp r
        have hsp' : (StarGenInstr.shear i e h :: p1) ++ p2 =
            starPassWorkProg (StarPassInstr.shear i e h :: rest) := by
          simp [starPassWorkProg, hsp]
        simpa [starGenAccessCount, execStarGenProg, execStarGenInstr] using
          hstep_cut (StarGenInstr.shear i e h :: p1) p2 hsp' r
    | accessWork i lam mu =>
      simp only [execStarPassProg, execStarPassInstr]
      apply ih (k0 + 1)
      · intro k hk1 hk2
        exact hcut_lt k (by omega)
          (by simp [starPassWorkProg, starGenAccessCount] at hk2 ⊢; omega)
      · intro p1 p2 hsp r
        have hsp' : (StarGenInstr.access i lam mu :: p1) ++ p2 =
            starPassWorkProg (StarPassInstr.accessWork i lam mu :: rest) := by
          simp [starPassWorkProg, hsp]
        have hgot := hstep_cut (StarGenInstr.access i lam mu :: p1) p2 hsp' r
        have hacc_eq : k0 + starGenAccessCount (StarGenInstr.access i lam mu :: p1) =
            (k0 + 1) + starGenAccessCount p1 := by
          simp [starGenAccessCount]; omega
        rw [hacc_eq] at hgot
        exact hgot
    | accessOut lam mu =>
      simp only [execStarPassProg, execStarPassInstr]
      rw [ih k0 hcut_lt Rcur _ hstep_cut]
      simp only [Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff, matTrans, epsJordan]
      have hN1 : N ≠ 1 := by omega
      simp [hN1, NRing.mul_zero, NRing.add_zero]
    | output e =>
      simp only [execStarPassProg, execStarPassInstr]
      rw [ih k0 hcut_lt Rcur _ hstep_cut]
      simp only [Mat.add_apply, TruncPoly.add_coeff]
      have hcur_cut : ∀ r, InSymCut (cutFn k0) (Rcur r) := by
        intro r
        have h0 := hstep_cut [] (starPassWorkProg rest) rfl r
        simpa [starGenAccessCount, execStarGenProg] using h0
      have hc_lt : cutFn k0 < N := hcut_lt k0 (Nat.le_refl k0) (Nat.le_add_right _ _)
      have he0 :
          (evalStar e Rcur ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩).coeff
              ⟨N, Nat.lt_succ_self N⟩ = 0 :=
        evalStar_inSymCut (cutFn k0) e Rcur hcur_cut
          ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ ⟨N, Nat.lt_succ_self N⟩
          (Or.inl ⟨Nat.zero_le _, hc_lt⟩)
      rw [he0, NRing.add_zero]

/-- **THEOREM C1 (Unconditional Passive `*-Algebra` + `diag` + Hadamard Barrier).**
    Over ANY commutative unital ring `K`, ANY clean passive `{+, *, R^T, diag, Hadamard}`
    register program (even with `R_i += λ•X + μ•X^T` accesses!) with `t` accesses computing
    `O ← O + f(X)` over `Mat (TruncPoly K (N + 1)) (N + 1)` satisfies `KAlg.coeff f N = 0`
    for EVERY `N ≥ max(2, t)`! -/
theorem star_passive_barrier {m N : Nat} (prog : List (StarPassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : starPassAccessCount prog ≤ N)
    (hclean : ∀ (R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1))
      (O0 : Mat (TruncPoly K (N + 1)) (N + 1)),
      (execStarPassProg prog (epsJordan K N) R0 O0).1 = R0 ∧
      (execStarPassProg prog (epsJordan K N) R0 O0).2 =
        O0 + KAlg.evalUnivar f (epsJordan K N)) :
    KAlg.coeff f N = 0 := by
  let wprog := starPassWorkProg prog
  have htw : starGenAccessCount wprog ≤ N :=
    Nat.le_trans (starPassWorkProg_accessCount_le prog) hNt
  have hrest_work : ∀ d, 1 ≤ d → d < N + 1 →
      ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
        (∀ r, HasScalarConstDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)) (hdlt : d < N + 1),
          (execStarGenProg wprog (epsJordan K N) R0 r a b).coeff ⟨d, hdlt⟩ =
            (R0 r a b).coeff ⟨d, hdlt⟩ := by
    intro _ _ _ R0 _ r a b hdlt
    have h1 := (hclean R0 0).1
    rw [execStarPassProg_work] at h1
    exact congrArg (fun p => p.coeff ⟨_, hdlt⟩) (congrFun (congrFun (congrFun h1 r) a) b)
  rcases exists_good_star wprog (N + 1) (by omega) (Nat.le_refl _) hrest_work with ⟨R0, hgood, _⟩
  rcases hgood with ⟨_, hcut⟩
  have hstep_cut : ∀ p1 p2, p1 ++ p2 = wprog →
      ∀ r, InSymCut (Barrier.wrapCut (starGenAccessCount wprog) (0 + starGenAccessCount p1))
        (execStarGenProg p1 (epsJordan K N) R0 r) := by
    intro p1 p2 hsp r a b d hcr
    simp only [Nat.zero_add] at hcr
    have h0 := hcut p1 p2 hsp r a b d hcr
    rw [Mat.truncPolyMat_lt (N + 1) _ a b d.isLt] at h0
    exact h0
  have hcut_lt : ∀ k, 0 ≤ k → k ≤ 0 + starGenAccessCount wprog →
      Barrier.wrapCut (starGenAccessCount wprog) k < N := by
    intro k _ _
    unfold Barrier.wrapCut
    split <;> omega
  have hcorner := execStarPassProg_corner_preserved hN2 prog
    (Barrier.wrapCut (starGenAccessCount wprog)) 0 hcut_lt R0 0 hstep_cut
  have hout := (hclean R0 0).2
  have hout_c := congrArg (fun p => p.coeff ⟨N, Nat.lt_succ_self N⟩)
    (congrFun (congrFun hout ⟨0, Nat.zero_lt_succ N⟩) ⟨N, Nat.lt_succ_self N⟩)
  rw [hcorner] at hout_c
  simp only [Mat.zero_apply, TruncPoly.zero_coeff, Mat.add_apply,
    CRing.zero_add, epsJordan_evalUnivar_corner] at hout_c
  exact hout_c.symm

/-- Universal Corollary of Theorem C1: holds for any clean passive `{+, *, R^T, diag, Hadamard}`
    program valid across all matrix algebras `Mat S (N + 1)` over commutative `K`-algebras `S`. -/
theorem star_passive_barrier_universal {m N : Nat} (prog : List (StarPassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : starPassAccessCount prog ≤ N)
    (hclean : ∀ (S : Type u) [CRing S] [KAlg K S] [KAlg K (Mat S (N + 1))]
      (X : Mat S (N + 1)) (R0 : Fin m → Mat S (N + 1)) (O0 : Mat S (N + 1)),
      (execStarPassProg prog X R0 O0).1 = R0 ∧
      (execStarPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar f X) :
    KAlg.coeff f N = 0 :=
  star_passive_barrier prog f hN2 hNt
    (fun R0 O0 => hclean (TruncPoly K (N + 1)) (epsJordan K N) R0 O0)

/-- **THEOREM C2 (Unconditional NON-PASSIVE Pure-Power `*-Algebra` + `diag` + Hadamard Barrier).**
    EVEN DROPPING PASSIVITY, any clean general `{+, *, R^T, diag, Hadamard}` program with `t`
    accesses computing `O ← O + c0 • 1 + c • X^N` satisfies `c = 0` for EVERY `N ≥ max(2, t)`! -/
theorem star_nonpassive_pure_power_barrier {m N : Nat} (prog : List (StarGenInstr K m))
    (outIdx : Fin m) (c0 c : K)
    (hN2 : 2 ≤ N) (hNt : starGenAccessCount prog ≤ N)
    (hclean : ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
      (∀ r, r ≠ outIdx → execStarGenProg prog (epsJordan K N) R0 r = R0 r) ∧
      execStarGenProg prog (epsJordan K N) R0 outIdx =
        R0 outIdx + KAlg.act c0 (1 : Mat (TruncPoly K (N + 1)) (N + 1)) +
          KAlg.act c (NRing.npow (epsJordan K N) N)) :
    c = 0 := by
  have hrest_lt : ∀ d, 1 ≤ d → d < N →
      ∀ R0 : Fin m → Mat (TruncPoly K (N + 1)) (N + 1),
        (∀ r, HasScalarConstDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)) (hdlt : d < N + 1),
          (execStarGenProg prog (epsJordan K N) R0 r a b).coeff ⟨d, hdlt⟩ =
            (R0 r a b).coeff ⟨d, hdlt⟩ := by
    intro d hd1 hdN R0 _ r a b hdlt
    by_cases hr : r = outIdx
    · subst hr
      have hout := congrArg (fun p => p.coeff ⟨d, hdlt⟩) (congrFun (congrFun (hclean R0).2 a) b)
      rw [hout]
      simp only [Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff,
        epsJordan_npow_coeff N N (Nat.le_refl N)]
      have h1_0 : ((1 : Mat (TruncPoly K (N + 1)) (N + 1)) a b).coeff ⟨d, hdlt⟩ = 0 := by
        by_cases hab : a = b
        · subst hab; simp [Mat.one_apply, TruncPoly.one_coeff, show d ≠ 0 by omega]
        · simp [Mat.one_apply, hab]
      have hneN : ¬ (b.val = a.val + N ∧ d = N) := by omega
      rw [h1_0]
      simp [hneN, NRing.mul_zero, NRing.add_zero]
    · exact congrArg (fun p => p.coeff ⟨d, hdlt⟩) (congrFun (congrFun ((hclean R0).1 r hr) a) b)
  rcases exists_good_star prog N (by omega) (by omega) hrest_lt with ⟨R0, hgood, hzero_N⟩
  let a0 : Fin (N + 1) := ⟨0, Nat.zero_lt_succ N⟩
  let bN : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
  let dN : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
  have hconst := pullZStar_slice_const (d := dN) (by dsimp [dN]; omega)
    (p1 := []) (mid := prog) (p2 := []) (by simp) hgood (a := a0) (b := bN) (by simp [a0, bN]; omega)
    (by
      intro q1 ins q2 _
      simp only [List.nil_append, a0, bN]
      unfold Barrier.wrapCut
      split <;> omega)
    (by intro hN1 _; dsimp [dN] at hN1; omega)
  simp only [List.nil_append] at hconst
  have hZ0 : pullZStar ([] : List (StarGenInstr K m)) R0 a0 bN dN = (fun _ => (0, 0)) := by
    funext r
    apply Prod.ext
    · exact hzero_N r a0 bN dN (Nat.le_refl N)
    · exact hzero_N r bN a0 dN (Nat.le_refl N)
  rw [hZ0] at hconst
  have hend0 : (execStarGenProg prog (epsJordan K N) R0 outIdx a0 bN).coeff dN = 0 := by
    have h1 := congrFun (linStarExec_inv_right prog (fun _ => 0)
      (pairAt (execStarGenProg prog (epsJordan K N) R0) a0 bN dN)) outIdx
    change linStarExec prog (fun _ => 0) (pullZStar prog R0 a0 bN dN) outIdx = _ at h1
    rw [hconst, linStarExec_zero] at h1
    exact (congrArg Prod.fst h1).symm
  have hout := congrArg (fun p => p.coeff dN) (congrFun (congrFun (hclean R0).2 a0) bN)
  rw [hend0] at hout
  have hR0_0 : (R0 outIdx a0 bN).coeff dN = 0 := hzero_N outIdx a0 bN dN (Nat.le_refl N)
  have hne0N : a0 ≠ bN := fun h => by
    have hv := congrArg Fin.val h; simp [a0, bN] at hv; omega
  have hpow1 : (NRing.npow (epsJordan K N) N a0 bN).coeff dN = 1 := by
    rw [epsJordan_npow_coeff N N (Nat.le_refl N)]; simp [a0, bN, dN]
  simp only [Mat.add_apply, TruncPoly.add_coeff, Mat.kalgTrunc_smul_coeff, hR0_0,
    Mat.one_apply, hne0N, ↓reduceIte, TruncPoly.zero_coeff, NRing.mul_zero, NRing.add_zero,
    CRing.zero_add, hpow1, NRing.mul_one] at hout
  exact hout.symm

/-- Universal Corollary of Theorem C2: holds for any clean NON-PASSIVE pure-power
    `{+, *, R^T, diag, Hadamard}` program valid across all `Mat S (N + 1)`. -/
theorem star_nonpassive_pure_power_barrier_universal {m N : Nat} (prog : List (StarGenInstr K m))
    (outIdx : Fin m) (c0 c : K)
    (hN2 : 2 ≤ N) (hNt : starGenAccessCount prog ≤ N)
    (hclean : ∀ (S : Type u) [CRing S] [KAlg K S] [KAlg K (Mat S (N + 1))]
      (X : Mat S (N + 1)) (R0 : Fin m → Mat S (N + 1)),
      (∀ r, r ≠ outIdx → execStarGenProg prog X R0 r = R0 r) ∧
      execStarGenProg prog X R0 outIdx =
        R0 outIdx + KAlg.act c0 (1 : Mat S (N + 1)) + KAlg.act c (NRing.npow X N)) :
    c = 0 :=
  star_nonpassive_pure_power_barrier prog outIdx c0 c hN2 hNt
    (fun R0 => hclean (TruncPoly K (N + 1)) (epsJordan K N) R0)

end SymCut

-- =========================================================================
-- 7. Non-Vacuity & Non-Degeneracy Witnesses for Theorem C
-- =========================================================================

section NonVacuityC

/-- Explicit 2x2 integer matrix witnessing genuine non-degeneracy of `R^T`, `diag`, and `∘`. -/
def matW : Mat Int 2 := fun i j =>
  if i.val = 0 ∧ j.val = 0 then 1
  else if i.val = 0 ∧ j.val = 1 then 2
  else 0

theorem nonvac_star_ops_nontrivial :
    matTrans matW ≠ matW ∧ matDiag matW ≠ matW ∧ matHad matW matW ≠ matW * matW := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have h01 := congrFun (congrFun h ⟨0, by omega⟩) ⟨1, by omega⟩
    have hl : matTrans matW ⟨0, by omega⟩ ⟨1, by omega⟩ = 0 := by decide
    have hr : matW ⟨0, by omega⟩ ⟨1, by omega⟩ = 2 := by decide
    rw [hl, hr] at h01; omega
  · intro h
    have h01 := congrFun (congrFun h ⟨0, by omega⟩) ⟨1, by omega⟩
    have hl : matDiag matW ⟨0, by omega⟩ ⟨1, by omega⟩ = 0 := by decide
    have hr : matW ⟨0, by omega⟩ ⟨1, by omega⟩ = 2 := by decide
    rw [hl, hr] at h01; omega
  · intro h
    have h01 := congrFun (congrFun h ⟨0, by omega⟩) ⟨1, by omega⟩
    have hl : matHad matW matW ⟨0, by omega⟩ ⟨1, by omega⟩ = 4 := by decide
    have hr : (matW * matW) ⟨0, by omega⟩ ⟨1, by omega⟩ = 2 := by decide
    rw [hl, hr] at h01; omega

/-- Concrete non-vacuity: NO clean passive `{+, *, R^T, diag, Hadamard}` program over `Int`
    with `≤ 4` accesses can compute `X^4`. -/
theorem nonvac_star_passive_t4_no_x4 {m : Nat} (prog : List (StarPassInstr Int m))
    (ht : starPassAccessCount prog ≤ 4)
    (hclean : ∀ (R0 : Fin m → Mat (TruncPoly Int 5) 5) (O0 : Mat (TruncPoly Int 5) 5),
      (execStarPassProg prog (epsJordan Int 4) R0 O0).1 = R0 ∧
      (execStarPassProg prog (epsJordan Int 4) R0 O0).2 =
        O0 + KAlg.evalUnivar ([0, 0, 0, 0, 1] : List Int) (epsJordan Int 4)) :
    False := by
  have h0 : KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 0 :=
    star_passive_barrier prog [0, 0, 0, 0, 1] (by omega) ht hclean
  have h1 : KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 1 := rfl
  rw [h1] at h0
  omega

/-- Concrete non-vacuity: EVEN DROPPING PASSIVITY, NO clean `{+, *, R^T, diag, Hadamard}`
    program over `Int` with `≤ 4` accesses can compute pure `X^4`. -/
theorem nonvac_star_nonpassive_t4_no_x4 {m : Nat} (prog : List (StarGenInstr Int m))
    (outIdx : Fin m) (ht : starGenAccessCount prog ≤ 4)
    (hclean : ∀ R0 : Fin m → Mat (TruncPoly Int 5) 5,
      (∀ r, r ≠ outIdx → execStarGenProg prog (epsJordan Int 4) R0 r = R0 r) ∧
      execStarGenProg prog (epsJordan Int 4) R0 outIdx =
        R0 outIdx + KAlg.act (0 : Int) (1 : Mat (TruncPoly Int 5) 5) +
          KAlg.act (1 : Int) (NRing.npow (epsJordan Int 4) 4)) :
    False := by
  have h0 : (1 : Int) = 0 :=
    star_nonpassive_pure_power_barrier prog outIdx 0 1 (by omega) ht hclean
  omega

end NonVacuityC

end StarBarrier
end CatalyticN12
