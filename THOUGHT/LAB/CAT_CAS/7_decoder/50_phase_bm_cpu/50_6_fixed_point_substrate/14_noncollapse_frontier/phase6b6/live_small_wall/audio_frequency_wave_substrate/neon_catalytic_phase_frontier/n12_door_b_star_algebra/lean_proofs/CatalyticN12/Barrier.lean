-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.NCProgram

/-!
# Universal Free-Algebra Non-Commutative Catalytic Barrier (`CatalyticN12.Barrier`)

Proves THREE unconditional barrier theorems over ANY commutative unital base ring `K`
(arbitrary characteristic, including `Int`, `Rat`, `F_p`) for arbitrary ungraded,
unbounded-degree, unbounded-register non-commutative register programs over
`K<X, R_1, ..., R_m, O>` (instantiated in the non-commutative matrix algebra `Mat K (N + 1)`):

1. **`passive_nc_barrier`**:
   Any clean passive non-commutative register program with `t` input accesses computing
   `O ← O + f(X)` satisfies `coeff f N = 0` for EVERY `N ≥ 2` with `N ≥ t`.
   In particular, for all `t ≥ 2`, `deg f ≤ t - 1` (sharp, matched by `FiniteDiff.lean`).

2. **`nonpassive_nc_pure_power_barrier`**:
   EVEN WITHOUT PASSIVITY (`O` freely read/written by work registers), any clean
   non-commutative register program with `t` input accesses computing `O ← O + c0 • 1 + c • X^N`
   with `N ≥ 2` and `N ≥ t` satisfies `c = 0`.

3. **`general_nc_unclean_barrier`**:
   EVEN WITHOUT PASSIVITY AND WITHOUT RESTORATION OF WORK REGISTERS, any non-commutative
   register program with `t` input accesses whose designated output register `outIdx` ends
   at `R0 outIdx + f(X)` satisfies `coeff f N = 0` for EVERY `N ≥ t + 1` (so `deg f ≤ t`).
-/

namespace CatalyticN12

universe u

namespace Barrier

variable {K : Type u} [CRing K]

-- =========================================================================
-- 1. Elementary Linear Transvections on `Fin m → K`
-- =========================================================================

def transv {m : Nat} (i : Fin m) (g : Fin m → K) (v : Fin m → K) : Fin m → K :=
  upd v i (v i + NRing.finSum (fun r : Fin m => g r * v r))

def transvInv {m : Nat} (i : Fin m) (g : Fin m → K) (v : Fin m → K) : Fin m → K :=
  upd v i (v i + -(NRing.finSum (fun r : Fin m => g r * v r)))

theorem finSum_upd_zero_at {m : Nat} (i : Fin m) (g v : Fin m → K) (w : K)
    (hgi : g i = 0) :
    NRing.finSum (fun r : Fin m => g r * upd v i w r) =
      NRing.finSum (fun r : Fin m => g r * v r) := by
  apply NRing.finSum_congr
  intro r
  by_cases hri : r = i
  · subst hri
    rw [hgi, NRing.zero_mul, NRing.zero_mul]
  · rw [upd_ne v w hri]

theorem transv_inv_left {m : Nat} (i : Fin m) (g v : Fin m → K) (hgi : g i = 0) :
    transvInv i g (transv i g v) = v := by
  funext j
  unfold transvInv transv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    rw [finSum_upd_zero_at j g v _ hgi, CRing.add_assoc, CRing.add_neg, NRing.add_zero]
  · simp only [upd_ne _ _ hji]

theorem transv_inv_right {m : Nat} (i : Fin m) (g v : Fin m → K) (hgi : g i = 0) :
    transv i g (transvInv i g v) = v := by
  funext j
  unfold transv transvInv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    rw [finSum_upd_zero_at j g v _ hgi, CRing.add_assoc, NRing.neg_add, NRing.add_zero]
  · simp only [upd_ne _ _ hji]

theorem transv_zero {m : Nat} (i : Fin m) (g : Fin m → K) :
    transv i g (fun _ => 0) = (fun _ => 0) := by
  funext j
  unfold transv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same, CRing.zero_add]
    exact NRing.finSum_eq_zero _ (fun r => NRing.mul_zero (g r))
  · simp only [upd_ne _ _ hji]

theorem transv_add {m : Nat} (i : Fin m) (g v w : Fin m → K) :
    transv i g (fun r => v r + w r) = fun r => transv i g v r + transv i g w r := by
  funext j
  unfold transv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hsum :
        NRing.finSum (fun r => g r * (v r + w r)) =
          NRing.finSum (fun r => g r * v r) + NRing.finSum (fun r => g r * w r) := by
      rw [← NRing.finSum_add]
      apply NRing.finSum_congr
      intro r
      exact CRing.left_distrib (g r) (v r) (w r)
    rw [hsum]
    let a := v j; let b := w j
    let c := NRing.finSum (fun r => g r * v r)
    let d := NRing.finSum (fun r => g r * w r)
    change (a + b) + (c + d) = (a + c) + (b + d)
    calc
      (a + b) + (c + d) = ((a + b) + c) + d := (CRing.add_assoc (a + b) c d).symm
      _ = (a + (b + c)) + d := by rw [CRing.add_assoc a b c]
      _ = (a + (c + b)) + d := by rw [CRing.add_comm b c]
      _ = ((a + c) + b) + d := by rw [← CRing.add_assoc a c b]
      _ = (a + c) + (b + d) := CRing.add_assoc (a + c) b d
  · simp only [upd_ne _ _ hji]

theorem transvInv_zero {m : Nat} (i : Fin m) (g : Fin m → K) :
    transvInv i g (fun _ => 0) = (fun _ => 0) := by
  funext j
  unfold transvInv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same, CRing.zero_add]
    rw [NRing.finSum_eq_zero _ (fun r => NRing.mul_zero (g r)), NRing.neg_zero]
  · simp only [upd_ne _ _ hji]

theorem transvInv_add {m : Nat} (i : Fin m) (g v w : Fin m → K) :
    transvInv i g (fun r => v r + w r) = fun r => transvInv i g v r + transvInv i g w r := by
  funext j
  unfold transvInv
  by_cases hji : j = i
  · subst hji
    simp only [upd_same]
    have hsum :
        NRing.finSum (fun r => g r * (v r + w r)) =
          NRing.finSum (fun r => g r * v r) + NRing.finSum (fun r => g r * w r) := by
      rw [← NRing.finSum_add]
      apply NRing.finSum_congr
      intro r
      exact CRing.left_distrib (g r) (v r) (w r)
    rw [hsum, NRing.neg_add_rev]
    let a := v j; let b := w j
    let c := -(NRing.finSum (fun r => g r * v r))
    let d := -(NRing.finSum (fun r => g r * w r))
    change (a + b) + (c + d) = (a + c) + (b + d)
    calc
      (a + b) + (c + d) = ((a + b) + c) + d := (CRing.add_assoc (a + b) c d).symm
      _ = (a + (b + c)) + d := by rw [CRing.add_assoc a b c]
      _ = (a + (c + b)) + d := by rw [CRing.add_comm b c]
      _ = ((a + c) + b) + d := by rw [← CRing.add_assoc a c b]
      _ = (a + c) + (b + d) := CRing.add_assoc (a + c) b d
  · simp only [upd_ne _ _ hji]

-- =========================================================================
-- 2. Diagonal Trace & Linearized Jacobian Evolution along `GenInstr`
-- =========================================================================

def diagStep {m : Nat} (ins : GenInstr K m) (μ : Fin m → K) : Fin m → K :=
  match ins with
  | GenInstr.shear i p _ => upd μ i (μ i + NCPoly.evalPolyScalar p μ)
  | GenInstr.access _ _ => μ

def diagExec {m : Nat} (prog : List (GenInstr K m)) (μ : Fin m → K) : Fin m → K :=
  match prog with
  | [] => μ
  | ins :: rest => diagExec rest (diagStep ins μ)

theorem diagExec_append {m : Nat} (p1 p2 : List (GenInstr K m)) (μ : Fin m → K) :
    diagExec (p1 ++ p2) μ = diagExec p2 (diagExec p1 μ) := by
  induction p1 generalizing μ with
  | nil => rfl
  | cons ins rest ih => exact ih (diagStep ins μ)

def linInstr {m : Nat} (ins : GenInstr K m) (μ v : Fin m → K) : Fin m → K :=
  match ins with
  | GenInstr.shear i p _ => transv i (fun r => NCPoly.derivPoly r p μ) v
  | GenInstr.access _ _ => v

def linInstrInv {m : Nat} (ins : GenInstr K m) (μ v : Fin m → K) : Fin m → K :=
  match ins with
  | GenInstr.shear i p _ => transvInv i (fun r => NCPoly.derivPoly r p μ) v
  | GenInstr.access _ _ => v

theorem linInstr_inv_left {m : Nat} (ins : GenInstr K m) (μ v : Fin m → K) :
    linInstrInv ins μ (linInstr ins μ v) = v := by
  cases ins with
  | shear i p hNoVar =>
    exact transv_inv_left i _ v (NCPoly.derivPoly_noVar i p μ hNoVar)
  | access _ _ => rfl

theorem linInstr_inv_right {m : Nat} (ins : GenInstr K m) (μ v : Fin m → K) :
    linInstr ins μ (linInstrInv ins μ v) = v := by
  cases ins with
  | shear i p hNoVar =>
    exact transv_inv_right i _ v (NCPoly.derivPoly_noVar i p μ hNoVar)
  | access _ _ => rfl

theorem linInstr_zero {m : Nat} (ins : GenInstr K m) (μ : Fin m → K) :
    linInstr ins μ (fun _ => 0) = (fun _ => 0) := by
  cases ins with
  | shear i p _ => exact transv_zero i _
  | access _ _ => rfl

theorem linInstr_add {m : Nat} (ins : GenInstr K m) (μ v w : Fin m → K) :
    linInstr ins μ (fun r => v r + w r) = fun r => linInstr ins μ v r + linInstr ins μ w r := by
  cases ins with
  | shear i p _ => exact transv_add i _ v w
  | access _ _ => rfl

theorem linInstrInv_zero {m : Nat} (ins : GenInstr K m) (μ : Fin m → K) :
    linInstrInv ins μ (fun _ => 0) = (fun _ => 0) := by
  cases ins with
  | shear i p _ => exact transvInv_zero i _
  | access _ _ => rfl

theorem linInstrInv_add {m : Nat} (ins : GenInstr K m) (μ v w : Fin m → K) :
    linInstrInv ins μ (fun r => v r + w r) =
      fun r => linInstrInv ins μ v r + linInstrInv ins μ w r := by
  cases ins with
  | shear i p _ => exact transvInv_add i _ v w
  | access _ _ => rfl

def linExec {m : Nat} (prog : List (GenInstr K m)) (μ v : Fin m → K) : Fin m → K :=
  match prog with
  | [] => v
  | ins :: rest => linExec rest (diagStep ins μ) (linInstr ins μ v)

def linExecInv {m : Nat} (prog : List (GenInstr K m)) (μ v : Fin m → K) : Fin m → K :=
  match prog with
  | [] => v
  | ins :: rest => linInstrInv ins μ (linExecInv rest (diagStep ins μ) v)

theorem linExec_append {m : Nat} (p1 p2 : List (GenInstr K m)) (μ v : Fin m → K) :
    linExec (p1 ++ p2) μ v = linExec p2 (diagExec p1 μ) (linExec p1 μ v) := by
  induction p1 generalizing μ v with
  | nil => rfl
  | cons ins rest ih => exact ih (diagStep ins μ) (linInstr ins μ v)

theorem linExecInv_append {m : Nat} (p1 p2 : List (GenInstr K m)) (μ v : Fin m → K) :
    linExecInv (p1 ++ p2) μ v = linExecInv p1 μ (linExecInv p2 (diagExec p1 μ) v) := by
  induction p1 generalizing μ v with
  | nil => rfl
  | cons ins rest ih =>
    simp only [List.cons_append, linExecInv, diagExec]
    rw [ih (diagStep ins μ) v]

theorem linExec_inv_left {m : Nat} (prog : List (GenInstr K m)) (μ v : Fin m → K) :
    linExecInv prog μ (linExec prog μ v) = v := by
  induction prog generalizing μ v with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linExec, linExecInv]
    rw [ih, linInstr_inv_left]

theorem linExec_inv_right {m : Nat} (prog : List (GenInstr K m)) (μ v : Fin m → K) :
    linExec prog μ (linExecInv prog μ v) = v := by
  induction prog generalizing μ v with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linExec, linExecInv]
    rw [linInstr_inv_right, ih]

theorem linExec_zero {m : Nat} (prog : List (GenInstr K m)) (μ : Fin m → K) :
    linExec prog μ (fun _ => 0) = (fun _ => 0) := by
  induction prog generalizing μ with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linExec, linInstr_zero]
    exact ih (diagStep ins μ)

theorem linExec_add {m : Nat} (prog : List (GenInstr K m)) (μ v w : Fin m → K) :
    linExec prog μ (fun r => v r + w r) = fun r => linExec prog μ v r + linExec prog μ w r := by
  induction prog generalizing μ v w with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linExec, linInstr_add]
    exact ih (diagStep ins μ) (linInstr ins μ v) (linInstr ins μ w)

theorem linExecInv_zero {m : Nat} (prog : List (GenInstr K m)) (μ : Fin m → K) :
    linExecInv prog μ (fun _ => 0) = (fun _ => 0) := by
  induction prog generalizing μ with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linExecInv, ih, linInstrInv_zero]

theorem linExecInv_add {m : Nat} (prog : List (GenInstr K m)) (μ v w : Fin m → K) :
    linExecInv prog μ (fun r => v r + w r) =
      fun r => linExecInv prog μ v r + linExecInv prog μ w r := by
  induction prog generalizing μ v w with
  | nil => rfl
  | cons ins rest ih =>
    simp only [linExecInv, ih, linInstrInv_add]

-- =========================================================================
-- 3. Matrix Execution Invariants & Superdiagonal Linearity
-- =========================================================================

theorem execGenInstr_isUpper {m N : Nat} (ins : GenInstr K m)
    {regs : Fin m → Mat K (N + 1)} (hu : ∀ r, Mat.IsUpper (regs r)) :
    ∀ r, Mat.IsUpper (execGenInstr ins (Mat.jordanShift K N) regs r) := by
  intro r
  cases ins with
  | shear i p _ =>
    simp only [execGenInstr]
    by_cases hri : r = i
    · subst hri
      rw [upd_same]
      exact Mat.isUpper_add (hu r) (NCPoly.evalPoly_isUpper p regs hu)
    · rw [upd_ne _ _ hri]
      exact hu r
  | access i lam =>
    simp only [execGenInstr]
    by_cases hri : r = i
    · subst hri
      rw [upd_same]
      exact Mat.isUpper_add (hu r) (Mat.isUpper_smul lam (Mat.jordanShift_isUpper N))
    · rw [upd_ne _ _ hri]
      exact hu r

theorem execGenProg_isUpper {m N : Nat} (prog : List (GenInstr K m))
    {regs : Fin m → Mat K (N + 1)} (hu : ∀ r, Mat.IsUpper (regs r)) :
    ∀ r, Mat.IsUpper (execGenProg prog (Mat.jordanShift K N) regs r) := by
  induction prog generalizing regs with
  | nil => exact hu
  | cons ins rest ih => exact ih (execGenInstr_isUpper ins hu)

theorem execGenInstr_hasScalarDiag {m N : Nat} (ins : GenInstr K m)
    {regs : Fin m → Mat K (N + 1)} {μ : Fin m → K}
    (hu : ∀ r, Mat.IsUpper (regs r)) (hd : ∀ r, Mat.HasScalarDiag (regs r) (μ r)) :
    ∀ r, Mat.HasScalarDiag
      (execGenInstr ins (Mat.jordanShift K N) regs r) (diagStep ins μ r) := by
  intro r
  cases ins with
  | shear i p _ =>
    simp only [execGenInstr, diagStep]
    by_cases hri : r = i
    · subst hri
      rw [upd_same, upd_same]
      exact Mat.hasScalarDiag_add (hd r) (NCPoly.evalPoly_hasScalarDiag p regs μ hu hd)
    · rw [upd_ne _ _ hri, upd_ne _ _ hri]
      exact hd r
  | access i lam =>
    simp only [execGenInstr, diagStep]
    by_cases hri : r = i
    · subst hri
      rw [upd_same]
      have h0 : Mat.HasScalarDiag (KAlg.act lam (Mat.jordanShift K N)) (lam * 0) :=
        Mat.hasScalarDiag_smul lam (Mat.jordanShift_hasScalarDiag N)
      rw [NRing.mul_zero] at h0
      have hadd := Mat.hasScalarDiag_add (hd r) h0
      rw [NRing.add_zero] at hadd
      exact hadd
    · rw [upd_ne _ _ hri]
      exact hd r

theorem execGenProg_hasScalarDiag {m N : Nat} (prog : List (GenInstr K m))
    {regs : Fin m → Mat K (N + 1)} {μ : Fin m → K}
    (hu : ∀ r, Mat.IsUpper (regs r)) (hd : ∀ r, Mat.HasScalarDiag (regs r) (μ r)) :
    ∀ r, Mat.HasScalarDiag
      (execGenProg prog (Mat.jordanShift K N) regs r) (diagExec prog μ r) := by
  induction prog generalizing regs μ with
  | nil => exact hd
  | cons ins rest ih =>
    exact ih (execGenInstr_isUpper ins hu) (execGenInstr_hasScalarDiag ins hu hd)

theorem execGenInstr_agree_lt {m N : Nat} (d : Nat) (ins : GenInstr K m)
    {regs regs' : Fin m → Mat K (N + 1)}
    (hu : ∀ r, Mat.IsUpper (regs r)) (hu' : ∀ r, Mat.IsUpper (regs' r))
    (hag : ∀ r (i j : Fin (N + 1)), j.val < i.val + d → regs r i j = regs' r i j) :
    ∀ r (i j : Fin (N + 1)), j.val < i.val + d →
      execGenInstr ins (Mat.jordanShift K N) regs r i j =
        execGenInstr ins (Mat.jordanShift K N) regs' r i j := by
  intro r i j hij
  cases ins with
  | shear idx p _ =>
    simp only [execGenInstr]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply]
      rw [hag r i j hij, NCPoly.evalPoly_agree_lt d p regs regs' hu hu' hag i j hij]
    · simp only [upd_ne _ _ hri]
      exact hag r i j hij
  | access idx lam =>
    simp only [execGenInstr]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply]
      rw [hag r i j hij]
    · simp only [upd_ne _ _ hri]
      exact hag r i j hij

theorem execGenProg_agree_lt {m N : Nat} (d : Nat) (prog : List (GenInstr K m))
    {regs regs' : Fin m → Mat K (N + 1)}
    (hu : ∀ r, Mat.IsUpper (regs r)) (hu' : ∀ r, Mat.IsUpper (regs' r))
    (hag : ∀ r (i j : Fin (N + 1)), j.val < i.val + d → regs r i j = regs' r i j) :
    ∀ r (i j : Fin (N + 1)), j.val < i.val + d →
      execGenProg prog (Mat.jordanShift K N) regs r i j =
        execGenProg prog (Mat.jordanShift K N) regs' r i j := by
  induction prog generalizing regs regs' with
  | nil => exact hag
  | cons ins rest ih =>
    exact ih (execGenInstr_isUpper ins hu) (execGenInstr_isUpper ins hu')
      (execGenInstr_agree_lt d ins hu hu' hag)

/-- Superdiagonal-`d` perturbation linearity along a single instruction (`d ≥ 1`). -/
theorem execGenInstr_superdiag_shift {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    (ins : GenInstr K m) {regs regs' : Fin m → Mat K (N + 1)} {μ : Fin m → K}
    (hu : ∀ r, Mat.IsUpper (regs r)) (hu' : ∀ r, Mat.IsUpper (regs' r))
    (hdiag : ∀ r, Mat.HasScalarDiag (regs r) (μ r))
    (hag : ∀ r (i j : Fin (N + 1)), j.val < i.val + d → regs r i j = regs' r i j)
    {a b : Fin (N + 1)} (hab : b.val = a.val + d)
    {Δ : Fin m → K}
    (hΔ : ∀ r, regs' r a b = regs r a b + Δ r) :
    ∀ r, execGenInstr ins (Mat.jordanShift K N) regs' r a b =
      execGenInstr ins (Mat.jordanShift K N) regs r a b + linInstr ins μ Δ r := by
  have hdiag' : ∀ r, Mat.HasScalarDiag (regs' r) (μ r) := fun r x => by
    rw [← hag r x x (by omega)]; exact hdiag r x
  have htrunc_eq : (fun r => Mat.truncMat d (regs' r)) = (fun r => Mat.truncMat d (regs r)) := by
    funext r
    apply Mat.ext
    intro x y
    unfold Mat.truncMat
    split
    · rename_i hlt; exact (hag r x y hlt).symm
    · rfl
  intro r
  cases ins with
  | shear idx p _ =>
    simp only [execGenInstr, linInstr, transv]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply]
      rw [hΔ r]
      rw [NCPoly.evalPoly_superdiag_linear hd p regs' μ hu' hdiag' hab]
      rw [NCPoly.evalPoly_superdiag_linear hd p regs μ hu hdiag hab]
      rw [htrunc_eq]
      have hsum :
          NRing.finSum (fun s => NCPoly.derivPoly s p μ * regs' s a b) =
            NRing.finSum (fun s => NCPoly.derivPoly s p μ * regs s a b) +
              NRing.finSum (fun s => NCPoly.derivPoly s p μ * Δ s) := by
        rw [← NRing.finSum_add]
        apply NRing.finSum_congr
        intro s
        rw [hΔ s, CRing.left_distrib]
      rw [hsum]
      let x1 := regs r a b
      let x2 := Δ r
      let y1 := NCPoly.evalPoly p (fun s => Mat.truncMat d (regs s)) a b
      let y2 := NRing.finSum (fun s => NCPoly.derivPoly s p μ * regs s a b)
      let y3 := NRing.finSum (fun s => NCPoly.derivPoly s p μ * Δ s)
      change (x1 + x2) + (y1 + (y2 + y3)) = (x1 + (y1 + y2)) + (x2 + y3)
      calc
        (x1 + x2) + (y1 + (y2 + y3))
            = (x1 + x2) + ((y1 + y2) + y3) := by rw [← CRing.add_assoc y1 y2 y3]
        _ = ((x1 + x2) + (y1 + y2)) + y3 := (CRing.add_assoc (x1 + x2) (y1 + y2) y3).symm
        _ = (x1 + (x2 + (y1 + y2))) + y3 := by rw [CRing.add_assoc x1 x2 (y1 + y2)]
        _ = (x1 + ((y1 + y2) + x2)) + y3 := by rw [CRing.add_comm x2 (y1 + y2)]
        _ = ((x1 + (y1 + y2)) + x2) + y3 := by rw [← CRing.add_assoc x1 (y1 + y2) x2]
        _ = (x1 + (y1 + y2)) + (x2 + y3) := CRing.add_assoc (x1 + (y1 + y2)) x2 y3
    · simp only [upd_ne _ _ hri]
      exact hΔ r
  | access idx lam =>
    simp only [execGenInstr, linInstr]
    by_cases hri : r = idx
    · subst hri
      simp only [upd_same, Mat.add_apply]
      rw [hΔ r, CRing.add_assoc, CRing.add_comm (Δ r), ← CRing.add_assoc]
    · simp only [upd_ne _ _ hri]
      exact hΔ r

/-- Superdiagonal-`d` perturbation linearity along an entire program (`d ≥ 1`). -/
theorem execGenProg_superdiag_shift {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    (prog : List (GenInstr K m)) {regs regs' : Fin m → Mat K (N + 1)} {μ : Fin m → K}
    (hu : ∀ r, Mat.IsUpper (regs r)) (hu' : ∀ r, Mat.IsUpper (regs' r))
    (hdiag : ∀ r, Mat.HasScalarDiag (regs r) (μ r))
    (hag : ∀ r (i j : Fin (N + 1)), j.val < i.val + d → regs r i j = regs' r i j)
    {a b : Fin (N + 1)} (hab : b.val = a.val + d)
    {Δ : Fin m → K}
    (hΔ : ∀ r, regs' r a b = regs r a b + Δ r) :
    ∀ r, execGenProg prog (Mat.jordanShift K N) regs' r a b =
      execGenProg prog (Mat.jordanShift K N) regs r a b + linExec prog μ Δ r := by
  induction prog generalizing regs regs' μ Δ with
  | nil => exact hΔ
  | cons ins rest ih =>
    exact ih
      (execGenInstr_isUpper ins hu)
      (execGenInstr_isUpper ins hu')
      (execGenInstr_hasScalarDiag ins hu hdiag)
      (execGenInstr_agree_lt d ins hu hu' hag)
      (execGenInstr_superdiag_shift hd ins hu hu' hdiag hag hab hΔ)

-- =========================================================================
-- 4. Segment Splitting & Pulled-Back Superdiagonal State Z(p)
-- =========================================================================

/-- Split `prog` immediately after the `seg`-th `access` instruction. -/
def splitAtAccess {m : Nat} (seg : Nat) (prog : List (GenInstr K m)) :
    List (GenInstr K m) × List (GenInstr K m) :=
  match seg with
  | 0 => ([], prog)
  | k + 1 =>
    match prog with
    | [] => ([], [])
    | GenInstr.shear i p h :: rest =>
      let (l, r) := splitAtAccess (k + 1) rest
      (GenInstr.shear i p h :: l, r)
    | GenInstr.access i lam :: rest =>
      let (l, r) := splitAtAccess k rest
      (GenInstr.access i lam :: l, r)

omit [CRing K] in
theorem splitAtAccess_append {m : Nat} (seg : Nat) (prog : List (GenInstr K m)) :
    (splitAtAccess seg prog).1 ++ (splitAtAccess seg prog).2 = prog := by
  induction seg generalizing prog with
  | zero => simp [splitAtAccess]
  | succ k ihk =>
    induction prog with
    | nil => rfl
    | cons ins rest ihr =>
      cases ins with
      | shear i p h =>
        simp only [splitAtAccess, List.cons_append]
        exact congrArg (GenInstr.shear i p h :: ·) ihr
      | access i lam =>
        simp only [splitAtAccess, List.cons_append]
        exact congrArg (GenInstr.access i lam :: ·) (ihk rest)

omit [CRing K] in
theorem splitAtAccess_count {m : Nat} (seg : Nat) (prog : List (GenInstr K m))
    (h : seg ≤ genAccessCount prog) :
    genAccessCount (splitAtAccess seg prog).1 = seg := by
  induction seg generalizing prog with
  | zero => simp [splitAtAccess, genAccessCount]
  | succ k ihk =>
    induction prog with
    | nil => simp [genAccessCount] at h
    | cons ins rest ihr =>
      cases ins with
      | shear i p hp =>
        simp only [splitAtAccess, genAccessCount] at h ⊢
        exact ihr h
      | access i lam =>
        simp only [splitAtAccess, genAccessCount] at h ⊢
        have h' : k ≤ genAccessCount rest := by omega
        rw [ihk rest h']
        omega

omit [CRing K] in
/-- Every prefix `p1` with `genAccessCount p1 ≥ seg` extends `(splitAtAccess seg prog).1`. -/
theorem splitAtAccess_prefix_of_ge {m : Nat} (seg : Nat)
    {p1 p2 prog : List (GenInstr K m)} (happ : p1 ++ p2 = prog)
    (hge : seg ≤ genAccessCount p1) :
    ∃ mid, (splitAtAccess seg prog).1 ++ mid = p1 := by
  induction seg generalizing p1 p2 prog with
  | zero =>
    exact ⟨p1, by simp [splitAtAccess]⟩
  | succ k ihk =>
    induction p1 generalizing prog with
    | nil => simp [genAccessCount] at hge
    | cons ins rest ihr =>
      subst happ
      cases ins with
      | shear i p hp =>
        simp only [List.cons_append, splitAtAccess, genAccessCount] at hge ⊢
        rcases ihr rfl hge with ⟨mid, hmid⟩
        exact ⟨mid, by simp [hmid]⟩
      | access i lam =>
        simp only [List.cons_append, splitAtAccess, genAccessCount] at hge ⊢
        have hge' : k ≤ genAccessCount rest := by omega
        rcases ihk (p2 := p2) rfl hge' with ⟨mid, hmid⟩
        exact ⟨mid, by simp [hmid]⟩

/-- Cut invariant up to superdiagonals `< d` for a cut schedule `cutFn`. -/
def GoodUpTo {m N : Nat} (prog : List (GenInstr K m)) (cutFn : Nat → Nat)
    (d : Nat) (R0 : Fin m → Mat K (N + 1)) : Prop :=
  (∀ r, Mat.IsUpper (R0 r)) ∧
  (∀ r, Mat.HasScalarDiag (R0 r) 0) ∧
  (∀ p1 p2, p1 ++ p2 = prog →
    ∀ r, Mat.InCut (cutFn (genAccessCount p1))
      (Mat.truncMat d (execGenProg p1 (Mat.jordanShift K N) R0 r)))

/-- Pulled-back entry `(a, b)` of `execGenProg p X R0` under `linExecInv p 0`. -/
def pullZ {m N : Nat} (p : List (GenInstr K m)) (R0 : Fin m → Mat K (N + 1))
    (a b : Fin (N + 1)) : Fin m → K :=
  linExecInv p (fun _ => 0) (fun r => execGenProg p (Mat.jordanShift K N) R0 r a b)

def accessOk {m : Nat} (d : Nat) : GenInstr K m → Prop
  | GenInstr.shear _ _ _ => True
  | GenInstr.access _ _ => 2 ≤ d

/-- Single-instruction constancy of `pullZ` when `(a, b)` crosses the current cut. -/
theorem pullZ_step_const {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    {prog p1 p2 : List (GenInstr K m)} {ins : GenInstr K m}
    (hsplit : p1 ++ (ins :: p2) = prog)
    {cutFn : Nat → Nat} {R0 : Fin m → Mat K (N + 1)}
    (hgood : GoodUpTo prog cutFn d R0)
    {a b : Fin (N + 1)} (hab : b.val = a.val + d)
    (hcross : a.val ≤ cutFn (genAccessCount p1) ∧ cutFn (genAccessCount p1) < b.val)
    (hacc : accessOk d ins) :
    pullZ (p1 ++ [ins]) R0 a b = pullZ p1 R0 a b := by
  rcases hgood with ⟨hu0, hd0, hcut⟩
  let st := execGenProg p1 (Mat.jordanShift K N) R0
  let μ := diagExec p1 (fun _ => 0)
  have hust : ∀ r, Mat.IsUpper (st r) := execGenProg_isUpper p1 hu0
  have hdst : ∀ r, Mat.HasScalarDiag (st r) (μ r) := execGenProg_hasScalarDiag p1 hu0 hd0
  have hst_cut : ∀ r, Mat.InCut (cutFn (genAccessCount p1)) (Mat.truncMat d (st r)) :=
    hcut p1 (ins :: p2) hsplit
  have hstep :
      (fun r => execGenInstr ins (Mat.jordanShift K N) st r a b) =
        linInstr ins μ (fun r => st r a b) := by
    funext r
    cases ins with
    | shear idx q _ =>
      simp only [execGenInstr, linInstr, transv]
      by_cases hri : r = idx
      · subst hri
        simp only [upd_same, Mat.add_apply]
        rw [NCPoly.evalPoly_superdiag_linear hd q st μ hust hdst hab]
        have hq0 : NCPoly.evalPoly q (fun s => Mat.truncMat d (st s)) a b = 0 :=
          NCPoly.evalPoly_inCut (cutFn (genAccessCount p1)) q _ hst_cut a b hcross.1 hcross.2
        rw [hq0, CRing.zero_add]
      · simp only [upd_ne _ _ hri]
    | access idx lam =>
      simp only [execGenInstr, linInstr]
      have hd2 : 2 ≤ d := hacc
      by_cases hri : r = idx
      · subst hri
        simp only [upd_same, Mat.add_apply, Mat.kalg_smul_apply, Mat.jordanShift]
        have hne : ¬ (b.val = a.val + 1) := by omega
        simp only [hne, ↓reduceIte, NRing.mul_zero, NRing.add_zero]
      · simp only [upd_ne _ _ hri]
  unfold pullZ
  rw [execGenProg_append, linExecInv_append]
  have h1 : execGenProg [ins] (Mat.jordanShift K N) st =
      execGenInstr ins (Mat.jordanShift K N) st := rfl
  rw [h1, hstep]
  have h2 : linExecInv [ins] μ (linInstr ins μ (fun r => st r a b)) = (fun r => st r a b) := by
    simp only [linExecInv, linInstr_inv_left]
  rw [h2]

/-- Multi-step constancy of `pullZ` across a slice `mid` whenever every prefix in `mid`
    has `(a, b)` crossing the active cut (and if `d = 1`, `mid` contains no `access`). -/
theorem pullZ_slice_const {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    {prog p1 mid p2 : List (GenInstr K m)}
    (hsplit : (p1 ++ mid) ++ p2 = prog)
    {cutFn : Nat → Nat} {R0 : Fin m → Mat K (N + 1)}
    (hgood : GoodUpTo prog cutFn d R0)
    {a b : Fin (N + 1)} (hab : b.val = a.val + d)
    (hcross : ∀ q1 ins q2, q1 ++ (ins :: q2) = mid →
      a.val ≤ cutFn (genAccessCount (p1 ++ q1)) ∧
      cutFn (genAccessCount (p1 ++ q1)) < b.val)
    (hacc : d = 1 → genAccessCount mid = 0) :
    pullZ (p1 ++ mid) R0 a b = pullZ p1 R0 a b := by
  induction mid generalizing p1 with
  | nil => simp
  | cons ins rest ih =>
    have hsplit1 : p1 ++ (ins :: (rest ++ p2)) = prog := by
      simpa [List.append_assoc] using hsplit
    have hcr0 := hcross [] ins rest rfl
    simp only [List.append_nil] at hcr0
    have hacc_ins : accessOk d ins := by
      cases ins with
      | shear _ _ _ => trivial
      | access _ _ =>
        by_cases hd1 : d = 1
        · have hz := hacc hd1
          simp [genAccessCount] at hz
        · change 2 ≤ d; omega
    have hstep := pullZ_step_const hd hsplit1 hgood hab hcr0 hacc_ins
    have hsplit2 : ((p1 ++ [ins]) ++ rest) ++ p2 = prog := by
      simpa [List.append_assoc] using hsplit
    have hcross2 : ∀ q1 ins' q2, q1 ++ (ins' :: q2) = rest →
        a.val ≤ cutFn (genAccessCount ((p1 ++ [ins]) ++ q1)) ∧
        cutFn (genAccessCount ((p1 ++ [ins]) ++ q1)) < b.val := by
      intro q1 ins' q2 hq
      have hq' : (ins :: q1) ++ (ins' :: q2) = ins :: rest := by simp [hq]
      simpa [List.append_assoc] using hcross (ins :: q1) ins' q2 hq'
    have hacc2 : d = 1 → genAccessCount rest = 0 := by
      intro hd1
      have hz := hacc hd1
      cases ins with
      | shear _ _ _ => simpa [genAccessCount] using hz
      | access _ _ => simp [genAccessCount] at hz
    have hrest := ih hsplit2 hcross2 hacc2
    simpa [List.append_assoc, hstep] using hrest

/-- Adding a pure superdiagonal-`d` perturbation `ΔMat` to `R0`. -/
def addSuperdiag {m N : Nat} (d : Nat) (R0 : Fin m → Mat K (N + 1))
    (delta : Fin (N + 1) → Fin m → K) : Fin m → Mat K (N + 1) :=
  fun r i j => if j.val = i.val + d then R0 r i j + delta i r else R0 r i j

theorem addSuperdiag_isUpper {m N : Nat} (d : Nat) (R0 : Fin m → Mat K (N + 1))
    (delta : Fin (N + 1) → Fin m → K) (hu : ∀ r, Mat.IsUpper (R0 r)) :
    ∀ r, Mat.IsUpper (addSuperdiag d R0 delta r) := by
  intro r i j hij
  unfold addSuperdiag
  have hne : ¬ (j.val = i.val + d) := by omega
  simp [hne, hu r i j hij]

theorem addSuperdiag_hasScalarDiag {m N : Nat} {d : Nat} (hd : 1 ≤ d)
    (R0 : Fin m → Mat K (N + 1)) (delta : Fin (N + 1) → Fin m → K)
    (hdiag : ∀ r, Mat.HasScalarDiag (R0 r) 0) :
    ∀ r, Mat.HasScalarDiag (addSuperdiag d R0 delta r) 0 := by
  intro r i
  unfold addSuperdiag
  have hne : ¬ (i.val = i.val + d) := by omega
  simp only [hne, ↓reduceIte]
  exact hdiag r i

theorem addSuperdiag_agree_lt {m N : Nat} (d : Nat) (R0 : Fin m → Mat K (N + 1))
    (delta : Fin (N + 1) → Fin m → K) :
    ∀ r (i j : Fin (N + 1)), j.val < i.val + d →
      R0 r i j = addSuperdiag d R0 delta r i j := by
  intro r i j hij
  unfold addSuperdiag
  have hne : ¬ (j.val = i.val + d) := by omega
  simp [hne]

theorem addSuperdiag_at_d {m N : Nat} (d : Nat) (R0 : Fin m → Mat K (N + 1))
    (delta : Fin (N + 1) → Fin m → K) {a b : Fin (N + 1)} (hab : b.val = a.val + d) :
    ∀ r, addSuperdiag d R0 delta r a b = R0 r a b + delta a r := by
  intro r
  unfold addSuperdiag
  simp [hab]

/-- Base case `d = 1`: `R0 = 0` trivially satisfies `GoodUpTo prog cutFn 1 0`. -/
theorem goodUpTo_one_zero {m N : Nat} (prog : List (GenInstr K m)) (cutFn : Nat → Nat) :
    GoodUpTo prog cutFn 1 (fun _ => (0 : Mat K (N + 1))) := by
  refine ⟨fun _ => Mat.isUpper_zero, fun _ => Mat.hasScalarDiag_zero, ?_⟩
  intro p1 p2 _ r i j hi hj
  exact Mat.truncMat_ge 1 _ (by omega)

-- =========================================================================
-- 5. Inductive Step A (Wrapped Schedule: cut(k) = if k < t then k else 0)
--    Requires `t ≤ N` and restoration on superdiagonal `d`.
-- =========================================================================

def wrapCut (t : Nat) (k : Nat) : Nat := if k < t then k else 0

/-- Inductive step from `d` to `d + 1` under the wrapped schedule `wrapCut t`. -/
theorem step_wrapped {m N : Nat} (prog : List (GenInstr K m))
    {d : Nat} (hd : 1 ≤ d)
    (hrestore : ∀ R0 : Fin m → Mat K (N + 1),
      (∀ r, Mat.IsUpper (R0 r)) → (∀ r, Mat.HasScalarDiag (R0 r) 0) →
      ∀ r (a b : Fin (N + 1)), b.val = a.val + d →
        execGenProg prog (Mat.jordanShift K N) R0 r a b = R0 r a b)
    {R0 : Fin m → Mat K (N + 1)}
    (hgood : GoodUpTo prog (wrapCut (genAccessCount prog)) d R0)
    (hzero_ge : ∀ r (a b : Fin (N + 1)), a.val + d ≤ b.val → R0 r a b = 0) :
    ∃ R1 : Fin m → Mat K (N + 1),
      GoodUpTo prog (wrapCut (genAccessCount prog)) (d + 1) R1 ∧
      (∀ r (a b : Fin (N + 1)), a.val + (d + 1) ≤ b.val → R1 r a b = 0) := by
  let t := genAccessCount prog
  let cutFn := wrapCut t
  rcases hgood with ⟨hu0, hd0, hcut0⟩
  have hgood_full : GoodUpTo prog cutFn d R0 := ⟨hu0, hd0, hcut0⟩
  have hzero_d : ∀ r (a b : Fin (N + 1)), b.val = a.val + d → R0 r a b = 0 :=
    fun r a b hab => hzero_ge r a b (by omega)
  let delta : Fin (N + 1) → Fin m → K := fun a r =>
    if h1 : 1 ≤ a.val ∧ a.val < t ∧ a.val + d < N + 1 then
      -(pullZ (splitAtAccess a.val prog).1 R0 a ⟨a.val + d, h1.2.2⟩ r)
    else 0
  let R1 := addSuperdiag d R0 delta
  have hu1 : ∀ r, Mat.IsUpper (R1 r) := addSuperdiag_isUpper d R0 delta hu0
  have hd1 : ∀ r, Mat.HasScalarDiag (R1 r) 0 := addSuperdiag_hasScalarDiag hd R0 delta hd0
  have hag : ∀ r (i j : Fin (N + 1)), j.val < i.val + d → R0 r i j = R1 r i j :=
    addSuperdiag_agree_lt d R0 delta
  refine ⟨R1, ⟨hu1, hd1, ?_⟩, ?_⟩
  · intro p1 p2 hsplit r a b ha hb
    by_cases hge : a.val + (d + 1) ≤ b.val
    · exact Mat.truncMat_ge (d + 1) _ hge
    · rw [Mat.truncMat_lt (d + 1) _ (by omega)]
      by_cases hlt : b.val < a.val + d
      · rw [← execGenProg_agree_lt d p1 hu0 hu1 hag r a b hlt]
        have hprev := hcut0 p1 p2 hsplit r a b ha hb
        rw [Mat.truncMat_lt d _ hlt] at hprev
        exact hprev
      · have hab : b.val = a.val + d := by omega
        have hk_le : genAccessCount p1 ≤ t := by
          have := genAccessCount_append p1 p2
          rw [hsplit] at this
          omega
        have hshift := execGenProg_superdiag_shift hd p1 hu0 hu1 hd0 hag hab
          (addSuperdiag_at_d d R0 delta hab) r
        rw [hshift]
        have hpull :
            execGenProg p1 (Mat.jordanShift K N) R0 r a b =
              linExec p1 (fun _ => 0) (pullZ p1 R0 a b) r := by
          have := congrFun (linExec_inv_right p1 (fun _ => 0)
            (fun s => execGenProg p1 (Mat.jordanShift K N) R0 s a b)) r
          exact this.symm
        rw [hpull]
        have hcomb :
            linExec p1 (fun _ => 0) (pullZ p1 R0 a b) r +
              linExec p1 (fun _ => 0) (delta a) r =
            linExec p1 (fun _ => 0) (fun s => pullZ p1 R0 a b s + delta a s) r := by
          rw [linExec_add]
        rw [hcomb]
        suffices hz : (fun s => pullZ p1 R0 a b s + delta a s) = (fun _ => 0) by
          rw [hz, linExec_zero]
        by_cases ha0 : a.val = 0
        · have hdelta0 : delta a = (fun _ => 0) := by
            funext s; simp [delta, ha0]
          rw [hdelta0]
          funext s
          rw [NRing.add_zero]
          by_cases hk_lt : genAccessCount p1 < t
          · have hc_p1 : wrapCut (genAccessCount prog) (genAccessCount p1) = genAccessCount p1 := by
              simp [wrapCut, t, hk_lt]
            rw [hc_p1] at hb
            have hconst := pullZ_slice_const hd (p1 := []) (mid := p1) (p2 := p2)
              (by simpa using hsplit) hgood_full hab
              (by
                intro q1 ins q2 hq
                have hq_le : genAccessCount q1 ≤ genAccessCount p1 := by
                  have h1 := genAccessCount_append q1 (ins :: q2)
                  rw [hq] at h1
                  omega
                have hq_lt : genAccessCount q1 < t := by omega
                have hcw : cutFn (genAccessCount ([] ++ q1)) = genAccessCount q1 := by
                  simp [cutFn, wrapCut, hq_lt]
                rw [hcw]
                omega)
              (by intro hd1; omega)
            simp only [List.nil_append] at hconst
            rw [hconst]
            change R0 s a b = 0
            exact hzero_d s a b hab
          · have hkt : genAccessCount p1 = t := by omega
            have hp2_acc : genAccessCount p2 = 0 := by
              have h1 := genAccessCount_append p1 p2
              rw [hsplit] at h1
              omega
            have hconst := pullZ_slice_const hd (p1 := p1) (mid := p2) (p2 := [])
              (by simpa using hsplit) hgood_full hab
              (by
                intro q1 ins q2 hq
                have hq1_acc : genAccessCount q1 = 0 := by
                  have h1 := genAccessCount_append q1 (ins :: q2)
                  rw [hq] at h1
                  omega
                have htot : genAccessCount (p1 ++ q1) = t := by
                  rw [genAccessCount_append, hkt, hq1_acc, Nat.add_zero]
                have hcw : cutFn (genAccessCount (p1 ++ q1)) = 0 := by
                  simp [cutFn, wrapCut, htot]
                rw [hcw]
                omega)
              (by intro _; exact hp2_acc)
            rw [hsplit] at hconst
            rw [← hconst]
            have hrest_eq :
                (fun r' => execGenProg prog (Mat.jordanShift K N) R0 r' a b) = (fun _ => 0) := by
              funext r'
              rw [hrestore R0 hu0 hd0 r' a b hab, hzero_d r' a b hab]
            unfold pullZ
            rw [hrest_eq, linExecInv_zero]
        · have ha1 : 1 ≤ a.val := by omega
          have hk_lt : genAccessCount p1 < t := by
            by_cases hlt_t : genAccessCount p1 < t
            · exact hlt_t
            · have hcw : wrapCut (genAccessCount prog) (genAccessCount p1) = 0 := by
                simp [wrapCut, t, hlt_t]
              rw [hcw] at ha
              omega
          have hc_p1 : wrapCut (genAccessCount prog) (genAccessCount p1) = genAccessCount p1 := by
            simp [wrapCut, t, hk_lt]
          rw [hc_p1] at ha hb
          have ha_lt_t : a.val < t := by omega
          have had_lt : a.val + d < N + 1 := by
            have := b.isLt; omega
          have hcond : 1 ≤ a.val ∧ a.val < t ∧ a.val + d < N + 1 := ⟨ha1, ha_lt_t, had_lt⟩
          rcases splitAtAccess_prefix_of_ge a.val hsplit ha with ⟨mid, hmid⟩
          have hstart_acc : genAccessCount (splitAtAccess a.val prog).1 = a.val :=
            splitAtAccess_count a.val prog (by omega)
          have hconst := pullZ_slice_const hd
            (p1 := (splitAtAccess a.val prog).1) (mid := mid) (p2 := p2)
            (by rw [hmid, hsplit]) hgood_full hab
            (by
              intro q1 ins q2 hq
              have hq1_le : genAccessCount q1 ≤ genAccessCount mid := by
                have h1 := genAccessCount_append q1 (ins :: q2)
                rw [hq] at h1; omega
              have hmid_acc : a.val + genAccessCount mid = genAccessCount p1 := by
                have h1 := genAccessCount_append (splitAtAccess a.val prog).1 mid
                rw [hmid, hstart_acc] at h1; omega
              have htot : genAccessCount ((splitAtAccess a.val prog).1 ++ q1) =
                  a.val + genAccessCount q1 := by
                rw [genAccessCount_append, hstart_acc]
              have hlt_t : a.val + genAccessCount q1 < t := by omega
              have hcw : cutFn (genAccessCount ((splitAtAccess a.val prog).1 ++ q1)) =
                  a.val + genAccessCount q1 := by
                simp [cutFn, wrapCut, htot, hlt_t]
              rw [hcw]
              omega)
            (by
              intro hd1
              have h1 := genAccessCount_append (splitAtAccess a.val prog).1 mid
              rw [hmid, hstart_acc] at h1
              omega)
          rw [hmid] at hconst
          have hb_eq : (⟨a.val + d, had_lt⟩ : Fin (N + 1)) = b := Fin.ext hab.symm
          funext s
          have hdel : delta a s = -(pullZ (splitAtAccess a.val prog).1 R0 a b s) := by
            dsimp only [delta]
            split
            · rw [hb_eq]
            · contradiction
          rw [hdel, hconst, CRing.add_neg]
  · intro r a b hge
    unfold R1 addSuperdiag
    have hne : ¬ (b.val = a.val + d) := by omega
    simp only [hne, ↓reduceIte]
    exact hzero_ge r a b (by omega)

/-- Inductive construction up to `dMax` under wrapped schedule `wrapCut t`. -/
theorem exists_good_wrapped {m N : Nat} (prog : List (GenInstr K m)) (dMax : Nat)
    (hdMax : 1 ≤ dMax)
    (hrestore : ∀ d, 1 ≤ d → d < dMax →
      ∀ R0 : Fin m → Mat K (N + 1),
        (∀ r, Mat.IsUpper (R0 r)) → (∀ r, Mat.HasScalarDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)), b.val = a.val + d →
          execGenProg prog (Mat.jordanShift K N) R0 r a b = R0 r a b) :
    ∃ R0 : Fin m → Mat K (N + 1),
      GoodUpTo prog (wrapCut (genAccessCount prog)) dMax R0 ∧
      (∀ r (a b : Fin (N + 1)), a.val + dMax ≤ b.val → R0 r a b = 0) := by
  induction dMax with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      refine ⟨fun _ => 0, goodUpTo_one_zero prog (wrapCut (genAccessCount prog)), ?_⟩
      intro _ _ _ _; rfl
    | succ k' =>
      have hk1 : 1 ≤ k' + 1 := by omega
      rcases ih hk1 (fun d hd1 hdlt => hrestore d hd1 (by omega)) with ⟨R0, hgood, hzero⟩
      exact step_wrapped prog hk1 (hrestore (k' + 1) hk1 (by omega)) hgood hzero

-- =========================================================================
-- 6. Inductive Step B (Unwrapped Schedule: cut(k) = k, ZERO restoration needed!)
-- =========================================================================

theorem step_unwrapped {m N : Nat} (prog : List (GenInstr K m))
    {d : Nat} (hd : 1 ≤ d)
    {R0 : Fin m → Mat K (N + 1)}
    (hgood : GoodUpTo prog id d R0)
    (hzero_ge : ∀ r (a b : Fin (N + 1)), a.val + d ≤ b.val → R0 r a b = 0) :
    ∃ R1 : Fin m → Mat K (N + 1),
      GoodUpTo prog id (d + 1) R1 ∧
      (∀ r (a b : Fin (N + 1)), a.val + (d + 1) ≤ b.val → R1 r a b = 0) := by
  let t := genAccessCount prog
  rcases hgood with ⟨hu0, hd0, hcut0⟩
  have hgood_full : GoodUpTo prog id d R0 := ⟨hu0, hd0, hcut0⟩
  let delta : Fin (N + 1) → Fin m → K := fun a r =>
    if h1 : a.val ≤ t ∧ a.val + d < N + 1 then
      -(pullZ (splitAtAccess a.val prog).1 R0 a ⟨a.val + d, h1.2⟩ r)
    else 0
  let R1 := addSuperdiag d R0 delta
  have hu1 : ∀ r, Mat.IsUpper (R1 r) := addSuperdiag_isUpper d R0 delta hu0
  have hd1 : ∀ r, Mat.HasScalarDiag (R1 r) 0 := addSuperdiag_hasScalarDiag hd R0 delta hd0
  have hag : ∀ r (i j : Fin (N + 1)), j.val < i.val + d → R0 r i j = R1 r i j :=
    addSuperdiag_agree_lt d R0 delta
  refine ⟨R1, ⟨hu1, hd1, ?_⟩, ?_⟩
  · intro p1 p2 hsplit r a b ha hb
    simp only [id] at ha hb
    by_cases hge : a.val + (d + 1) ≤ b.val
    · exact Mat.truncMat_ge (d + 1) _ hge
    · rw [Mat.truncMat_lt (d + 1) _ (by omega)]
      by_cases hlt : b.val < a.val + d
      · rw [← execGenProg_agree_lt d p1 hu0 hu1 hag r a b hlt]
        have hprev := hcut0 p1 p2 hsplit r a b ha hb
        rw [Mat.truncMat_lt d _ hlt] at hprev
        exact hprev
      · have hab : b.val = a.val + d := by omega
        have hk_le : genAccessCount p1 ≤ t := by
          have := genAccessCount_append p1 p2
          rw [hsplit] at this
          omega
        have ha_le_t : a.val ≤ t := by omega
        have had_lt : a.val + d < N + 1 := by have := b.isLt; omega
        have hcond : a.val ≤ t ∧ a.val + d < N + 1 := ⟨ha_le_t, had_lt⟩
        have hshift := execGenProg_superdiag_shift hd p1 hu0 hu1 hd0 hag hab
          (addSuperdiag_at_d d R0 delta hab) r
        rw [hshift]
        have hpull :
            execGenProg p1 (Mat.jordanShift K N) R0 r a b =
              linExec p1 (fun _ => 0) (pullZ p1 R0 a b) r := by
          have := congrFun (linExec_inv_right p1 (fun _ => 0)
            (fun s => execGenProg p1 (Mat.jordanShift K N) R0 s a b)) r
          exact this.symm
        rw [hpull]
        have hcomb :
            linExec p1 (fun _ => 0) (pullZ p1 R0 a b) r +
              linExec p1 (fun _ => 0) (delta a) r =
            linExec p1 (fun _ => 0) (fun s => pullZ p1 R0 a b s + delta a s) r := by
          rw [linExec_add]
        rw [hcomb]
        suffices hz : (fun s => pullZ p1 R0 a b s + delta a s) = (fun _ => 0) by
          rw [hz, linExec_zero]
        rcases splitAtAccess_prefix_of_ge a.val hsplit ha with ⟨mid, hmid⟩
        have hstart_acc : genAccessCount (splitAtAccess a.val prog).1 = a.val :=
          splitAtAccess_count a.val prog ha_le_t
        have hconst := pullZ_slice_const hd
          (p1 := (splitAtAccess a.val prog).1) (mid := mid) (p2 := p2)
          (by rw [hmid, hsplit]) hgood_full hab
          (by
            intro q1 ins q2 hq
            have hq1_le : genAccessCount q1 ≤ genAccessCount mid := by
              have h1 := genAccessCount_append q1 (ins :: q2)
              rw [hq] at h1; omega
            have hmid_acc : a.val + genAccessCount mid = genAccessCount p1 := by
              have h1 := genAccessCount_append (splitAtAccess a.val prog).1 mid
              rw [hmid, hstart_acc] at h1; omega
            have htot : genAccessCount ((splitAtAccess a.val prog).1 ++ q1) =
                a.val + genAccessCount q1 := by
              rw [genAccessCount_append, hstart_acc]
            simp only [id, htot]
            omega)
          (by
            intro hd1
            have h1 := genAccessCount_append (splitAtAccess a.val prog).1 mid
            rw [hmid, hstart_acc] at h1
            omega)
        rw [hmid] at hconst
        have hb_eq : (⟨a.val + d, had_lt⟩ : Fin (N + 1)) = b := Fin.ext hab.symm
        funext s
        have hdel : delta a s = -(pullZ (splitAtAccess a.val prog).1 R0 a b s) := by
          dsimp only [delta]
          split
          · rw [hb_eq]
          · contradiction
        rw [hdel, hconst, CRing.add_neg]
  · intro r a b hge
    unfold R1 addSuperdiag
    have hne : ¬ (b.val = a.val + d) := by omega
    simp only [hne, ↓reduceIte]
    exact hzero_ge r a b (by omega)

theorem exists_good_unwrapped {m N : Nat} (prog : List (GenInstr K m)) (dMax : Nat)
    (hdMax : 1 ≤ dMax) :
    ∃ R0 : Fin m → Mat K (N + 1),
      GoodUpTo prog id dMax R0 ∧
      (∀ r (a b : Fin (N + 1)), a.val + dMax ≤ b.val → R0 r a b = 0) := by
  induction dMax with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      refine ⟨fun _ => 0, goodUpTo_one_zero prog id, ?_⟩
      intro _ _ _ _; rfl
    | succ k' =>
      have hk1 : 1 ≤ k' + 1 := by omega
      rcases ih hk1 with ⟨R0, hgood, hzero⟩
      exact step_unwrapped prog hk1 hgood hzero

-- =========================================================================
-- 7. THEOREM 1: Unconditional Passive Free-Algebra NC Barrier (deg f ≤ t - 1)
-- =========================================================================

theorem execPassProg_corner_preserved {m N : Nat} (hN2 : 2 ≤ N)
    (prog : List (PassInstr K m)) (cutFn : Nat → Nat) (k0 : Nat)
    (hcut_lt : ∀ k, k0 ≤ k → k ≤ k0 + genAccessCount (passWorkProg prog) → cutFn k < N)
    (Rcur : Fin m → Mat K (N + 1)) (Ocur : Mat K (N + 1))
    (hstep_cut : ∀ p1 p2, p1 ++ p2 = passWorkProg prog →
      ∀ r, Mat.InCut (cutFn (k0 + genAccessCount p1))
        (execGenProg p1 (Mat.jordanShift K N) Rcur r)) :
    (execPassProg prog (Mat.jordanShift K N) Rcur Ocur).2
      ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ =
    Ocur ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ := by
  induction prog generalizing k0 Rcur Ocur with
  | nil => rfl
  | cons ins rest ih =>
    cases ins with
    | shear i p h =>
      simp only [execPassProg, execPassInstr]
      apply ih k0
      · intro k hk1 hk2
        exact hcut_lt k hk1 (by simpa [passWorkProg, genAccessCount] using hk2)
      · intro p1 p2 hsp r
        have hsp' : (GenInstr.shear i p h :: p1) ++ p2 = passWorkProg (PassInstr.shear i p h :: rest) := by
          simp [passWorkProg, hsp]
        simpa [genAccessCount, execGenProg, execGenInstr] using hstep_cut (GenInstr.shear i p h :: p1) p2 hsp' r
    | accessWork i lam =>
      simp only [execPassProg, execPassInstr]
      apply ih (k0 + 1)
      · intro k hk1 hk2
        exact hcut_lt k (by omega) (by simp [passWorkProg, genAccessCount] at hk2 ⊢; omega)
      · intro p1 p2 hsp r
        have hsp' : (GenInstr.access i lam :: p1) ++ p2 = passWorkProg (PassInstr.accessWork i lam :: rest) := by
          simp [passWorkProg, hsp]
        have hgot := hstep_cut (GenInstr.access i lam :: p1) p2 hsp' r
        have hacc_eq : k0 + genAccessCount (GenInstr.access i lam :: p1) =
            (k0 + 1) + genAccessCount p1 := by
          simp [genAccessCount]; omega
        rw [hacc_eq] at hgot
        exact hgot
    | accessOut lam =>
      simp only [execPassProg, execPassInstr]
      rw [ih k0 hcut_lt Rcur (Ocur + KAlg.act lam (Mat.jordanShift K N)) hstep_cut]
      simp only [Mat.add_apply, Mat.kalg_smul_apply, Mat.jordanShift]
      have hne : ¬ (N = 0 + 1) := by omega
      simp [hne, NRing.mul_zero, NRing.add_zero]
    | output f =>
      simp only [execPassProg, execPassInstr]
      rw [ih k0 hcut_lt Rcur (Ocur + NCPoly.evalPoly f Rcur) hstep_cut]
      simp only [Mat.add_apply]
      have hcur_cut : ∀ r, Mat.InCut (cutFn k0) (Rcur r) := by
        intro r
        have h0 := hstep_cut [] (passWorkProg rest) rfl r
        simpa [genAccessCount, execGenProg] using h0
      have hc_lt : cutFn k0 < N := hcut_lt k0 (Nat.le_refl k0) (Nat.le_add_right _ _)
      have hf0 : NCPoly.evalPoly f Rcur ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ = 0 :=
        NCPoly.evalPoly_inCut (cutFn k0) f Rcur hcur_cut
          ⟨0, Nat.zero_lt_succ N⟩ ⟨N, Nat.lt_succ_self N⟩ (Nat.zero_le _) hc_lt
      rw [hf0, NRing.add_zero]

/-- **THEOREM 1 (Unconditional Passive Free-Algebra NC Barrier).**
    Over ANY commutative unital ring `K`, ANY clean passive non-commutative register program
    with `t := passAccessCount prog` accesses computing `O ← O + f(X)` over `Mat K (N + 1)`
    (in particular, in the free associative algebra `K<X, R_1..R_m, O>`) satisfies
    `coeff f N = 0` for EVERY `N ≥ 2` with `N ≥ t`. Hence `deg f ≤ t - 1` for all `t ≥ 2`. -/
theorem passive_nc_barrier {m N : Nat} (prog : List (PassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : passAccessCount prog ≤ N)
    (hclean : ∀ (R0 : Fin m → Mat K (N + 1)) (O0 : Mat K (N + 1)),
      (execPassProg prog (Mat.jordanShift K N) R0 O0).1 = R0 ∧
      (execPassProg prog (Mat.jordanShift K N) R0 O0).2 =
        O0 + KAlg.evalUnivar f (Mat.jordanShift K N)) :
    KAlg.coeff f N = 0 := by
  let wprog := passWorkProg prog
  have htw : genAccessCount wprog ≤ N :=
    Nat.le_trans (passWorkProg_accessCount_le prog) hNt
  have hrest_work : ∀ d, 1 ≤ d → d < N + 1 →
      ∀ R0 : Fin m → Mat K (N + 1),
        (∀ r, Mat.IsUpper (R0 r)) → (∀ r, Mat.HasScalarDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)), b.val = a.val + d →
          execGenProg wprog (Mat.jordanShift K N) R0 r a b = R0 r a b := by
    intro _ _ _ R0 _ _ r a b _
    have h1 := (hclean R0 0).1
    rw [execPassProg_work] at h1
    exact congrFun (congrFun (congrFun h1 r) a) b
  rcases exists_good_wrapped wprog (N + 1) (by omega) hrest_work with ⟨R0, hgood, _⟩
  rcases hgood with ⟨_, _, hcut⟩
  have hstep_cut : ∀ p1 p2, p1 ++ p2 = wprog →
      ∀ r, Mat.InCut (wrapCut (genAccessCount wprog) (0 + genAccessCount p1))
        (execGenProg p1 (Mat.jordanShift K N) R0 r) := by
    intro p1 p2 hsp r a b ha hb
    simp only [Nat.zero_add] at ha hb
    have h0 := hcut p1 p2 hsp r a b ha hb
    have hlt : b.val < a.val + (N + 1) := by have := b.isLt; omega
    rw [Mat.truncMat_lt (N + 1) _ hlt] at h0
    exact h0
  have hcut_lt : ∀ k, 0 ≤ k → k ≤ 0 + genAccessCount wprog →
      wrapCut (genAccessCount wprog) k < N := by
    intro k _ _
    unfold wrapCut
    split <;> omega
  have hcorner := execPassProg_corner_preserved hN2 prog
    (wrapCut (genAccessCount wprog)) 0 hcut_lt R0 0 hstep_cut
  have hout := (hclean R0 0).2
  have hout_corner := congrFun (congrFun hout ⟨0, Nat.zero_lt_succ N⟩) ⟨N, Nat.lt_succ_self N⟩
  rw [hcorner] at hout_corner
  simp only [Mat.zero_apply, Mat.add_apply, CRing.zero_add,
    Mat.jordanShift_evalUnivar_corner] at hout_corner
  exact hout_corner.symm

/-- Corollary of Theorem 1 for programs valid universally in all associative `K`-algebras `A`. -/
theorem passive_nc_barrier_universal {m N : Nat} (prog : List (PassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : passAccessCount prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execPassProg prog X R0 O0).1 = R0 ∧
      (execPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar f X) :
    KAlg.coeff f N = 0 :=
  passive_nc_barrier prog f hN2 hNt
    (fun R0 O0 => hclean (Mat K (N + 1)) (Mat.jordanShift K N) R0 O0)

-- =========================================================================
-- 8. THEOREM 2: Unconditional NON-PASSIVE Pure-Power NC Barrier (N_max = t - 1)
-- =========================================================================

/-- **THEOREM 2 (Unconditional Non-Passive Pure-Power Free-Algebra NC Barrier).**
    EVEN WITHOUT PASSIVITY (`O` freely read and written by work registers), any clean
    non-commutative register program with `t := genAccessCount prog` accesses that restores
    all `r ≠ outIdx` and adds `c0 • 1 + c • X^N` to `outIdx` over `Mat K (N + 1)` satisfies
    `c = 0` for EVERY `N ≥ 2` with `N ≥ t`. -/
theorem nonpassive_nc_pure_power_barrier {m N : Nat} (prog : List (GenInstr K m))
    (outIdx : Fin m) (c0 c : K)
    (hN2 : 2 ≤ N) (hNt : genAccessCount prog ≤ N)
    (hclean : ∀ R0 : Fin m → Mat K (N + 1),
      (∀ r, r ≠ outIdx → execGenProg prog (Mat.jordanShift K N) R0 r = R0 r) ∧
      execGenProg prog (Mat.jordanShift K N) R0 outIdx =
        R0 outIdx + KAlg.act c0 (1 : Mat K (N + 1)) +
          KAlg.act c (NRing.npow (Mat.jordanShift K N) N)) :
    c = 0 := by
  let t := genAccessCount prog
  have hrest_lt : ∀ d, 1 ≤ d → d < N →
      ∀ R0 : Fin m → Mat K (N + 1),
        (∀ r, Mat.IsUpper (R0 r)) → (∀ r, Mat.HasScalarDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)), b.val = a.val + d →
          execGenProg prog (Mat.jordanShift K N) R0 r a b = R0 r a b := by
    intro d hd1 hdN R0 _ _ r a b hab
    by_cases hr : r = outIdx
    · subst hr
      have hout := (hclean R0).2
      have hent := congrFun (congrFun hout a) b
      rw [hent]
      simp only [Mat.add_apply, Mat.kalg_smul_apply, Mat.one_apply, Mat.jordanShift_npow_apply]
      have hne_ab : a ≠ b := fun h => by subst h; omega
      have hne_N : ¬ (b.val = a.val + N) := by omega
      simp [hne_ab, hne_N, NRing.mul_zero, NRing.add_zero]
    · have hwrk := (hclean R0).1 r hr
      exact congrFun (congrFun hwrk a) b
  rcases exists_good_wrapped prog N (by omega) hrest_lt with ⟨R0, hgood, hzero_N⟩
  let a0 : Fin (N + 1) := ⟨0, Nat.zero_lt_succ N⟩
  let bN : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
  have habN : bN.val = a0.val + N := by simp [a0, bN]
  -- Apply pullZ_slice_const across the ENTIRE program `prog` at superdiagonal d = N!
  have hconst := pullZ_slice_const (d := N) (by omega)
    (p1 := []) (mid := prog) (p2 := []) (by simp) hgood habN
    (by
      intro q1 ins q2 _
      simp only [List.nil_append, a0, bN]
      unfold wrapCut
      split <;> omega)
    (by intro hN1; omega)
  simp only [List.nil_append] at hconst
  -- pullZ [] R0 a0 bN = fun r => R0 r a0 bN = fun _ => 0!
  have hZ0 : pullZ ([] : List (GenInstr K m)) R0 a0 bN = (fun _ => 0) := by
    funext r
    change R0 r a0 bN = 0
    exact hzero_N r a0 bN (by simp [a0, bN])
  rw [hZ0] at hconst
  -- Apply linExec prog 0 to both sides: execGenProg prog X R0 outIdx a0 bN = 0!
  have hend0 : execGenProg prog (Mat.jordanShift K N) R0 outIdx a0 bN = 0 := by
    have h1 := congrFun (linExec_inv_right prog (fun _ => 0)
      (fun r => execGenProg prog (Mat.jordanShift K N) R0 r a0 bN)) outIdx
    change linExec prog (fun _ => 0) (pullZ prog R0 a0 bN) outIdx = _ at h1
    rw [hconst, linExec_zero] at h1
    exact h1.symm
  -- Compare with (hclean R0).2 at (a0, bN):
  have hout := congrFun (congrFun (hclean R0).2 a0) bN
  rw [hend0] at hout
  have hR0_0 : R0 outIdx a0 bN = 0 := hzero_N outIdx a0 bN (by simp [a0, bN])
  have hne_0N : a0 ≠ bN := fun h => by
    have hv := congrArg Fin.val h
    simp [a0, bN] at hv
    omega
  have hpow1 : NRing.npow (Mat.jordanShift K N) N a0 bN = 1 :=
    Mat.jordanShift_npow_corner N
  simp only [Mat.add_apply, Mat.kalg_smul_apply, hR0_0, Mat.one_apply, hne_0N, ↓reduceIte,
    NRing.mul_zero, NRing.add_zero, CRing.zero_add, hpow1, NRing.mul_one] at hout
  exact hout.symm

/-- Corollary of Theorem 2 for programs valid universally in all associative `K`-algebras `A`. -/
theorem nonpassive_nc_pure_power_barrier_universal {m N : Nat} (prog : List (GenInstr K m))
    (outIdx : Fin m) (c0 c : K)
    (hN2 : 2 ≤ N) (hNt : genAccessCount prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A),
      (∀ r, r ≠ outIdx → execGenProg prog X R0 r = R0 r) ∧
      execGenProg prog X R0 outIdx = R0 outIdx + KAlg.act c0 1 + KAlg.act c (NRing.npow X N)) :
    c = 0 :=
  nonpassive_nc_pure_power_barrier prog outIdx c0 c hN2 hNt
    (fun R0 => hclean (Mat K (N + 1)) (Mat.jordanShift K N) R0)

-- =========================================================================
-- 9. THEOREM 3: Unconditional Non-Passive & Possibly Unclean Barrier (deg f ≤ t)
-- =========================================================================

/-- **THEOREM 3 (Unconditional General/Non-Clean Free-Algebra NC Barrier).**
    EVEN WITHOUT PASSIVITY AND WITHOUT RESTORATION OF ANY WORK REGISTER, any
    non-commutative register program with `t := genAccessCount prog` accesses whose
    designated output register `outIdx` terminates at `R0 outIdx + f(X)` over `Mat K (N + 1)`
    satisfies `coeff f N = 0` for EVERY `N ≥ t + 1` (hence `deg f ≤ t`). -/
theorem general_nc_unclean_barrier {m N : Nat} (prog : List (GenInstr K m))
    (outIdx : Fin m) (f : List K)
    (hNt : genAccessCount prog + 1 ≤ N)
    (hcomp : ∀ R0 : Fin m → Mat K (N + 1),
      execGenProg prog (Mat.jordanShift K N) R0 outIdx =
        R0 outIdx + KAlg.evalUnivar f (Mat.jordanShift K N)) :
    KAlg.coeff f N = 0 := by
  rcases exists_good_unwrapped prog N (by omega) with ⟨R0, hgood, hzero_N⟩
  let a0 : Fin (N + 1) := ⟨0, Nat.zero_lt_succ N⟩
  let bN : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
  have habN : bN.val = a0.val + N := by simp [a0, bN]
  have hconst := pullZ_slice_const (d := N) (by omega)
    (p1 := []) (mid := prog) (p2 := []) (by simp) hgood habN
    (by
      intro q1 ins q2 hq
      have hq_le : genAccessCount q1 ≤ genAccessCount prog := by
        have h1 := genAccessCount_append q1 (ins :: q2)
        rw [hq] at h1; omega
      simp only [List.nil_append, id, a0, bN]
      omega)
    (by intro hN1; omega)
  simp only [List.nil_append] at hconst
  have hZ0 : pullZ ([] : List (GenInstr K m)) R0 a0 bN = (fun _ => 0) := by
    funext r
    change R0 r a0 bN = 0
    exact hzero_N r a0 bN (by simp [a0, bN])
  rw [hZ0] at hconst
  have hend0 : execGenProg prog (Mat.jordanShift K N) R0 outIdx a0 bN = 0 := by
    have h1 := congrFun (linExec_inv_right prog (fun _ => 0)
      (fun r => execGenProg prog (Mat.jordanShift K N) R0 r a0 bN)) outIdx
    change linExec prog (fun _ => 0) (pullZ prog R0 a0 bN) outIdx = _ at h1
    rw [hconst, linExec_zero] at h1
    exact h1.symm
  have hout := congrFun (congrFun (hcomp R0) a0) bN
  rw [hend0] at hout
  have hR0_0 : R0 outIdx a0 bN = 0 := hzero_N outIdx a0 bN (by simp [a0, bN])
  have hev : KAlg.evalUnivar f (Mat.jordanShift K N) a0 bN = KAlg.coeff f N :=
    Mat.jordanShift_evalUnivar_corner N f
  simp only [Mat.add_apply, hR0_0, CRing.zero_add, hev] at hout
  exact hout.symm

end Barrier
end CatalyticN12

