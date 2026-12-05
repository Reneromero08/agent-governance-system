-- SPDX-License-Identifier: Apache-2.0
import CatalyticN12.Barrier

/-!
# Theorem A: Multiplicative / Controlled Access & Multiplicative Output Barrier (`CatalyticN12.MulBarrier`)

Proves unconditional barriers over ANY commutative unital base ring `K` and ANY associative
(non-commutative, NO `mul_comm`!) `K`-algebra `A` for clean catalytic register programs equipped
with **multiplicative / controlled input accesses** of the general bilinear form:
  `R_i ← R_i + ∑_k p_k(R_{≠i}) * X * q_k(R_{≠i})`
and passive multiplicative output accesses:
  `O ← O + ∑_k p_k(R) * X * q_k(R)`.

Main results:
1. Exact semantics-preserving compilation into standard additive-access programs (`GenInstr` /
   `PassInstr`) using 1 fresh catalytic register `T` (`Fin.last m`), consuming exactly `2`
   additive accesses per multiplicative access (and `1` per ordinary additive access) while
   restoring `T` to its ARBITRARY initial value `T0`.
2. **`mulAccess_passive_barrier_universal`**: Any clean passive multiplicative-access program
   with `t` accesses computing `O ← O + f(X)` satisfies `coeff f N = 0` for all `N ≥ max(2, 2t)`
   (hence `deg f ≤ 2t - 1` unconditionally, independent of register count `m` and degree).
3. **`mulAccess_passive_regMulOutput_barrier`**: Register-weighted multiplicative output
   `O ← O + (R0 bIdx) * (c • X^N)` satisfies `c = 0` for all `N ≥ max(2, 2t)` (non-vacuously
   proved via syntactic register shift `R_b ↦ 1 + R_b`).
4. **`mulAccess_nonpassive_pure_power_barrier_universal`**: Even dropping passivity, any clean
   general multiplicative-access program with `t` accesses computing `O ← O + c0 • 1 + c • X^N`
   satisfies `c = 0` for all `N ≥ max(2, 2t)`.
5. Non-vacuity & sharpness checks: `t = 1` achieves `X^1` and CANNOT reach `X^2` (sharp at `t = 1`);
   `t = 2` CANNOT reach `X^4`.
-/

namespace CatalyticN12
namespace MulBarrier

universe u v

-- =========================================================================
-- 1. Polynomial Combinators on `NCPoly K m`
-- =========================================================================

section PolyOps

variable {K : Type u} [CRing K]

theorem evalWord_append {A : Type v} [NRing A] {m : Nat}
    (w1 w2 : List (Fin m)) (regs : Fin m → A) :
    NCPoly.evalWord (w1 ++ w2) regs =
      NCPoly.evalWord w1 regs * NCPoly.evalWord w2 regs := by
  induction w1 with
  | nil => simp [NCPoly.evalWord, NRing.one_mul]
  | cons a ws ih => simp [NCPoly.evalWord, ih, NRing.mul_assoc]

theorem evalWord_upd_not_mem {A : Type v} [NRing A] {m : Nat}
    {i : Fin m} {w : List (Fin m)} (h : i ∉ w) (regs : Fin m → A) (v : A) :
    NCPoly.evalWord w (upd regs i v) = NCPoly.evalWord w regs := by
  induction w with
  | nil => rfl
  | cons a ws ih =>
    have hne : a ≠ i := fun heq => h (by subst heq; exact List.Mem.head ws)
    have hws : i ∉ ws := fun hmem => h (List.Mem.tail a hmem)
    simp only [NCPoly.evalWord, upd_ne regs v hne, ih hws]

theorem evalPoly_upd_noVar {A : Type v} [KAlg K A] {m : Nat}
    {i : Fin m} {p : NCPoly K m} (h : NCPoly.NoVar i p) (regs : Fin m → A) (v : A) :
    NCPoly.evalPoly p (upd regs i v) = NCPoly.evalPoly p regs := by
  induction p with
  | nil => rfl
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    have hw : i ∉ w := h (c, w) (List.Mem.head ps)
    have hps : NCPoly.NoVar i ps := fun t ht => h t (List.Mem.tail (c, w) ht)
    simp only [NCPoly.evalPoly, evalWord_upd_not_mem hw, ih hps]

theorem evalPoly_append {A : Type v} [KAlg K A] {m : Nat}
    (p q : NCPoly K m) (regs : Fin m → A) :
    NCPoly.evalPoly (p ++ q) regs = NCPoly.evalPoly p regs + NCPoly.evalPoly q regs := by
  induction p with
  | nil => simp [NCPoly.evalPoly, NRing.zero_add]
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [List.cons_append, NCPoly.evalPoly, ih, NRing.add_assoc]

omit [CRing K] in
theorem noVar_append {m : Nat} {i : Fin m} {p q : NCPoly K m}
    (hp : NCPoly.NoVar i p) (hq : NCPoly.NoVar i q) : NCPoly.NoVar i (p ++ q) := by
  intro t ht
  rw [List.mem_append] at ht
  rcases ht with h1 | h2
  · exact hp t h1
  · exact hq t h2

/-- Lift a polynomial from `Fin m` to `Fin (m + 1)` via `Fin.castSucc` (leaving `Fin.last m` fresh). -/
def liftPoly {m : Nat} (p : NCPoly K m) : NCPoly K (m + 1) :=
  p.map (fun cw => (cw.1, cw.2.map Fin.castSucc))

theorem evalWord_lift {A : Type v} [NRing A] {m : Nat}
    (w : List (Fin m)) (regs : Fin (m + 1) → A) :
    NCPoly.evalWord (w.map Fin.castSucc) regs =
      NCPoly.evalWord w (fun r => regs r.castSucc) := by
  induction w with
  | nil => rfl
  | cons a ws ih => simp [NCPoly.evalWord, ih]

theorem evalPoly_lift {A : Type v} [KAlg K A] {m : Nat}
    (p : NCPoly K m) (regs : Fin (m + 1) → A) :
    NCPoly.evalPoly (liftPoly p) regs =
      NCPoly.evalPoly p (fun r => regs r.castSucc) := by
  induction p with
  | nil => rfl
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [liftPoly, List.map_cons, NCPoly.evalPoly, evalWord_lift]
    exact congrArg (KAlg.act c (NCPoly.evalWord w (fun r => regs r.castSucc)) + ·) ih

omit [CRing K] in
theorem noVar_lift {m : Nat} {i : Fin m} {p : NCPoly K m} (h : NCPoly.NoVar i p) :
    NCPoly.NoVar i.castSucc (liftPoly p) := by
  intro t ht
  simp only [liftPoly, List.mem_map] at ht
  rcases ht with ⟨⟨c, w⟩, hmem, rfl⟩
  intro hIn
  simp only [List.mem_map] at hIn
  rcases hIn with ⟨a, ha, heq⟩
  have hai : a = i := Fin.ext (by
    have hv := congrArg Fin.val heq
    simpa using hv)
  subst hai
  exact h (c, w) hmem ha

omit [CRing K] in
theorem noVar_lift_last {m : Nat} (p : NCPoly K m) :
    NCPoly.NoVar (Fin.last m) (liftPoly p) := by
  intro t ht
  simp only [liftPoly, List.mem_map] at ht
  rcases ht with ⟨⟨c, w⟩, _, rfl⟩
  intro hIn
  simp only [List.mem_map] at hIn
  rcases hIn with ⟨a, _, heq⟩
  have hv := congrArg Fin.val heq
  have hlt := a.isLt
  simp only [Fin.val_castSucc, Fin.val_last] at hv
  omega

/-- Negate every scalar coefficient of `p`. -/
def negPoly {m : Nat} (p : NCPoly K m) : NCPoly K m :=
  p.map (fun cw => (-cw.1, cw.2))

theorem evalPoly_neg {A : Type v} [KAlg K A] {m : Nat}
    (p : NCPoly K m) (regs : Fin m → A) :
    NCPoly.evalPoly (negPoly p) regs = -(NCPoly.evalPoly p regs) := by
  induction p with
  | nil => simp [negPoly, NCPoly.evalPoly]
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [negPoly, List.map_cons, NCPoly.evalPoly, KAlg.neg_smul, NRing.neg_add_rev]
    exact congrArg (-(KAlg.act c (NCPoly.evalWord w regs)) + ·) ih

theorem noVar_neg {m : Nat} {i : Fin m} {p : NCPoly K m} (h : NCPoly.NoVar i p) :
    NCPoly.NoVar i (negPoly p) := by
  intro t ht
  simp only [negPoly, List.mem_map] at ht
  rcases ht with ⟨cw, hmem, rfl⟩
  exact h cw hmem

/-- Left-multiply a polynomial `q` by a single term `(c, w)`. -/
def mulTermPoly {m : Nat} (c : K) (w : List (Fin m)) (q : NCPoly K m) : NCPoly K m :=
  q.map (fun cw => (c * cw.1, w ++ cw.2))

theorem evalPoly_mulTerm {A : Type v} [KAlg K A] {m : Nat}
    (c : K) (w : List (Fin m)) (q : NCPoly K m) (regs : Fin m → A) :
    NCPoly.evalPoly (mulTermPoly c w q) regs =
      KAlg.act c (NCPoly.evalWord w regs) * NCPoly.evalPoly q regs := by
  induction q with
  | nil => simp [mulTermPoly, NCPoly.evalPoly]
  | cons term qs ih =>
    rcases term with ⟨c2, w2⟩
    simp only [mulTermPoly, List.map_cons, NCPoly.evalPoly, evalWord_append,
      NRing.left_distrib]
    have hhead : KAlg.act (c * c2) (NCPoly.evalWord w regs * NCPoly.evalWord w2 regs) =
        KAlg.act c (NCPoly.evalWord w regs) * KAlg.act c2 (NCPoly.evalWord w2 regs) := by
      dsimp only [KAlg.act]
      rw [KAlg.smul_mul_left, KAlg.smul_mul_right, ← KAlg.mul_smul]
    rw [hhead]
    exact congrArg (_ + ·) ih

theorem noVar_mulTerm {m : Nat} {i : Fin m} (c : K) {w : List (Fin m)} {q : NCPoly K m}
    (hw : i ∉ w) (hq : NCPoly.NoVar i q) : NCPoly.NoVar i (mulTermPoly c w q) := by
  intro t ht
  simp only [mulTermPoly, List.mem_map] at ht
  rcases ht with ⟨⟨c2, w2⟩, hmem, rfl⟩
  intro hIn
  rw [List.mem_append] at hIn
  rcases hIn with h1 | h2
  · exact hw h1
  · exact hq (c2, w2) hmem h2

/-- Distributive product of two `NCPoly K m`. -/
def mulPoly {m : Nat} (p q : NCPoly K m) : NCPoly K m :=
  match p with
  | [] => []
  | (c, w) :: ps => mulTermPoly c w q ++ mulPoly ps q

theorem evalPoly_mul {A : Type v} [KAlg K A] {m : Nat}
    (p q : NCPoly K m) (regs : Fin m → A) :
    NCPoly.evalPoly (mulPoly p q) regs =
      NCPoly.evalPoly p regs * NCPoly.evalPoly q regs := by
  induction p with
  | nil => simp [mulPoly, NCPoly.evalPoly]
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [mulPoly, evalPoly_append, evalPoly_mulTerm, ih, NCPoly.evalPoly, NRing.right_distrib]

theorem noVar_mul {m : Nat} {i : Fin m} {p q : NCPoly K m}
    (hp : NCPoly.NoVar i p) (hq : NCPoly.NoVar i q) : NCPoly.NoVar i (mulPoly p q) := by
  induction p with
  | nil => intro t ht; cases ht
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    have hw : i ∉ w := hp (c, w) (List.Mem.head ps)
    have hps : NCPoly.NoVar i ps := fun t ht => hp t (List.Mem.tail (c, w) ht)
    exact noVar_append (noVar_mulTerm c hw hq) (ih hps)

/-- Single variable polynomial `1 • r`. -/
def polyVar (K : Type u) [CRing K] {m : Nat} (r : Fin m) : NCPoly K m := [(1, [r])]

theorem evalPoly_polyVar {A : Type v} [KAlg K A] {m : Nat}
    (r : Fin m) (regs : Fin m → A) :
    NCPoly.evalPoly (polyVar K r) regs = regs r := by
  simp [polyVar, NCPoly.evalPoly, NCPoly.evalWord, KAlg.one_smul, NRing.mul_one]

theorem noVar_polyVar {m : Nat} {i r : Fin m} (h : i ≠ r) :
    NCPoly.NoVar i (polyVar K r) := by
  intro t ht
  simp only [polyVar, List.mem_singleton] at ht
  subst ht
  intro hIn
  simp only [List.mem_singleton] at hIn
  exact h hIn

/-- Evaluate a bilinear-in-`X` sum `∑_{(p, q) ∈ terms} p(regs) * X * q(regs)`. -/
def evalBilinear {A : Type v} [KAlg K A] {m : Nat}
    (terms : List (NCPoly K m × NCPoly K m)) (X : A) (regs : Fin m → A) : A :=
  match terms with
  | [] => 0
  | (p, q) :: ts =>
    NCPoly.evalPoly p regs * X * NCPoly.evalPoly q regs + evalBilinear ts X regs

theorem evalBilinear_add_X {A : Type v} [KAlg K A] {m : Nat}
    (terms : List (NCPoly K m × NCPoly K m)) (X1 X2 : A) (regs : Fin m → A) :
    evalBilinear terms (X1 + X2) regs =
      evalBilinear terms X1 regs + evalBilinear terms X2 regs := by
  induction terms with
  | nil => simp [evalBilinear]
  | cons pq ts ih =>
    rcases pq with ⟨p, q⟩
    simp only [evalBilinear, NRing.left_distrib, NRing.right_distrib, ih]
    let a := NCPoly.evalPoly p regs * X1 * NCPoly.evalPoly q regs
    let b := NCPoly.evalPoly p regs * X2 * NCPoly.evalPoly q regs
    let c := evalBilinear ts X1 regs
    let d := evalBilinear ts X2 regs
    change (a + b) + (c + d) = (a + c) + (b + d)
    calc
      (a + b) + (c + d) = ((a + b) + c) + d := (NRing.add_assoc (a + b) c d).symm
      _ = (a + (b + c)) + d := by rw [NRing.add_assoc a b c]
      _ = (a + (c + b)) + d := by rw [NRing.add_comm b c]
      _ = ((a + c) + b) + d := by rw [← NRing.add_assoc a c b]
      _ = (a + c) + (b + d) := NRing.add_assoc (a + c) b d

theorem evalBilinear_upd_noVar {A : Type v} [KAlg K A] {m : Nat}
    {i : Fin m} {terms : List (NCPoly K m × NCPoly K m)}
    (h : ∀ pq ∈ terms, NCPoly.NoVar i pq.1 ∧ NCPoly.NoVar i pq.2)
    (X : A) (regs : Fin m → A) (v : A) :
    evalBilinear terms X (upd regs i v) = evalBilinear terms X regs := by
  induction terms with
  | nil => rfl
  | cons pq ts ih =>
    rcases pq with ⟨p, q⟩
    have hpq := h (p, q) (List.Mem.head ts)
    have hts : ∀ t ∈ ts, NCPoly.NoVar i t.1 ∧ NCPoly.NoVar i t.2 :=
      fun t ht => h t (List.Mem.tail (p, q) ht)
    simp only [evalBilinear, evalPoly_upd_noVar hpq.1, evalPoly_upd_noVar hpq.2, ih hts]

/-- Compile `∑_{(p,q)} p(R) * T * q(R)` into a single `NCPoly K (m + 1)` using `T = Fin.last m`. -/
def bilinearPolyT {m : Nat} (terms : List (NCPoly K m × NCPoly K m)) : NCPoly K (m + 1) :=
  match terms with
  | [] => []
  | (p, q) :: ts =>
    mulPoly (mulPoly (liftPoly p) (polyVar K (Fin.last m))) (liftPoly q) ++ bilinearPolyT ts

theorem evalPoly_bilinearPolyT {A : Type v} [KAlg K A] {m : Nat}
    (terms : List (NCPoly K m × NCPoly K m)) (regs : Fin (m + 1) → A) :
    NCPoly.evalPoly (bilinearPolyT terms) regs =
      evalBilinear terms (regs (Fin.last m)) (fun r => regs r.castSucc) := by
  induction terms with
  | nil => rfl
  | cons pq ts ih =>
    rcases pq with ⟨p, q⟩
    simp only [bilinearPolyT, evalPoly_append, evalPoly_mul, evalPoly_lift, evalPoly_polyVar,
      ih, evalBilinear]

theorem noVar_bilinearPolyT {m : Nat} {i : Fin m}
    {terms : List (NCPoly K m × NCPoly K m)}
    (h : ∀ pq ∈ terms, NCPoly.NoVar i pq.1 ∧ NCPoly.NoVar i pq.2) :
    NCPoly.NoVar i.castSucc (bilinearPolyT terms) := by
  induction terms with
  | nil => intro t ht; cases ht
  | cons pq ts ih =>
    rcases pq with ⟨p, q⟩
    have hpq := h (p, q) (List.Mem.head ts)
    have hts : ∀ t ∈ ts, NCPoly.NoVar i t.1 ∧ NCPoly.NoVar i t.2 :=
      fun t ht => h t (List.Mem.tail (p, q) ht)
    have hne : i.castSucc ≠ Fin.last m := by
      intro heq
      have hv := congrArg Fin.val heq
      have hlt := i.isLt
      simp only [Fin.val_castSucc, Fin.val_last] at hv
      omega
    exact noVar_append
      (noVar_mul (noVar_mul (noVar_lift hpq.1) (noVar_polyVar hne)) (noVar_lift hpq.2))
      (ih hts)

end PolyOps

-- =========================================================================
-- 2. General (Non-Passive) Multiplicative-Access Programs & Compilation
-- =========================================================================

section MulGen

variable {K : Type u} [CRing K]

/-- General (possibly NON-PASSIVE) register instruction with multiplicative/controlled accesses. -/
inductive MulGenInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (p : NCPoly K m) (hNoVar : NCPoly.NoVar i p)
  | addAccess (i : Fin m) (lam : K)
  | mulAccess (i : Fin m) (terms : List (NCPoly K m × NCPoly K m))
      (hNoVar : ∀ pq ∈ terms, NCPoly.NoVar i pq.1 ∧ NCPoly.NoVar i pq.2)

/-- User-level input access count (each additive or multiplicative access counts as `1`). -/
def mulGenAccessCount {m : Nat} : List (MulGenInstr K m) → Nat
  | [] => 0
  | MulGenInstr.shear _ _ _ :: rest => mulGenAccessCount rest
  | MulGenInstr.addAccess _ _ :: rest => 1 + mulGenAccessCount rest
  | MulGenInstr.mulAccess _ _ _ :: rest => 1 + mulGenAccessCount rest

/-- Compiled additive-access cost (`1` per additive access, `2` per multiplicative access). -/
def mulGenCompiledCost {m : Nat} : List (MulGenInstr K m) → Nat
  | [] => 0
  | MulGenInstr.shear _ _ _ :: rest => mulGenCompiledCost rest
  | MulGenInstr.addAccess _ _ :: rest => 1 + mulGenCompiledCost rest
  | MulGenInstr.mulAccess _ _ _ :: rest => 2 + mulGenCompiledCost rest

omit [CRing K] in
theorem mulGenCompiledCost_le_two_mul {m : Nat} (prog : List (MulGenInstr K m)) :
    mulGenCompiledCost prog ≤ 2 * mulGenAccessCount prog := by
  induction prog with
  | nil => exact Nat.le_refl 0
  | cons ins rest ih =>
    cases ins <;> simp [mulGenCompiledCost, mulGenAccessCount] <;> omega

/-- Execute one `MulGenInstr` in ANY associative `K`-algebra `A`. -/
def execMulGenInstr {A : Type v} [KAlg K A] {m : Nat}
    (ins : MulGenInstr K m) (X : A) (regs : Fin m → A) : Fin m → A :=
  match ins with
  | MulGenInstr.shear i p _ => upd regs i (regs i + NCPoly.evalPoly p regs)
  | MulGenInstr.addAccess i lam => upd regs i (regs i + KAlg.act lam X)
  | MulGenInstr.mulAccess i terms _ => upd regs i (regs i + evalBilinear terms X regs)

/-- Execute a `MulGenInstr` program in ANY associative `K`-algebra `A`. -/
def execMulGenProg {A : Type v} [KAlg K A] {m : Nat}
    (prog : List (MulGenInstr K m)) (X : A) (regs : Fin m → A) : Fin m → A :=
  match prog with
  | [] => regs
  | ins :: rest => execMulGenProg rest X (execMulGenInstr ins X regs)

/-- Extend `regs : Fin m → A` with a fresh catalytic register `T0 : A` at `Fin.last m`. -/
def snocReg {A : Type v} {m : Nat} (regs : Fin m → A) (T0 : A) : Fin (m + 1) → A :=
  fun j => if h : j.val < m then regs ⟨j.val, h⟩ else T0

@[simp] theorem snocReg_castSucc {A : Type v} {m : Nat} (regs : Fin m → A) (T0 : A) (r : Fin m) :
    snocReg regs T0 r.castSucc = regs r := by
  simp [snocReg, r.isLt]

@[simp] theorem snocReg_last {A : Type v} {m : Nat} (regs : Fin m → A) (T0 : A) :
    snocReg regs T0 (Fin.last m) = T0 := by
  simp [snocReg]

theorem upd_snocReg_castSucc {A : Type v} {m : Nat} (regs : Fin m → A) (T0 : A)
    (i : Fin m) (v : A) :
    upd (snocReg regs T0) i.castSucc v = snocReg (upd regs i v) T0 := by
  funext j
  by_cases hj : j.val < m
  · let j' : Fin m := ⟨j.val, hj⟩
    have hjeq : j = j'.castSucc := Fin.ext rfl
    rw [hjeq, snocReg_castSucc]
    by_cases hji : j' = i
    · subst hji; simp [upd_same]
    · have hne : j'.castSucc ≠ i.castSucc := fun h => hji (Fin.ext (by
        have hv := congrArg Fin.val h; simpa using hv))
      simp [upd_ne, hji, hne]
  · have hjl : j = Fin.last m := Fin.ext (by have := j.isLt; simp; omega)
    subst hjl
    have hne : Fin.last m ≠ i.castSucc := by
      intro h; have hv := congrArg Fin.val h; have := i.isLt; simp at hv; omega
    simp [upd_ne, hne]

theorem upd_snocReg_last {A : Type v} {m : Nat} (regs : Fin m → A) (T0 T1 : A) :
    upd (snocReg regs T0) (Fin.last m) T1 = snocReg regs T1 := by
  funext j
  by_cases hj : j.val < m
  · let j' : Fin m := ⟨j.val, hj⟩
    have hjeq : j = j'.castSucc := Fin.ext rfl
    have hne : j'.castSucc ≠ Fin.last m := by
      intro h; have hv := congrArg Fin.val h; have := j'.isLt; simp at hv; omega
    rw [hjeq, upd_ne _ _ hne, snocReg_castSucc, snocReg_castSucc]
  · have hjl : j = Fin.last m := Fin.ext (by have := j.isLt; simp; omega)
    subst hjl
    simp [upd_same]

/-- Compile a single `MulGenInstr K m` into additive-access `GenInstr K (m + 1)`. -/
def compileMulGenInstr {m : Nat} (ins : MulGenInstr K m) : List (GenInstr K (m + 1)) :=
  match ins with
  | MulGenInstr.shear i p h =>
    [GenInstr.shear i.castSucc (liftPoly p) (noVar_lift h)]
  | MulGenInstr.addAccess i lam =>
    [GenInstr.access i.castSucc lam]
  | MulGenInstr.mulAccess i terms h =>
    [ GenInstr.shear i.castSucc (negPoly (bilinearPolyT terms))
        (noVar_neg (noVar_bilinearPolyT h)),
      GenInstr.access (Fin.last m) (1 : K),
      GenInstr.shear i.castSucc (bilinearPolyT terms)
        (noVar_bilinearPolyT h),
      GenInstr.access (Fin.last m) (-(1 : K)) ]

/-- Compile an entire `MulGenInstr K m` program into `GenInstr K (m + 1)`. -/
def compileMulGenProg {m : Nat} : List (MulGenInstr K m) → List (GenInstr K (m + 1))
  | [] => []
  | ins :: rest => compileMulGenInstr ins ++ compileMulGenProg rest

theorem compileMulGenProg_accessCount {m : Nat} (prog : List (MulGenInstr K m)) :
    genAccessCount (compileMulGenProg prog) = mulGenCompiledCost prog := by
  induction prog with
  | nil => rfl
  | cons ins rest ih =>
    cases ins with
    | shear i p h =>
      simp [compileMulGenProg, compileMulGenInstr, genAccessCount, mulGenCompiledCost, ih]
    | addAccess i lam =>
      simp [compileMulGenProg, compileMulGenInstr, genAccessCount, mulGenCompiledCost, ih]
    | mulAccess i terms h =>
      simp only [compileMulGenProg, compileMulGenInstr, genAccessCount_append,
        genAccessCount, mulGenCompiledCost, ih]

/-- Exact semantics-preserving single-instruction compilation lemma (for ARBITRARY `T0 : A`!). -/
theorem exec_compileMulGenInstr {A : Type v} [KAlg K A] {m : Nat}
    (ins : MulGenInstr K m) (X : A) (regs : Fin m → A) (T0 : A) :
    execGenProg (compileMulGenInstr ins) X (snocReg regs T0) =
      snocReg (execMulGenInstr ins X regs) T0 := by
  cases ins with
  | shear i p h =>
    simp only [compileMulGenInstr, execGenProg, execGenInstr, execMulGenInstr,
      evalPoly_lift, snocReg_castSucc, upd_snocReg_castSucc]
  | addAccess i lam =>
    simp only [compileMulGenInstr, execGenProg, execGenInstr, execMulGenInstr,
      snocReg_castSucc, upd_snocReg_castSucc]
  | mulAccess i terms h =>
    simp only [compileMulGenInstr, execGenProg, execGenInstr, execMulGenInstr]
    rw [evalPoly_neg, evalPoly_bilinearPolyT]
    simp only [snocReg_castSucc, snocReg_last, upd_snocReg_castSucc, upd_snocReg_last]
    rw [evalPoly_bilinearPolyT]
    simp only [snocReg_castSucc, snocReg_last]
    have hact1 : KAlg.act (1 : K) X = X := KAlg.one_smul X
    have hactm1 : KAlg.act (-(1 : K)) X = -X := by
      rw [KAlg.neg_smul, hact1]
    rw [hact1, hactm1, evalBilinear_upd_noVar h, evalBilinear_add_X]
    -- Simplify `T0 + X + (-X) = T0` and `R_i + (-B(T0)) + (B(T0) + B(X)) = R_i + B(X)`
    have hT : (T0 + X) + (-X) = T0 := by
      rw [NRing.add_assoc, NRing.add_neg, NRing.add_zero]
    rw [hT]
    congr 1
    funext j
    by_cases hji : j = i
    · subst hji
      simp only [upd_same]
      let u := regs j
      let b0 := evalBilinear terms T0 regs
      let bx := evalBilinear terms X regs
      change (u + -b0) + (b0 + bx) = u + bx
      calc
        (u + -b0) + (b0 + bx) = ((u + -b0) + b0) + bx := (NRing.add_assoc (u + -b0) b0 bx).symm
        _ = (u + (-b0 + b0)) + bx := by rw [NRing.add_assoc u (-b0) b0]
        _ = u + bx := by rw [NRing.neg_add, NRing.add_zero]
    · simp only [upd_ne _ _ hji]

/-- Exact semantics-preserving whole-program compilation theorem for `MulGenInstr`. -/
theorem exec_compileMulGenProg {A : Type v} [KAlg K A] {m : Nat}
    (prog : List (MulGenInstr K m)) (X : A) (regs : Fin m → A) (T0 : A) :
    execGenProg (compileMulGenProg prog) X (snocReg regs T0) =
      snocReg (execMulGenProg prog X regs) T0 := by
  induction prog generalizing regs with
  | nil => rfl
  | cons ins rest ih =>
    simp only [compileMulGenProg, execGenProg_append, exec_compileMulGenInstr, execMulGenProg]
    exact ih (execMulGenInstr ins X regs)

/-- **THEOREM A2 (Unconditional Non-Passive Multiplicative-Access Pure-Power Barrier).**
    EVEN WITHOUT PASSIVITY, any clean general multiplicative-access register program computing
    `O ← O + c0 • 1 + c • X^N` across all associative `K`-algebras satisfies `c = 0` for
    EVERY `N ≥ 2` with `mulGenCompiledCost prog ≤ N` (in particular, `N ≥ max(2, 2t)`). -/
theorem mulAccess_nonpassive_pure_power_barrier_universal {m N : Nat}
    (prog : List (MulGenInstr K m)) (outIdx : Fin m) (c0 c : K)
    (hN2 : 2 ≤ N) (hNt : mulGenCompiledCost prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A),
      (∀ r, r ≠ outIdx → execMulGenProg prog X R0 r = R0 r) ∧
      execMulGenProg prog X R0 outIdx =
        R0 outIdx + KAlg.act c0 1 + KAlg.act c (NRing.npow X N)) :
    c = 0 := by
  have hacc : genAccessCount (compileMulGenProg prog) ≤ N := by
    rw [compileMulGenProg_accessCount]; exact hNt
  apply Barrier.nonpassive_nc_pure_power_barrier_universal
    (compileMulGenProg prog) outIdx.castSucc c0 c hN2 hacc
  intro A _ X R0_ext
  let R0 : Fin m → A := fun r => R0_ext r.castSucc
  let T0 : A := R0_ext (Fin.last m)
  have hsnoc : snocReg R0 T0 = R0_ext := by
    funext j
    by_cases hj : j.val < m
    · let j' : Fin m := ⟨j.val, hj⟩
      have hjeq : j = j'.castSucc := Fin.ext rfl
      rw [hjeq, snocReg_castSucc]
    · have hjl : j = Fin.last m := Fin.ext (by have := j.isLt; simp; omega)
      subst hjl; exact snocReg_last R0 T0
  rw [← hsnoc, exec_compileMulGenProg]
  have hcl := hclean A X R0
  constructor
  · intro r hr
    by_cases hrm : r.val < m
    · let r' : Fin m := ⟨r.val, hrm⟩
      have hreq : r = r'.castSucc := Fin.ext rfl
      rw [hreq, snocReg_castSucc, snocReg_castSucc]
      have hne : r' ≠ outIdx := fun h => hr (by rw [hreq, h])
      exact hcl.1 r' hne
    · have hrl : r = Fin.last m := Fin.ext (by have := r.isLt; simp; omega)
      subst hrl
      simp only [snocReg_last]
  · simp only [snocReg_castSucc]
    exact hcl.2

/-- Corollary stated directly in terms of user access count `t = mulGenAccessCount prog`:
    `N ≥ max(2, 2t)` forces `c = 0` (`N ≤ 2t - 1`). -/
theorem mulAccess_nonpassive_pure_power_barrier_2t {m N : Nat}
    (prog : List (MulGenInstr K m)) (outIdx : Fin m) (c0 c : K)
    (hN2 : 2 ≤ N) (hN2t : 2 * mulGenAccessCount prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A),
      (∀ r, r ≠ outIdx → execMulGenProg prog X R0 r = R0 r) ∧
      execMulGenProg prog X R0 outIdx =
        R0 outIdx + KAlg.act c0 1 + KAlg.act c (NRing.npow X N)) :
    c = 0 :=
  mulAccess_nonpassive_pure_power_barrier_universal prog outIdx c0 c hN2
    (Nat.le_trans (mulGenCompiledCost_le_two_mul prog) hN2t) hclean

end MulGen

-- =========================================================================
-- 3. Passive Multiplicative-Access Programs & Compilation
-- =========================================================================

section MulPass

variable {K : Type u} [CRing K]

/-- Passive-output register instruction with multiplicative/controlled accesses. -/
inductive MulPassInstr (K : Type u) (m : Nat) where
  | shear (i : Fin m) (p : NCPoly K m) (hNoVar : NCPoly.NoVar i p)
  | addAccessWork (i : Fin m) (lam : K)
  | addAccessOut (lam : K)
  | mulAccessWork (i : Fin m) (terms : List (NCPoly K m × NCPoly K m))
      (hNoVar : ∀ pq ∈ terms, NCPoly.NoVar i pq.1 ∧ NCPoly.NoVar i pq.2)
  | mulAccessOut (terms : List (NCPoly K m × NCPoly K m))
  | output (f : NCPoly K m)

/-- User-level input access count (each additive or multiplicative access counts as `1`). -/
def mulPassAccessCount {m : Nat} : List (MulPassInstr K m) → Nat
  | [] => 0
  | MulPassInstr.shear _ _ _ :: rest => mulPassAccessCount rest
  | MulPassInstr.addAccessWork _ _ :: rest => 1 + mulPassAccessCount rest
  | MulPassInstr.addAccessOut _ :: rest => 1 + mulPassAccessCount rest
  | MulPassInstr.mulAccessWork _ _ _ :: rest => 1 + mulPassAccessCount rest
  | MulPassInstr.mulAccessOut _ :: rest => 1 + mulPassAccessCount rest
  | MulPassInstr.output _ :: rest => mulPassAccessCount rest

/-- Compiled additive-access cost (`1` per additive access, `2` per multiplicative access). -/
def mulPassCompiledCost {m : Nat} : List (MulPassInstr K m) → Nat
  | [] => 0
  | MulPassInstr.shear _ _ _ :: rest => mulPassCompiledCost rest
  | MulPassInstr.addAccessWork _ _ :: rest => 1 + mulPassCompiledCost rest
  | MulPassInstr.addAccessOut _ :: rest => 1 + mulPassCompiledCost rest
  | MulPassInstr.mulAccessWork _ _ _ :: rest => 2 + mulPassCompiledCost rest
  | MulPassInstr.mulAccessOut _ :: rest => 2 + mulPassCompiledCost rest
  | MulPassInstr.output _ :: rest => mulPassCompiledCost rest

omit [CRing K] in
theorem mulPassCompiledCost_le_two_mul {m : Nat} (prog : List (MulPassInstr K m)) :
    mulPassCompiledCost prog ≤ 2 * mulPassAccessCount prog := by
  induction prog with
  | nil => exact Nat.le_refl 0
  | cons ins rest ih =>
    cases ins <;> simp [mulPassCompiledCost, mulPassAccessCount] <;> omega

/-- Execute one `MulPassInstr` in ANY associative `K`-algebra `A`. -/
def execMulPassInstr {A : Type v} [KAlg K A] {m : Nat}
    (ins : MulPassInstr K m) (X : A) (st : (Fin m → A) × A) : (Fin m → A) × A :=
  match ins with
  | MulPassInstr.shear i p _ => (upd st.1 i (st.1 i + NCPoly.evalPoly p st.1), st.2)
  | MulPassInstr.addAccessWork i lam => (upd st.1 i (st.1 i + KAlg.act lam X), st.2)
  | MulPassInstr.addAccessOut lam => (st.1, st.2 + KAlg.act lam X)
  | MulPassInstr.mulAccessWork i terms _ =>
    (upd st.1 i (st.1 i + evalBilinear terms X st.1), st.2)
  | MulPassInstr.mulAccessOut terms =>
    (st.1, st.2 + evalBilinear terms X st.1)
  | MulPassInstr.output f => (st.1, st.2 + NCPoly.evalPoly f st.1)

/-- Execute a `MulPassInstr` program in ANY associative `K`-algebra `A`. -/
def execMulPassProg {A : Type v} [KAlg K A] {m : Nat}
    (prog : List (MulPassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) : (Fin m → A) × A :=
  match prog with
  | [] => (R0, O0)
  | ins :: rest =>
    let st' := execMulPassInstr ins X (R0, O0)
    execMulPassProg rest X st'.1 st'.2

/-- Compile one `MulPassInstr K m` into standard additive `PassInstr K (m + 1)`. -/
def compileMulPassInstr {m : Nat} (ins : MulPassInstr K m) : List (PassInstr K (m + 1)) :=
  match ins with
  | MulPassInstr.shear i p h =>
    [PassInstr.shear i.castSucc (liftPoly p) (noVar_lift h)]
  | MulPassInstr.addAccessWork i lam =>
    [PassInstr.accessWork i.castSucc lam]
  | MulPassInstr.addAccessOut lam =>
    [PassInstr.accessOut lam]
  | MulPassInstr.mulAccessWork i terms h =>
    [ PassInstr.shear i.castSucc (negPoly (bilinearPolyT terms))
        (noVar_neg (noVar_bilinearPolyT h)),
      PassInstr.accessWork (Fin.last m) (1 : K),
      PassInstr.shear i.castSucc (bilinearPolyT terms)
        (noVar_bilinearPolyT h),
      PassInstr.accessWork (Fin.last m) (-(1 : K)) ]
  | MulPassInstr.mulAccessOut terms =>
    [ PassInstr.output (negPoly (bilinearPolyT terms)),
      PassInstr.accessWork (Fin.last m) (1 : K),
      PassInstr.output (bilinearPolyT terms),
      PassInstr.accessWork (Fin.last m) (-(1 : K)) ]
  | MulPassInstr.output f =>
    [PassInstr.output (liftPoly f)]

/-- Compile an entire `MulPassInstr K m` program into `PassInstr K (m + 1)`. -/
def compileMulPassProg {m : Nat} : List (MulPassInstr K m) → List (PassInstr K (m + 1))
  | [] => []
  | ins :: rest => compileMulPassInstr ins ++ compileMulPassProg rest

omit [CRing K] in
theorem passAccessCount_append_local {m : Nat} (p1 p2 : List (PassInstr K m)) :
    passAccessCount (p1 ++ p2) = passAccessCount p1 + passAccessCount p2 := by
  induction p1 with
  | nil => simp [passAccessCount]
  | cons ins rest ih =>
    cases ins <;> simp [passAccessCount, ih] <;> omega

theorem execPassProg_append_local {A : Type v} [KAlg K A] {m : Nat}
    (p1 p2 : List (PassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) :
    execPassProg (p1 ++ p2) X R0 O0 =
      let st1 := execPassProg p1 X R0 O0
      execPassProg p2 X st1.1 st1.2 := by
  induction p1 generalizing R0 O0 with
  | nil => rfl
  | cons ins rest ih =>
    simp only [List.cons_append, execPassProg]
    exact ih _ _

theorem compileMulPassProg_accessCount {m : Nat} (prog : List (MulPassInstr K m)) :
    passAccessCount (compileMulPassProg prog) = mulPassCompiledCost prog := by
  induction prog with
  | nil => rfl
  | cons ins rest ih =>
    cases ins with
    | shear _ _ _ =>
      simp [compileMulPassProg, compileMulPassInstr, passAccessCount, mulPassCompiledCost, ih]
    | addAccessWork _ _ =>
      simp [compileMulPassProg, compileMulPassInstr, passAccessCount, mulPassCompiledCost, ih]
    | addAccessOut _ =>
      simp [compileMulPassProg, compileMulPassInstr, passAccessCount, mulPassCompiledCost, ih]
    | mulAccessWork _ _ _ =>
      simp only [compileMulPassProg, compileMulPassInstr, passAccessCount_append_local,
        passAccessCount, mulPassCompiledCost, ih]
    | mulAccessOut _ =>
      simp only [compileMulPassProg, compileMulPassInstr, passAccessCount_append_local,
        passAccessCount, mulPassCompiledCost, ih]
    | output _ =>
      simp [compileMulPassProg, compileMulPassInstr, passAccessCount, mulPassCompiledCost, ih]

theorem exec_compileMulPassInstr {A : Type v} [KAlg K A] {m : Nat}
    (ins : MulPassInstr K m) (X : A) (R0 : Fin m → A) (T0 O0 : A) :
    execPassProg (compileMulPassInstr ins) X (snocReg R0 T0) O0 =
      let st := execMulPassInstr ins X (R0, O0)
      (snocReg st.1 T0, st.2) := by
  cases ins with
  | shear i p h =>
    simp only [compileMulPassInstr, execPassProg, execPassInstr, execMulPassInstr,
      evalPoly_lift, snocReg_castSucc, upd_snocReg_castSucc]
  | addAccessWork i lam =>
    simp only [compileMulPassInstr, execPassProg, execPassInstr, execMulPassInstr,
      snocReg_castSucc, upd_snocReg_castSucc]
  | addAccessOut lam =>
    simp only [compileMulPassInstr, execPassProg, execPassInstr, execMulPassInstr]
  | output f =>
    simp only [compileMulPassInstr, execPassProg, execPassInstr, execMulPassInstr,
      evalPoly_lift, snocReg_castSucc]
  | mulAccessWork i terms h =>
    simp only [compileMulPassInstr, execPassProg, execPassInstr, execMulPassInstr]
    rw [evalPoly_neg, evalPoly_bilinearPolyT]
    simp only [snocReg_castSucc, snocReg_last, upd_snocReg_castSucc, upd_snocReg_last]
    rw [evalPoly_bilinearPolyT]
    simp only [snocReg_castSucc, snocReg_last]
    have hact1 : KAlg.act (1 : K) X = X := KAlg.one_smul X
    have hactm1 : KAlg.act (-(1 : K)) X = -X := by
      rw [KAlg.neg_smul, hact1]
    rw [hact1, hactm1, evalBilinear_upd_noVar h, evalBilinear_add_X]
    have hT : (T0 + X) + (-X) = T0 := by
      rw [NRing.add_assoc, NRing.add_neg, NRing.add_zero]
    rw [hT]
    congr 1
    congr 1
    funext j
    by_cases hji : j = i
    · subst hji
      simp only [upd_same]
      let u := R0 j
      let b0 := evalBilinear terms T0 R0
      let bx := evalBilinear terms X R0
      change (u + -b0) + (b0 + bx) = u + bx
      calc
        (u + -b0) + (b0 + bx) = ((u + -b0) + b0) + bx := (NRing.add_assoc (u + -b0) b0 bx).symm
        _ = (u + (-b0 + b0)) + bx := by rw [NRing.add_assoc u (-b0) b0]
        _ = u + bx := by rw [NRing.neg_add, NRing.add_zero]
    · simp only [upd_ne _ _ hji]
  | mulAccessOut terms =>
    simp only [compileMulPassInstr, execPassProg, execPassInstr, execMulPassInstr]
    rw [evalPoly_neg, evalPoly_bilinearPolyT]
    simp only [snocReg_castSucc, snocReg_last, upd_snocReg_last]
    rw [evalPoly_bilinearPolyT]
    simp only [snocReg_castSucc, snocReg_last]
    have hact1 : KAlg.act (1 : K) X = X := KAlg.one_smul X
    have hactm1 : KAlg.act (-(1 : K)) X = -X := by
      rw [KAlg.neg_smul, hact1]
    rw [hact1, hactm1, evalBilinear_add_X]
    have hT : (T0 + X) + (-X) = T0 := by
      rw [NRing.add_assoc, NRing.add_neg, NRing.add_zero]
    rw [hT]
    congr 1
    let b0 := evalBilinear terms T0 R0
    let bx := evalBilinear terms X R0
    change (O0 + -b0) + (b0 + bx) = O0 + bx
    calc
      (O0 + -b0) + (b0 + bx) = ((O0 + -b0) + b0) + bx := (NRing.add_assoc (O0 + -b0) b0 bx).symm
      _ = (O0 + (-b0 + b0)) + bx := by rw [NRing.add_assoc O0 (-b0) b0]
      _ = O0 + bx := by rw [NRing.neg_add, NRing.add_zero]

theorem exec_compileMulPassProg {A : Type v} [KAlg K A] {m : Nat}
    (prog : List (MulPassInstr K m)) (X : A) (R0 : Fin m → A) (T0 O0 : A) :
    execPassProg (compileMulPassProg prog) X (snocReg R0 T0) O0 =
      let st := execMulPassProg prog X R0 O0
      (snocReg st.1 T0, st.2) := by
  induction prog generalizing R0 O0 with
  | nil => rfl
  | cons ins rest ih =>
    simp only [compileMulPassProg, execPassProg_append_local, exec_compileMulPassInstr,
      execMulPassProg]
    exact ih _ _

/-- **THEOREM A1 (Unconditional Passive Multiplicative-Access Barrier).**
    Any clean passive multiplicative-access program `prog` computing `O ← O + f(X)` universally
    across all associative `K`-algebras satisfies `coeff f N = 0` for EVERY `N ≥ 2` with
    `mulPassCompiledCost prog ≤ N` (in particular, `N ≥ max(2, 2t)`). -/
theorem mulAccess_passive_barrier_universal {m N : Nat}
    (prog : List (MulPassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hNt : mulPassCompiledCost prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execMulPassProg prog X R0 O0).1 = R0 ∧
      (execMulPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar f X) :
    KAlg.coeff f N = 0 := by
  have hacc : passAccessCount (compileMulPassProg prog) ≤ N := by
    rw [compileMulPassProg_accessCount]; exact hNt
  apply Barrier.passive_nc_barrier_universal (compileMulPassProg prog) f hN2 hacc
  intro A _ X R0_ext O0
  let R0 : Fin m → A := fun r => R0_ext r.castSucc
  let T0 : A := R0_ext (Fin.last m)
  have hsnoc : snocReg R0 T0 = R0_ext := by
    funext j
    by_cases hj : j.val < m
    · let j' : Fin m := ⟨j.val, hj⟩
      have hjeq : j = j'.castSucc := Fin.ext rfl
      rw [hjeq, snocReg_castSucc]
    · have hjl : j = Fin.last m := Fin.ext (by have := j.isLt; simp; omega)
      subst hjl; exact snocReg_last R0 T0
  rw [← hsnoc, exec_compileMulPassProg]
  have hcl := hclean A X R0 O0
  simp only [hcl.1, hcl.2, and_self]

/-- Corollary stated directly in terms of user access count `t = mulPassAccessCount prog`:
    `N ≥ max(2, 2t)` forces `coeff f N = 0` (hence `deg f ≤ 2t - 1`). -/
theorem mulAccess_passive_barrier_2t {m N : Nat}
    (prog : List (MulPassInstr K m)) (f : List K)
    (hN2 : 2 ≤ N) (hN2t : 2 * mulPassAccessCount prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execMulPassProg prog X R0 O0).1 = R0 ∧
      (execMulPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar f X) :
    KAlg.coeff f N = 0 :=
  mulAccess_passive_barrier_universal prog f hN2
    (Nat.le_trans (mulPassCompiledCost_le_two_mul prog) hN2t) hclean

-- =========================================================================
-- 4. Multiplicative Output Corollary (`O ← O + R_b * (c • X^N)` via register shift `R_b ↦ 1 + R_b`)
-- =========================================================================

/-- Syntactically shift register `b` by `+1` in a word `w` (`R_b ↦ 1 + R_b`). -/
def shiftWordOne (K : Type u) [CRing K] {m : Nat} (b : Fin m) : List (Fin m) → NCPoly K m
  | [] => [(1, [])]
  | a :: ws =>
    if a = b then
      mulPoly [(1, []), (1, [b])] (shiftWordOne K b ws)
    else
      mulPoly [(1, [a])] (shiftWordOne K b ws)

theorem evalPoly_shiftWordOne {A : Type v} [KAlg K A] {m : Nat}
    (b : Fin m) (w : List (Fin m)) (regs : Fin m → A) :
    NCPoly.evalPoly (shiftWordOne K b w) regs =
      NCPoly.evalWord w (upd regs b (1 + regs b)) := by
  induction w with
  | nil => simp [shiftWordOne, NCPoly.evalPoly, NCPoly.evalWord, KAlg.one_smul]
  | cons a ws ih =>
    simp only [shiftWordOne, NCPoly.evalWord]
    by_cases hab : a = b
    · subst hab
      simp only [↓reduceIte, evalPoly_mul, NCPoly.evalPoly, NCPoly.evalWord,
        KAlg.one_smul, NRing.mul_one, NRing.add_zero, ih, upd_same]
    · simp only [hab, ↓reduceIte, evalPoly_mul, NCPoly.evalPoly, NCPoly.evalWord,
        KAlg.one_smul, NRing.mul_one, NRing.add_zero, ih, upd_ne _ _ hab]

theorem noVar_shiftWordOne {m : Nat} {i b : Fin m} {w : List (Fin m)} (hi : i ∉ w) :
    NCPoly.NoVar i (shiftWordOne K b w) := by
  induction w with
  | nil =>
    intro t ht
    simp only [shiftWordOne, List.mem_singleton] at ht
    subst ht
    intro hIn; cases hIn
  | cons a ws ih =>
    have hne : a ≠ i := fun h => hi (by subst h; exact List.Mem.head ws)
    have hws : i ∉ ws := fun h => hi (List.Mem.tail a h)
    simp only [shiftWordOne]
    by_cases hab : a = b
    · subst hab
      simp only [↓reduceIte]
      apply noVar_mul _ (ih hws)
      intro t ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with rfl | rfl
      · intro hIn; cases hIn
      · intro hIn; simp only [List.mem_singleton] at hIn; exact hne hIn.symm
    · simp only [hab, ↓reduceIte]
      apply noVar_mul _ (ih hws)
      intro t ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
      subst ht
      intro hIn; simp only [List.mem_singleton] at hIn; exact hne hIn.symm

/-- Syntactically shift register `b` by `+1` in a polynomial `p` (`R_b ↦ 1 + R_b`). -/
def shiftPolyOne {m : Nat} (b : Fin m) : NCPoly K m → NCPoly K m
  | [] => []
  | (c, w) :: ps => mulTermPoly c [] (shiftWordOne K b w) ++ shiftPolyOne b ps

theorem evalPoly_shiftPolyOne {A : Type v} [KAlg K A] {m : Nat}
    (b : Fin m) (p : NCPoly K m) (regs : Fin m → A) :
    NCPoly.evalPoly (shiftPolyOne b p) regs =
      NCPoly.evalPoly p (upd regs b (1 + regs b)) := by
  induction p with
  | nil => rfl
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    simp only [shiftPolyOne, evalPoly_append, evalPoly_mulTerm, NCPoly.evalWord,
      evalPoly_shiftWordOne, ih, NCPoly.evalPoly, KAlg.smul_mul_left, NRing.one_mul]

theorem noVar_shiftPolyOne {m : Nat} {i b : Fin m} {p : NCPoly K m} (h : NCPoly.NoVar i p) :
    NCPoly.NoVar i (shiftPolyOne b p) := by
  induction p with
  | nil => intro t ht; cases ht
  | cons term ps ih =>
    rcases term with ⟨c, w⟩
    have hw : i ∉ w := h (c, w) (List.Mem.head ps)
    have hps : NCPoly.NoVar i ps := fun t ht => h t (List.Mem.tail (c, w) ht)
    exact noVar_append (noVar_mulTerm c (by intro hIn; cases hIn) (noVar_shiftWordOne hw)) (ih hps)

/-- Shift register `b` by `+1` across a standard passive additive program. -/
def shiftPassInstrOne {m : Nat} (b : Fin m) : PassInstr K m → PassInstr K m
  | PassInstr.shear i p h => PassInstr.shear i (shiftPolyOne b p) (noVar_shiftPolyOne h)
  | PassInstr.accessWork i lam => PassInstr.accessWork i lam
  | PassInstr.accessOut lam => PassInstr.accessOut lam
  | PassInstr.output f => PassInstr.output (shiftPolyOne b f)

def shiftPassProgOne {m : Nat} (b : Fin m) : List (PassInstr K m) → List (PassInstr K m)
  | [] => []
  | ins :: rest => shiftPassInstrOne b ins :: shiftPassProgOne b rest

theorem shiftPassProgOne_accessCount {m : Nat} (b : Fin m) (prog : List (PassInstr K m)) :
    passAccessCount (shiftPassProgOne b prog) = passAccessCount prog := by
  induction prog with
  | nil => rfl
  | cons ins rest ih =>
    cases ins <;> simp [shiftPassProgOne, shiftPassInstrOne, passAccessCount, ih]

theorem exec_shiftPassProgOne {A : Type v} [KAlg K A] {m : Nat}
    (b : Fin m) (prog : List (PassInstr K m)) (X : A) (R0 : Fin m → A) (O0 : A) :
    let st := execPassProg (shiftPassProgOne b prog) X R0 O0
    let st' := execPassProg prog X (upd R0 b (1 + R0 b)) O0
    upd st.1 b (1 + st.1 b) = st'.1 ∧ st.2 = st'.2 := by
  induction prog generalizing R0 O0 with
  | nil => exact ⟨rfl, rfl⟩
  | cons ins rest ih =>
    cases ins with
    | shear i p h =>
      simp only [shiftPassProgOne, shiftPassInstrOne, execPassProg, execPassInstr,
        evalPoly_shiftPolyOne]
      have hupd : upd (upd R0 i (R0 i + NCPoly.evalPoly p (upd R0 b (1 + R0 b)))) b
            (1 + upd R0 i (R0 i + NCPoly.evalPoly p (upd R0 b (1 + R0 b))) b) =
          upd (upd R0 b (1 + R0 b)) i
            (upd R0 b (1 + R0 b) i + NCPoly.evalPoly p (upd R0 b (1 + R0 b))) := by
        funext j
        by_cases hjb : j = b
        · subst hjb
          by_cases hji : j = i
          · subst hji; simp [upd_same, NRing.add_assoc]
          · simp [upd_same, upd_ne _ _ hji]
        · by_cases hji : j = i
          · subst hji; simp [upd_same, upd_ne _ _ hjb]
          · simp [upd_ne _ _ hjb, upd_ne _ _ hji]
      have hrec := ih (upd R0 i (R0 i + NCPoly.evalPoly p (upd R0 b (1 + R0 b)))) O0
      rw [hupd] at hrec
      exact hrec
    | accessWork i lam =>
      simp only [shiftPassProgOne, shiftPassInstrOne, execPassProg, execPassInstr]
      have hupd : upd (upd R0 i (R0 i + KAlg.act lam X)) b
            (1 + upd R0 i (R0 i + KAlg.act lam X) b) =
          upd (upd R0 b (1 + R0 b)) i
            (upd R0 b (1 + R0 b) i + KAlg.act lam X) := by
        funext j
        by_cases hjb : j = b
        · subst hjb
          by_cases hji : j = i
          · subst hji; simp [upd_same, NRing.add_assoc]
          · simp [upd_same, upd_ne _ _ hji]
        · by_cases hji : j = i
          · subst hji; simp [upd_same, upd_ne _ _ hjb]
          · simp [upd_ne _ _ hjb, upd_ne _ _ hji]
      have hrec := ih (upd R0 i (R0 i + KAlg.act lam X)) O0
      rw [hupd] at hrec
      exact hrec
    | accessOut lam =>
      simp only [shiftPassProgOne, shiftPassInstrOne, execPassProg, execPassInstr]
      exact ih R0 (O0 + KAlg.act lam X)
    | output f =>
      simp only [shiftPassProgOne, shiftPassInstrOne, execPassProg, execPassInstr,
        evalPoly_shiftPolyOne]
      exact ih R0 (O0 + NCPoly.evalPoly f (upd R0 b (1 + R0 b)))

/-- **THEOREM A3b (Catalytic Register-Weighted Multiplicative Output `O ← O + R0 b * (c • X^N)`).**
    EVEN when the multiplicative output coefficient is an active catalytic register `B = R0 bIdx`,
    any clean passive multiplicative-access program with `t` accesses computing
    `O ← O + R0 bIdx * (c • X^N)` satisfies `c = 0` for EVERY `N ≥ max(2, 2t)`! -/
theorem mulAccess_passive_regMulOutput_barrier {m N : Nat}
    (prog : List (MulPassInstr K m)) (bIdx : Fin m) (c : K)
    (hN2 : 2 ≤ N) (hN2t : 2 * mulPassAccessCount prog ≤ N)
    (hclean : ∀ (A : Type u) [KAlg K A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execMulPassProg prog X R0 O0).1 = R0 ∧
      (execMulPassProg prog X R0 O0).2 = O0 + R0 bIdx * KAlg.act c (NRing.npow X N)) :
    c = 0 := by
  let cprog : List (PassInstr K (m + 1)) := shiftPassProgOne bIdx.castSucc (compileMulPassProg prog)
  have hacc : passAccessCount cprog ≤ N := by
    dsimp only [cprog]
    rw [shiftPassProgOne_accessCount, compileMulPassProg_accessCount]
    exact Nat.le_trans (mulPassCompiledCost_le_two_mul prog) hN2t
  -- Construct good R0 for cprog's work program on Mat K (N + 1)
  let wprog := passWorkProg cprog
  have htw : genAccessCount wprog ≤ N :=
    Nat.le_trans (passWorkProg_accessCount_le cprog) hacc
  have hrest_cprog : ∀ (R0_ext : Fin (m + 1) → Mat K (N + 1)) (O0 : Mat K (N + 1)),
      (execPassProg cprog (Mat.jordanShift K N) R0_ext O0).1 = R0_ext ∧
      (execPassProg cprog (Mat.jordanShift K N) R0_ext O0).2 =
        O0 + (1 + R0_ext bIdx.castSucc) *
          KAlg.act c (NRing.npow (Mat.jordanShift K N) N) := by
    intro R0_ext O0
    have hsh := exec_shiftPassProgOne bIdx.castSucc (compileMulPassProg prog)
      (Mat.jordanShift K N) R0_ext O0
    let R0_shift := upd R0_ext bIdx.castSucc (1 + R0_ext bIdx.castSucc)
    let R0 : Fin m → Mat K (N + 1) := fun r => R0_shift r.castSucc
    let T0 : Mat K (N + 1) := R0_shift (Fin.last m)
    have hsnoc : snocReg R0 T0 = R0_shift := by
      funext j
      by_cases hj : j.val < m
      · let j' : Fin m := ⟨j.val, hj⟩
        have hjeq : j = j'.castSucc := Fin.ext rfl
        rw [hjeq, snocReg_castSucc]
      · have hjl : j = Fin.last m := Fin.ext (by have := j.isLt; simp; omega)
        subst hjl; exact snocReg_last R0 T0
    have hcomp := exec_compileMulPassProg prog (Mat.jordanShift K N) R0 T0 O0
    rw [hsnoc] at hcomp
    have hcl := hclean (Mat K (N + 1)) (Mat.jordanShift K N) R0 O0
    have h1 : (execPassProg (compileMulPassProg prog) (Mat.jordanShift K N) R0_shift O0).1 = R0_shift := by
      rw [hcomp]; dsimp only; rw [hcl.1, hsnoc]
    have h2 : (execPassProg (compileMulPassProg prog) (Mat.jordanShift K N) R0_shift O0).2 =
        O0 + (1 + R0_ext bIdx.castSucc) * KAlg.act c (NRing.npow (Mat.jordanShift K N) N) := by
      rw [hcomp]; dsimp only; rw [hcl.2]
      have hRb : R0 bIdx = 1 + R0_ext bIdx.castSucc := by simp [R0, R0_shift]
      rw [hRb]
    constructor
    · funext j
      by_cases hjb : j = bIdx.castSucc
      · subst hjb
        have heq := congrFun hsh.1 bIdx.castSucc
        rw [h1] at heq
        simp only [upd_same, R0_shift] at heq
        exact NRing.add_left_cancel heq
      · have heq := congrFun hsh.1 j
        rw [h1] at heq
        simp only [upd_ne _ _ hjb, R0_shift] at heq
        exact heq
    · rw [hsh.2, h2]
  have hrest_work : ∀ d, 1 ≤ d → d < N + 1 →
      ∀ R0 : Fin (m + 1) → Mat K (N + 1),
        (∀ r, Mat.IsUpper (R0 r)) → (∀ r, Mat.HasScalarDiag (R0 r) 0) →
        ∀ r (a b : Fin (N + 1)), b.val = a.val + d →
          execGenProg wprog (Mat.jordanShift K N) R0 r a b = R0 r a b := by
    intro _ _ _ R0 _ _ r a b _
    have h1 := (hrest_cprog R0 0).1
    rw [execPassProg_work] at h1
    exact congrFun (congrFun (congrFun h1 r) a) b
  rcases Barrier.exists_good_wrapped wprog (N + 1) (by omega) hrest_work with ⟨R0, hgood, _⟩
  rcases hgood with ⟨_, hdiag0, hcut⟩
  have hstep_cut : ∀ p1 p2, p1 ++ p2 = wprog →
      ∀ r, Mat.InCut (Barrier.wrapCut (genAccessCount wprog) (0 + genAccessCount p1))
        (execGenProg p1 (Mat.jordanShift K N) R0 r) := by
    intro p1 p2 hsp r a b ha hb
    simp only [Nat.zero_add] at ha hb
    have h0 := hcut p1 p2 hsp r a b ha hb
    have hlt : b.val < a.val + (N + 1) := by have := b.isLt; omega
    rw [Mat.truncMat_lt (N + 1) _ hlt] at h0
    exact h0
  have hcut_lt : ∀ k, 0 ≤ k → k ≤ 0 + genAccessCount wprog →
      Barrier.wrapCut (genAccessCount wprog) k < N := by
    intro k _ _
    unfold Barrier.wrapCut
    split <;> omega
  have hcorner := Barrier.execPassProg_corner_preserved hN2 cprog
    (Barrier.wrapCut (genAccessCount wprog)) 0 hcut_lt R0 0 hstep_cut
  have hout := (hrest_cprog R0 0).2
  let a0 : Fin (N + 1) := ⟨0, Nat.zero_lt_succ N⟩
  let bN : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
  have hout_c := congrFun (congrFun hout a0) bN
  rw [hcorner] at hout_c
  simp only [Mat.zero_apply, Mat.add_apply, CRing.zero_add, Mat.mul_apply,
    Mat.kalg_smul_apply, Mat.jordanShift_npow_apply] at hout_c
  -- Only r = a0 contributes in sum_r (1 + R0 bIdx) a0 r * (c * (J^N) r bN)
  rw [NRing.finSum_single a0] at hout_c
  · have h1 : bN.val = a0.val + N := by simp [a0, bN]
    have hRb0 : R0 bIdx.castSucc a0 a0 = 0 := hdiag0 bIdx.castSucc a0
    simp only [h1, ↓reduceIte, Mat.one_apply, hRb0, NRing.add_zero, NRing.mul_one,
      CRing.one_mul] at hout_c
    exact hout_c.symm
  · intro r hr
    have hne : ¬ (bN.val = r.val + N) := by
      have hr0 : r.val ≠ 0 := fun hv => hr (Fin.ext hv)
      simp only [bN]; omega
    simp [hne, NRing.mul_zero]

end MulPass

-- =========================================================================
-- 5. Non-Vacuity & Sharpness Witnesses for Theorem A
-- =========================================================================

section NonVacuityA

/-- Explicit 1-access multiplicative-access program computing `O ← O + X` cleanly in ANY `K`-algebra. -/
def mulProgX1 (K : Type u) [CRing K] : List (MulPassInstr K 1) :=
  [MulPassInstr.mulAccessOut [([(1, [])], [(1, [])])]]

theorem mulAccess_t1_achieves_x1 {K : Type u} {A : Type v} [CRing K] [KAlg K A]
    (X : A) (R0 : Fin 1 → A) (O0 : A) :
    mulPassAccessCount (mulProgX1 K) = 1 ∧
    (execMulPassProg (mulProgX1 K) X R0 O0).1 = R0 ∧
    (execMulPassProg (mulProgX1 K) X R0 O0).2 = O0 + X := by
  refine ⟨rfl, rfl, ?_⟩
  simp [mulProgX1, execMulPassProg, execMulPassInstr, evalBilinear, NCPoly.evalPoly,
    NCPoly.evalWord, KAlg.one_smul, NRing.add_zero, NRing.one_mul, NRing.mul_one]

/-- Sharpness at `t = 1`: NO clean passive multiplicative-access program over `Int` with `≤ 1`
    access can compute `X^2`! (Proves `deg f ≤ 2t - 1 = 1` is EXACT at `t = 1`.) -/
theorem mulAccess_t1_cannot_reach_x2 {m : Nat} (prog : List (MulPassInstr Int m))
    (ht : mulPassAccessCount prog ≤ 1)
    (hclean : ∀ (A : Type) [KAlg Int A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execMulPassProg prog X R0 O0).1 = R0 ∧
      (execMulPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar ([0, 0, 1] : List Int) X) :
    False := by
  have h0 : KAlg.coeff ([0, 0, 1] : List Int) 2 = 0 :=
    mulAccess_passive_barrier_2t prog [0, 0, 1] (by omega) (by omega) hclean
  have h1 : KAlg.coeff ([0, 0, 1] : List Int) 2 = 1 := rfl
  rw [h1] at h0
  omega

/-- Concrete non-vacuity at `t = 2`: NO clean passive multiplicative-access program over `Int`
    with `≤ 2` accesses can compute `X^4` (and `t = 2` non-passive cannot compute pure `X^4`). -/
theorem mulAccess_t2_cannot_reach_x4 {m : Nat} (prog : List (MulPassInstr Int m))
    (ht : mulPassAccessCount prog ≤ 2)
    (hclean : ∀ (A : Type) [KAlg Int A] (X : A) (R0 : Fin m → A) (O0 : A),
      (execMulPassProg prog X R0 O0).1 = R0 ∧
      (execMulPassProg prog X R0 O0).2 = O0 + KAlg.evalUnivar ([0, 0, 0, 0, 1] : List Int) X) :
    False := by
  have h0 : KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 0 :=
    mulAccess_passive_barrier_2t prog [0, 0, 0, 0, 1] (by omega) (by omega) hclean
  have h1 : KAlg.coeff ([0, 0, 0, 0, 1] : List Int) 4 = 1 := rfl
  rw [h1] at h0
  omega

end NonVacuityA

end MulBarrier
end CatalyticN12
