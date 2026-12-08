-- SPDX-License-Identifier: Apache-2.0
import CatalyticN11.CommRing

/-!
# Six-Register Passive Model & Sparse 6-Variable Kernel Reflection (`CatalyticN11.Poly6`)

Literal Vinciguerra Definition 2.2 passive-output 6-register model on `(O, r1, r2, r3, r4, r5)`:
  * `addOut terms`:   `O ← O + ∑ (a, b, c, d, e, cf) => cf * r1^a * r2^b * r3^c * r4^d * r5^e` (passive!)
  * `addWorkR2 c d`:  `r2 ← r2 + c * r1^d`                                                      (0 accesses)
  * `addWorkR3 t`:    `r3 ← r3 + ∑ (a, b, cf) => cf * r1^a * r2^b`                              (0 accesses)
  * `addWorkR4 t`:    `r4 ← r4 + ∑ (a, b, c, cf) => cf * r1^a * r2^b * r3^c`                    (0 accesses)
  * `addWorkR5 t`:    `r5 ← r5 + ∑ (a, b, c, d, cf) => cf * r1^a * r2^b * r3^c * r4^d`          (0 accesses)
  * `addInputR1 α`:   `r1 ← r1 + α * x`                                                         (**1 input access**)

Proves the complete `CRing R` soundness bridge `exec6Poly_certifies_monic` using a verified
5-variable sparse Horner evaluator (`HMap5`) on sparse 6-variable polynomials `Poly6` over
`(x, r1, r2, r3, r4, r5)` for pure kernel `rfl` certification (zero `sorry`, zero `native_decide`).
-/

namespace CatalyticN11

universe u

/-! ## 1. Literal 6-Register Passive-Output Register Program Model (Vinciguerra Def. 2.2) -/

inductive Pass6PassiveInstrR (R : Type u) where
  | addOut (terms : List (Nat × Nat × Nat × Nat × Nat × R)) : Pass6PassiveInstrR R
  | addWorkR2 (coeff : R) (deg : Nat) : Pass6PassiveInstrR R
  | addWorkR3 (terms : List (Nat × Nat × R)) : Pass6PassiveInstrR R
  | addWorkR4 (terms : List (Nat × Nat × Nat × R)) : Pass6PassiveInstrR R
  | addWorkR5 (terms : List (Nat × Nat × Nat × Nat × R)) : Pass6PassiveInstrR R
  | addInputR1 (alpha : R) : Pass6PassiveInstrR R

abbrev Pass6PassiveInstr := Pass6PassiveInstrR Int

def Pass6PassiveProg.accesses {R : Type u} : List (Pass6PassiveInstrR R) → Nat
  | [] => 0
  | .addOut _ :: rest => Pass6PassiveProg.accesses rest
  | .addWorkR2 _ _ :: rest => Pass6PassiveProg.accesses rest
  | .addWorkR3 _ :: rest => Pass6PassiveProg.accesses rest
  | .addWorkR4 _ :: rest => Pass6PassiveProg.accesses rest
  | .addWorkR5 _ :: rest => Pass6PassiveProg.accesses rest
  | .addInputR1 _ :: rest => 1 + Pass6PassiveProg.accesses rest

def evalBivar {R : Type u} [CRing R] (r1 r2 : R) : List (Nat × Nat × R) → R
  | [] => 0
  | (a, b, cf) :: rest =>
    cf * (CRing.pow r1 a * CRing.pow r2 b) + evalBivar r1 r2 rest

def evalTrivar {R : Type u} [CRing R] (r1 r2 r3 : R) : List (Nat × Nat × Nat × R) → R
  | [] => 0
  | (a, b, c, cf) :: rest =>
    cf * (CRing.pow r1 a * (CRing.pow r2 b * CRing.pow r3 c)) + evalTrivar r1 r2 r3 rest

def evalQuadvar {R : Type u} [CRing R] (r1 r2 r3 r4 : R) :
    List (Nat × Nat × Nat × Nat × R) → R
  | [] => 0
  | (a, b, c, d, cf) :: rest =>
    cf * (CRing.pow r1 a * (CRing.pow r2 b * (CRing.pow r3 c * CRing.pow r4 d))) +
      evalQuadvar r1 r2 r3 r4 rest

def evalPentvar {R : Type u} [CRing R] (r1 r2 r3 r4 r5 : R) :
    List (Nat × Nat × Nat × Nat × Nat × R) → R
  | [] => 0
  | (a, b, c, d, e, cf) :: rest =>
    cf * (CRing.pow r1 a * (CRing.pow r2 b * (CRing.pow r3 c * (CRing.pow r4 d * CRing.pow r5 e)))) +
      evalPentvar r1 r2 r3 r4 r5 rest

def Pass6PassiveInstrR.exec {R : Type u} [CRing R] (x : R)
    (st : R × R × R × R × R × R) :
    Pass6PassiveInstrR R → R × R × R × R × R × R
  | .addOut terms =>
    (st.1 + evalPentvar st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2.1 st.2.2.2.2.2 terms,
     st.2.1, st.2.2.1, st.2.2.2.1, st.2.2.2.2.1, st.2.2.2.2.2)
  | .addWorkR2 c d =>
    (st.1, st.2.1, st.2.2.1 + c * CRing.pow st.2.1 d,
     st.2.2.2.1, st.2.2.2.2.1, st.2.2.2.2.2)
  | .addWorkR3 terms =>
    (st.1, st.2.1, st.2.2.1,
     st.2.2.2.1 + evalBivar st.2.1 st.2.2.1 terms,
     st.2.2.2.2.1, st.2.2.2.2.2)
  | .addWorkR4 terms =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2.1,
     st.2.2.2.2.1 + evalTrivar st.2.1 st.2.2.1 st.2.2.2.1 terms,
     st.2.2.2.2.2)
  | .addWorkR5 terms =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2.1, st.2.2.2.2.1,
     st.2.2.2.2.2 + evalQuadvar st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2.1 terms)
  | .addInputR1 α =>
    (st.1, st.2.1 + α * x, st.2.2.1, st.2.2.2.1, st.2.2.2.2.1, st.2.2.2.2.2)

def Pass6PassiveProg.exec {R : Type u} [CRing R] (x : R) :
    List (Pass6PassiveInstrR R) → (R × R × R × R × R × R) → (R × R × R × R × R × R)
  | [], st => st
  | i :: rest, st => Pass6PassiveProg.exec x rest (i.exec x st)

def Pass6PassiveInstr.scaleOut {R : Type u} [CRing R] (s : R) :
    Pass6PassiveInstr → Pass6PassiveInstrR R
  | .addOut terms =>
    .addOut (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, s * CRing.intCast cf))
  | .addWorkR2 c d => .addWorkR2 (CRing.intCast c) d
  | .addWorkR3 terms => .addWorkR3 (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf))
  | .addWorkR4 terms => .addWorkR4 (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf))
  | .addWorkR5 terms => .addWorkR5 (terms.map fun (a, b, c, d, cf) => (a, b, c, d, CRing.intCast cf))
  | .addInputR1 α => .addInputR1 (CRing.intCast α)

def Pass6PassiveProg.scaleOut {R : Type u} [CRing R] (s : R) (p : List Pass6PassiveInstr) :
    List (Pass6PassiveInstrR R) :=
  p.map (Pass6PassiveInstr.scaleOut s)

/-- Helper: 6-register `k1 = 1, k2 = 4` parallel quadratic shear step (weights `(1,2,2,2,2)`). -/
def step6Par4 (h2 h3 h4 h5 : Int)
    (F : List (Nat × Nat × Nat × Nat × Nat × Int)) (α : Int) :
    List Pass6PassiveInstr :=
  [.addWorkR2 h2 2, .addWorkR3 [(2, 0, h3)], .addWorkR4 [(2, 0, 0, h4)],
   .addWorkR5 [(2, 0, 0, 0, h5)],
   .addOut F,
   .addWorkR2 h2 2, .addWorkR3 [(2, 0, h3)], .addWorkR4 [(2, 0, 0, h4)],
   .addWorkR5 [(2, 0, 0, 0, h5)],
   .addInputR1 α]

/-- Helper: 6-register `SL_2(ℤ)` + 3 parallel weight-2 shear step (weights `(1,1,2,2,2)`). -/
def step6SL2Par3 (h3 : List (Nat × Nat × Int))
    (h4 : List (Nat × Nat × Nat × Int))
    (h5 : List (Nat × Nat × Nat × Nat × Int))
    (F : List (Nat × Nat × Nat × Nat × Nat × Int))
    (q2 α : Int) : List Pass6PassiveInstr :=
  [.addWorkR3 h3, .addWorkR4 h4, .addWorkR5 h5,
   .addOut F,
   .addWorkR3 h3, .addWorkR4 h4, .addWorkR5 h5,
   .addWorkR2 (-q2) 1, .addInputR1 α, .addWorkR2 q2 1]

/-- Helper: 6-register `SL_3(ℤ)` + 2 parallel weight-2 shear step (weights `(1,1,1,2,2)`). -/
def step6SL3Par2 (h4 : List (Nat × Nat × Nat × Int))
    (h5 : List (Nat × Nat × Nat × Nat × Int))
    (F : List (Nat × Nat × Nat × Nat × Nat × Int))
    (q2 q3 α : Int) : List Pass6PassiveInstr :=
  [.addWorkR4 h4, .addWorkR5 h5,
   .addOut F,
   .addWorkR4 h4, .addWorkR5 h5,
   .addWorkR2 (-q2) 1, .addWorkR3 [(1, 0, -q3)],
   .addInputR1 α,
   .addWorkR2 q2 1, .addWorkR3 [(1, 0, q3)]]

theorem Pass6PassiveProg.scaleOut_accesses {R : Type u} [CRing R] (s : R)
    (p : List Pass6PassiveInstr) :
    Pass6PassiveProg.accesses (Pass6PassiveProg.scaleOut s p) = Pass6PassiveProg.accesses p := by
  induction p with
  | nil => rfl
  | cons i rest ih =>
    cases i <;>
      exact (by
        change Pass6PassiveProg.accesses
          (Pass6PassiveInstr.scaleOut s _ :: Pass6PassiveProg.scaleOut s rest) = _
        simp only [Pass6PassiveInstr.scaleOut, Pass6PassiveProg.accesses, ih])

private theorem evalPentvar_scale {R : Type u} [CRing R] (s r1 r2 r3 r4 r5 : R)
    (terms : List (Nat × Nat × Nat × Nat × Nat × Int)) :
    evalPentvar r1 r2 r3 r4 r5
      (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, s * CRing.intCast cf)) =
      s * evalPentvar r1 r2 r3 r4 r5
        (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, CRing.intCast cf)) := by
  induction terms with
  | nil => simp [evalPentvar]
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, d, e, cf⟩
    simp only [List.map, evalPentvar, ih, CRing.left_distrib, CRing.mul_assoc]

theorem Pass6PassiveProg.exec_scaleOut {R : Type u} [CRing R] (s x o o' r1 r2 r3 r4 r5 : R)
    (p : List Pass6PassiveInstr) :
    let res1 := Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut (1 : R) p) (o, r1, r2, r3, r4, r5)
    let resS := Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut s p) (o', r1, r2, r3, r4, r5)
    resS.2 = res1.2 ∧
    ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ := by
  induction p generalizing o o' r1 r2 r3 r4 r5 with
  | nil =>
    refine ⟨rfl, ?_⟩
    intro Δ hΔ
    change o = o + Δ at hΔ
    have h0 : Δ = 0 := by
      have := CRing.add_left_cancel (a := o) (b := 0) (c := Δ) (by rw [CRing.add_zero]; exact hΔ)
      exact this.symm
    change o' = o' + s * Δ
    rw [h0, CRing.mul_zero, CRing.add_zero]
  | cons instr rest ih =>
    cases instr with
    | addOut terms =>
      change let res1 := Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut (1 : R) rest)
               (o + evalPentvar r1 r2 r3 r4 r5
                 (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, (1 : R) * CRing.intCast cf)),
                r1, r2, r3, r4, r5)
             let resS := Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut s rest)
               (o' + evalPentvar r1 r2 r3 r4 r5
                 (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, s * CRing.intCast cf)),
                r1, r2, r3, r4, r5)
             resS.2 = res1.2 ∧ ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ
      let raw := evalPentvar r1 r2 r3 r4 r5
        (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, CRing.intCast cf))
      have h1 : evalPentvar r1 r2 r3 r4 r5
          (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, (1 : R) * CRing.intCast cf)) = raw := by
        rw [evalPentvar_scale, CRing.one_mul]
      have hS : evalPentvar r1 r2 r3 r4 r5
          (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, s * CRing.intCast cf)) = s * raw :=
        evalPentvar_scale s r1 r2 r3 r4 r5 terms
      rw [h1, hS]
      have hrec := ih (o + raw) (o' + s * raw) r1 r2 r3 r4 r5
      refine ⟨hrec.1, ?_⟩
      intro Δ hΔ
      have hΔ' : (Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut (1 : R) rest)
          (o + raw, r1, r2, r3, r4, r5)).1 = (o + raw) + (Δ + -raw) := by
        rw [hΔ]
        calc
          o + Δ = o + (0 + Δ) := by rw [CRing.zero_add]
          _     = o + ((raw + -raw) + Δ) := by rw [CRing.add_neg]
          _     = o + (raw + (Δ + -raw)) := by rw [CRing.add_assoc, CRing.add_comm (-raw) Δ]
          _     = (o + raw) + (Δ + -raw) := (CRing.add_assoc _ _ _).symm
      have hres := hrec.2 (Δ + -raw) hΔ'
      rw [hres, CRing.left_distrib, CRing.mul_neg]
      calc
        (o' + s * raw) + (s * Δ + -(s * raw))
            = o' + ((s * raw + -(s * raw)) + s * Δ) := by
              rw [CRing.add_assoc, CRing.add_comm (s * Δ) (-(s * raw)), ← CRing.add_assoc (s * raw)]
        _   = o' + (0 + s * Δ) := by rw [CRing.add_neg]
        _   = o' + s * Δ := by rw [CRing.zero_add]
    | addWorkR2 c d =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec]
      exact ih o o' r1 (r2 + CRing.intCast c * CRing.pow r1 d) r3 r4 r5
    | addWorkR3 terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec]
      exact ih o o' r1 r2
        (r3 + evalBivar r1 r2 (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf))) r4 r5
    | addWorkR4 terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec]
      exact ih o o' r1 r2 r3
        (r4 + evalTrivar r1 r2 r3 (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf))) r5
    | addWorkR5 terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec]
      exact ih o o' r1 r2 r3 r4
        (r5 + evalQuadvar r1 r2 r3 r4
          (terms.map fun (a, b, c, d, cf) => (a, b, c, d, CRing.intCast cf)))
    | addInputR1 α =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec]
      exact ih o o' (r1 + CRing.intCast α * x) r2 r3 r4 r5

/-! ## 2. Verified Sparse 6-Variable Integer Polynomial Reducer (`Poly6`) -/

structure Mon6 where
  dx : Nat
  d1 : Nat
  d2 : Nat
  d3 : Nat
  d4 : Nat
  d5 : Nat
  deriving DecidableEq

inductive Cmp3 where
  | lt | eq | gt

def natCmp3 (a b : Nat) : Cmp3 :=
  if Nat.beq a b then .eq else if Nat.ble a b then .lt else .gt

def Mon6.cmp (a b : Mon6) : Cmp3 :=
  match natCmp3 a.dx b.dx with
  | .eq => match natCmp3 a.d1 b.d1 with
    | .eq => match natCmp3 a.d2 b.d2 with
      | .eq => match natCmp3 a.d3 b.d3 with
        | .eq => match natCmp3 a.d4 b.d4 with
          | .eq => natCmp3 a.d5 b.d5
          | r => r
        | r => r
      | r => r
    | r => r
  | r => r

private theorem natCmp3_eq {a b : Nat} (h : natCmp3 a b = .eq) : a = b := by
  unfold natCmp3 at h
  split at h
  · exact Nat.eq_of_beq_eq_true ‹_›
  · split at h <;> cases h

theorem Mon6.cmp_eq {a b : Mon6} (h : Mon6.cmp a b = .eq) : a = b := by
  rcases a with ⟨ax, a1, a2, a3, a4, a5⟩
  rcases b with ⟨bx, b1, b2, b3, b4, b5⟩
  unfold Mon6.cmp at h
  cases hx : natCmp3 ax bx <;> rw [hx] at h
  · cases h
  · have h0 := natCmp3_eq hx; subst h0
    cases h1c : natCmp3 a1 b1 <;> rw [h1c] at h
    · cases h
    · have h1 := natCmp3_eq h1c; subst h1
      cases h2c : natCmp3 a2 b2 <;> rw [h2c] at h
      · cases h
      · have h2 := natCmp3_eq h2c; subst h2
        cases h3c : natCmp3 a3 b3 <;> rw [h3c] at h
        · cases h
        · have h3 := natCmp3_eq h3c; subst h3
          cases h4c : natCmp3 a4 b4 <;> rw [h4c] at h
          · cases h
          · have h4 := natCmp3_eq h4c; subst h4
            have h5 := natCmp3_eq h; subst h5; rfl
          · cases h
        · cases h
      · cases h
    · cases h
  · cases h

def intIsZero : Int → Bool
  | Int.ofNat 0 => true
  | _ => false

theorem intIsZero_eq {c : Int} (h : intIsZero c = true) : c = 0 := by
  cases c with
  | ofNat n =>
    cases n with
    | zero => rfl
    | succ _ => cases h
  | negSucc _ => cases h

def Mon6.add (a b : Mon6) : Mon6 :=
  ⟨a.dx + b.dx, a.d1 + b.d1, a.d2 + b.d2, a.d3 + b.d3, a.d4 + b.d4, a.d5 + b.d5⟩

abbrev Poly6 := List (Mon6 × Int)

def Mon6.eval {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (m : Mon6) : R :=
  CRing.pow x m.dx *
    (CRing.pow r1 m.d1 *
      (CRing.pow r2 m.d2 *
        (CRing.pow r3 m.d3 * (CRing.pow r4 m.d4 * CRing.pow r5 m.d5))))

private theorem mul_four_interchange {R : Type u} [CRing R] (a1 a2 b1 b2 : R) :
    (a1 * a2) * (b1 * b2) = (a1 * b1) * (a2 * b2) := by
  rw [CRing.mul_assoc, ← CRing.mul_assoc a2 b1 b2, CRing.mul_comm a2 b1,
      CRing.mul_assoc b1 a2 b2, ← CRing.mul_assoc]

theorem Mon6.eval_add {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (a b : Mon6) :
    Mon6.eval x r1 r2 r3 r4 r5 (Mon6.add a b) =
      Mon6.eval x r1 r2 r3 r4 r5 a * Mon6.eval x r1 r2 r3 r4 r5 b := by
  unfold Mon6.eval Mon6.add
  simp only [CRing.pow_add]
  rw [mul_four_interchange (CRing.pow r4 a.d4) (CRing.pow r4 b.d4)
        (CRing.pow r5 a.d5) (CRing.pow r5 b.d5)]
  rw [mul_four_interchange (CRing.pow r3 a.d3) (CRing.pow r3 b.d3)]
  rw [mul_four_interchange (CRing.pow r2 a.d2) (CRing.pow r2 b.d2)]
  rw [mul_four_interchange (CRing.pow r1 a.d1) (CRing.pow r1 b.d1)]
  rw [mul_four_interchange (CRing.pow x a.dx) (CRing.pow x b.dx)]

def Poly6.eval {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) : Poly6 → R
  | [] => 0
  | (m, c) :: rest =>
    CRing.intCast c * Mon6.eval x r1 r2 r3 r4 r5 m + Poly6.eval x r1 r2 r3 r4 r5 rest

def Poly6.addAux (m1 : Mon6) (c1 : Int) (addR1 : Poly6 → Poly6) : Poly6 → Poly6
  | [] => (m1, c1) :: addR1 []
  | (m2, c2) :: r2 =>
    match Mon6.cmp m1 m2 with
    | .eq =>
      let c := c1 + c2
      if intIsZero c then addR1 r2
      else (m1, c) :: addR1 r2
    | .lt =>
      (m1, c1) :: addR1 ((m2, c2) :: r2)
    | .gt =>
      (m2, c2) :: Poly6.addAux m1 c1 addR1 r2

def Poly6.add : Poly6 → Poly6 → Poly6
  | [], q => q
  | p, [] => p
  | (m1, c1) :: p1, q => Poly6.addAux m1 c1 (Poly6.add p1) q

def Poly6.scale (k : Int) (p : Poly6) : Poly6 :=
  if intIsZero k then []
  else p.map fun (m, c) => (m, k * c)

def Poly6.mulTerm (m : Mon6) (c : Int) (p : Poly6) : Poly6 :=
  if intIsZero c then []
  else p.map fun (m', c') => (Mon6.add m m', c * c')

def Poly6.mul : Poly6 → Poly6 → Poly6
  | [], _ => []
  | [(m, c)], q => Poly6.mulTerm m c q
  | (m, c) :: rest, q => Poly6.add (Poly6.mulTerm m c q) (Poly6.mul rest q)

def Poly6.one : Poly6 := [(⟨0, 0, 0, 0, 0, 0⟩, 1)]

def Poly6.mulFast (p q : Poly6) : Poly6 :=
  match p, q with
  | [], _ => []
  | _, [] => []
  | [(⟨0, 0, 0, 0, 0, 0⟩, 1)], q => q
  | p, [(⟨0, 0, 0, 0, 0, 0⟩, 1)] => p
  | _, _ => if Nat.ble p.length q.length then Poly6.mul p q else Poly6.mul q p

def Poly6.pow (p : Poly6) : Nat → Poly6
  | 0 => Poly6.one
  | 1 => p
  | n + 1 => Poly6.mulFast p (Poly6.pow p n)

/-- Iterative `acc * p^n` multiplying by `p` (small) one step at a time, avoiding `p^n` blowup. -/
def Poly6.mulPow (acc p : Poly6) : Nat → Poly6
  | 0 => acc
  | n + 1 =>
    match acc with
    | [] => []
    | _ => Poly6.mulPow (Poly6.mul p acc) p n

def Poly6.powListAux (p acc : Poly6) : Nat → List Poly6
  | 0 => [acc]
  | n + 1 => acc :: Poly6.powListAux p (Poly6.mulFast p acc) n

def Poly6.powList (p : Poly6) (n : Nat) : List Poly6 :=
  Poly6.powListAux p Poly6.one n

def listGetPoly6 : List Poly6 → Nat → Poly6
  | [], _ => []
  | hd :: _, 0 => hd
  | _ :: tl, n + 1 => listGetPoly6 tl n

private theorem Poly6.eval_addAux {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (m1 : Mon6) (c1 : Int) (p1 : Poly6) (addP1 : Poly6 → Poly6)
    (hadd : ∀ q, Poly6.eval x r1 r2 r3 r4 r5 (addP1 q) =
      Poly6.eval x r1 r2 r3 r4 r5 p1 + Poly6.eval x r1 r2 r3 r4 r5 q)
    (q : Poly6) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.addAux m1 c1 addP1 q) =
      (CRing.intCast c1 * Mon6.eval x r1 r2 r3 r4 r5 m1 + Poly6.eval x r1 r2 r3 r4 r5 p1) +
        Poly6.eval x r1 r2 r3 r4 r5 q := by
  induction q with
  | nil => simp only [Poly6.addAux, Poly6.eval, hadd [], CRing.add_zero]
  | cons t2 p2 ih2 =>
    rcases t2 with ⟨m2, c2⟩
    simp only [Poly6.addAux]
    cases hcmp : Mon6.cmp m1 m2
    · rw [Poly6.eval, hadd ((m2, c2) :: p2)]
      simp only [Poly6.eval, CRing.add_assoc]
    · have hmeq : m1 = m2 := Mon6.cmp_eq hcmp
      cases hmeq
      dsimp only
      split
      · rename_i hc0
        have hc : c1 + c2 = 0 := intIsZero_eq hc0
        rw [hadd p2]
        simp only [Poly6.eval]
        let M := Mon6.eval x r1 r2 r3 r4 r5 m1
        have hsum : (CRing.intCast c1 : R) * M + (CRing.intCast c2 : R) * M = 0 := by
          rw [← CRing.right_distrib, ← CRing.intCast_add, hc, CRing.intCast_zero, CRing.zero_mul]
        calc
          Poly6.eval x r1 r2 r3 r4 r5 p1 + Poly6.eval x r1 r2 r3 r4 r5 p2
              = 0 + (Poly6.eval x r1 r2 r3 r4 r5 p1 + Poly6.eval x r1 r2 r3 r4 r5 p2) :=
                (CRing.zero_add _).symm
          _   = ((CRing.intCast c1 * M + CRing.intCast c2 * M) +
                 (Poly6.eval x r1 r2 r3 r4 r5 p1 + Poly6.eval x r1 r2 r3 r4 r5 p2)) := by rw [hsum]
          _   = (CRing.intCast c1 * M + Poly6.eval x r1 r2 r3 r4 r5 p1) +
                (CRing.intCast c2 * M + Poly6.eval x r1 r2 r3 r4 r5 p2) := by
                  rw [CRing.add_assoc, ← CRing.add_assoc (CRing.intCast c2 * M),
                      CRing.add_comm (CRing.intCast c2 * M) (Poly6.eval x r1 r2 r3 r4 r5 p1),
                      CRing.add_assoc (Poly6.eval x r1 r2 r3 r4 r5 p1), ← CRing.add_assoc]
      · rw [Poly6.eval, hadd p2, CRing.intCast_add, CRing.right_distrib]
        simp only [Poly6.eval]
        let A := CRing.intCast c1 * Mon6.eval x r1 r2 r3 r4 r5 m1
        let B := CRing.intCast c2 * Mon6.eval x r1 r2 r3 r4 r5 m1
        let E1 := Poly6.eval x r1 r2 r3 r4 r5 p1
        let E2 := Poly6.eval x r1 r2 r3 r4 r5 p2
        change (A + B) + (E1 + E2) = (A + E1) + (B + E2)
        rw [CRing.add_assoc, ← CRing.add_assoc B E1 E2, CRing.add_comm B E1,
            CRing.add_assoc E1 B E2, ← CRing.add_assoc]
    · rw [Poly6.eval, ih2]
      simp only [Poly6.eval]
      let A := CRing.intCast c1 * Mon6.eval x r1 r2 r3 r4 r5 m1
      let B := CRing.intCast c2 * Mon6.eval x r1 r2 r3 r4 r5 m2
      let E1 := Poly6.eval x r1 r2 r3 r4 r5 p1
      let E2 := Poly6.eval x r1 r2 r3 r4 r5 p2
      change B + ((A + E1) + E2) = (A + E1) + (B + E2)
      rw [← CRing.add_assoc, CRing.add_comm B (A + E1), CRing.add_assoc]

theorem Poly6.eval_add {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (p q : Poly6) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add p q) =
      Poly6.eval x r1 r2 r3 r4 r5 p + Poly6.eval x r1 r2 r3 r4 r5 q := by
  induction p generalizing q with
  | nil => simp [Poly6.add, Poly6.eval, CRing.zero_add]
  | cons t1 p1 ih1 =>
    rcases t1 with ⟨m1, c1⟩
    cases q with
    | nil => simp [Poly6.add, Poly6.eval, CRing.add_zero]
    | cons t2 p2 =>
      simp only [Poly6.add, Poly6.eval]
      exact Poly6.eval_addAux x r1 r2 r3 r4 r5 m1 c1 p1 (Poly6.add p1) ih1 (t2 :: p2)

theorem Poly6.eval_scale {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (k : Int) (p : Poly6) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.scale k p) =
      CRing.intCast k * Poly6.eval x r1 r2 r3 r4 r5 p := by
  simp only [Poly6.scale]
  split
  · rename_i hk0
    have hk : k = 0 := intIsZero_eq hk0
    subst hk; simp [Poly6.eval]
  · induction p with
    | nil => simp [Poly6.eval]
    | cons hd tl ih =>
      rcases hd with ⟨m, c⟩
      simp only [List.map, Poly6.eval, ih, CRing.intCast_mul, CRing.left_distrib, CRing.mul_assoc]

theorem Poly6.eval_mulTerm {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (m : Mon6) (c : Int) (p : Poly6) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.mulTerm m c p) =
      CRing.intCast c * Mon6.eval x r1 r2 r3 r4 r5 m * Poly6.eval x r1 r2 r3 r4 r5 p := by
  simp only [Poly6.mulTerm]
  split
  · rename_i hc0
    have hc : c = 0 := intIsZero_eq hc0
    subst hc; simp [Poly6.eval]
  · induction p with
    | nil => simp [Poly6.eval]
    | cons hd tl ih =>
      rcases hd with ⟨m', c'⟩
      simp only [List.map, Poly6.eval, ih, CRing.intCast_mul, Mon6.eval_add, CRing.left_distrib]
      congr 1
      exact mul_four_interchange (CRing.intCast c) (CRing.intCast c')
        (Mon6.eval x r1 r2 r3 r4 r5 m) (Mon6.eval x r1 r2 r3 r4 r5 m')

theorem Poly6.eval_mul {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (p q : Poly6) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.mul p q) =
      Poly6.eval x r1 r2 r3 r4 r5 p * Poly6.eval x r1 r2 r3 r4 r5 q := by
  induction p with
  | nil => simp [Poly6.mul, Poly6.eval]
  | cons hd tl ih =>
    rcases hd with ⟨m, c⟩
    cases tl with
    | nil =>
      simp only [Poly6.mul, Poly6.eval_mulTerm, Poly6.eval, CRing.add_zero]
    | cons hd2 tl2 =>
      simp only [Poly6.mul, Poly6.eval_add, Poly6.eval_mulTerm, ih, Poly6.eval, CRing.right_distrib]

theorem Poly6.eval_one {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) :
    Poly6.eval x r1 r2 r3 r4 r5 Poly6.one = 1 := by
  simp [Poly6.one, Poly6.eval, Mon6.eval]

theorem Poly6.eval_mulFast {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (p q : Poly6) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.mulFast p q) =
      Poly6.eval x r1 r2 r3 r4 r5 p * Poly6.eval x r1 r2 r3 r4 r5 q := by
  unfold Poly6.mulFast
  split
  · simp [Poly6.eval]
  · simp [Poly6.eval]
  · simp [Poly6.eval, Mon6.eval, CRing.one_mul]
  · simp [Poly6.eval, Mon6.eval, CRing.mul_one]
  · split
    · exact Poly6.eval_mul x r1 r2 r3 r4 r5 p q
    · rw [Poly6.eval_mul, CRing.mul_comm]

theorem Poly6.eval_pow {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R) (p : Poly6) (n : Nat) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.pow p n) =
      CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) n := by
  induction n with
  | zero => exact Poly6.eval_one x r1 r2 r3 r4 r5
  | succ k ih =>
    cases k with
    | zero => simp [Poly6.pow, CRing.pow, CRing.one_mul]
    | succ j =>
      simp only [Poly6.pow, Poly6.eval_mulFast, ih, CRing.pow, CRing.mul_comm]

theorem Poly6.eval_mulPow {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (acc p : Poly6) (n : Nat) :
    Poly6.eval x r1 r2 r3 r4 r5 (Poly6.mulPow acc p n) =
      Poly6.eval x r1 r2 r3 r4 r5 acc * CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) n := by
  induction n generalizing acc with
  | zero => simp [Poly6.mulPow, CRing.pow, CRing.mul_one]
  | succ k ih =>
    cases acc with
    | nil => simp [Poly6.mulPow, Poly6.eval, CRing.zero_mul]
    | cons hd tl =>
      simp only [Poly6.mulPow, ih, Poly6.eval_mul, CRing.pow]
      rw [CRing.mul_comm (Poly6.eval x r1 r2 r3 r4 r5 p) (Poly6.eval x r1 r2 r3 r4 r5 (hd :: tl)),
          CRing.mul_assoc,
          CRing.mul_comm (Poly6.eval x r1 r2 r3 r4 r5 p)
            (CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) k)]

private theorem Poly6.eval_powListAux {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p acc : Poly6) (n k : Nat) (hk : k ≤ n) :
    Poly6.eval x r1 r2 r3 r4 r5 (listGetPoly6 (Poly6.powListAux p acc n) k) =
      Poly6.eval x r1 r2 r3 r4 r5 acc * CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) k := by
  induction n generalizing acc k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0
    simp [Poly6.powListAux, listGetPoly6]
  | succ m ih =>
    cases k with
    | zero => simp [Poly6.powListAux, listGetPoly6]
    | succ j =>
      simp only [Poly6.powListAux, listGetPoly6]
      rw [ih (Poly6.mulFast p acc) j (by omega), Poly6.eval_mulFast]
      rw [CRing.mul_comm (Poly6.eval x r1 r2 r3 r4 r5 p) (Poly6.eval x r1 r2 r3 r4 r5 acc),
          CRing.mul_assoc]
      rw [CRing.mul_comm (Poly6.eval x r1 r2 r3 r4 r5 p)
            (CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) j)]
      rfl

theorem Poly6.eval_powList {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p : Poly6) (n k : Nat) (hk : k ≤ n) :
    Poly6.eval x r1 r2 r3 r4 r5 (listGetPoly6 (Poly6.powList p n) k) =
      CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) k := by
  unfold Poly6.powList
  rw [Poly6.eval_powListAux x r1 r2 r3 r4 r5 p Poly6.one n k hk, Poly6.eval_one, CRing.one_mul]

/-! ## 3. Verified 5-Variable Sparse Horner Evaluator & Master Soundness Bridge -/

def maxDegA6 : List (Nat × Nat × Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (a, _, _, _, _, _) :: rest => Nat.max a (maxDegA6 rest)

def getPow6Aux (p : Poly6) (kOrig : Nat) : List Poly6 → Nat → Poly6
  | hd :: _, 0 => hd
  | _ :: tl, n + 1 => getPow6Aux p kOrig tl n
  | [], _ => Poly6.pow p kOrig

private theorem getPow6Aux_eq_listGet {p : Poly6} {kOrig : Nat} :
    ∀ (l : List Poly6) (k : Nat), k < l.length → getPow6Aux p kOrig l k = listGetPoly6 l k
  | [], _, h => absurd h (Nat.not_lt_zero _)
  | _ :: _, 0, _ => rfl
  | _ :: tl, n + 1, h => getPow6Aux_eq_listGet tl n (Nat.lt_of_succ_lt_succ h)

private theorem getPow6Aux_of_ge {p : Poly6} {kOrig : Nat} :
    ∀ (l : List Poly6) (k : Nat), l.length ≤ k → getPow6Aux p kOrig l k = Poly6.pow p kOrig
  | [], _, _ => rfl
  | _ :: tl, 0, h => absurd h (by simp)
  | _ :: tl, n + 1, h => getPow6Aux_of_ge tl n (Nat.le_of_succ_le_succ h)

private theorem powListAux_length (p acc : Poly6) :
    ∀ n : Nat, (Poly6.powListAux p acc n).length = n + 1
  | 0 => rfl
  | n + 1 => by simp [Poly6.powListAux, powListAux_length p _ n]

theorem eval_getPow6 {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p : Poly6) (n k : Nat) :
    Poly6.eval x r1 r2 r3 r4 r5 (getPow6Aux p k (Poly6.powList p n) k) =
      CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) k := by
  have hlen : (Poly6.powList p n).length = n + 1 := powListAux_length p Poly6.one n
  by_cases hk : k ≤ n
  · rw [getPow6Aux_eq_listGet _ k (by omega)]
    exact Poly6.eval_powList x r1 r2 r3 r4 r5 p n k hk
  · rw [getPow6Aux_of_ge _ k (by omega)]
    exact Poly6.eval_pow x r1 r2 r3 r4 r5 p k

def insertWith {α : Type} (empty : α) (upd : α → α) (k : Nat) :
    List (Nat × α) → List (Nat × α)
  | [] => [(k, upd empty)]
  | (k', v') :: rest =>
    if Nat.beq k k' then (k', upd v') :: rest
    else if Nat.ble k k' then (k', v') :: insertWith empty upd k rest
    else (k, upd empty) :: (k', v') :: rest

def evalMap {R : Type u} [CRing R] {α : Type} (evalV : α → R) (r : R) :
    List (Nat × α) → R
  | [] => 0
  | (e, v) :: rest => evalV v * CRing.pow r e + evalMap evalV r rest

private theorem evalMap_insertWith {R : Type u} [CRing R] {α : Type}
    (evalV : α → R) (empty : α) (hempty : evalV empty = 0)
    (upd : α → α) (δ : R) (hupd : ∀ v, evalV (upd v) = δ + evalV v)
    (r : R) (k : Nat) (m : List (Nat × α)) :
    evalMap evalV r (insertWith empty upd k m) = δ * CRing.pow r k + evalMap evalV r m := by
  induction m with
  | nil =>
    simp only [insertWith, evalMap, hupd, hempty, CRing.add_zero]
  | cons hd tl ih =>
    rcases hd with ⟨k', v'⟩
    simp only [insertWith]
    split
    · rename_i heq
      have hk : k = k' := Nat.eq_of_beq_eq_true heq
      subst hk
      simp only [evalMap, hupd, CRing.right_distrib, CRing.add_assoc]
    · split
      · simp only [evalMap, ih]
        rw [← CRing.add_assoc, CRing.add_comm (evalV v' * CRing.pow r k') (δ * CRing.pow r k),
            CRing.add_assoc]
      · simp only [evalMap, hupd, hempty, CRing.add_zero]

def evalHornerAux {α : Type} (evalLeaf : α → Poly6) (p : Poly6)
    (acc : Poly6) (prevE : Nat) : List (Nat × α) → Poly6
  | [] => Poly6.mulPow acc p prevE
  | (e, c) :: rest =>
    let pc := evalLeaf c
    if Nat.ble e prevE then
      let acc' := Poly6.add (Poly6.mulPow acc p (prevE - e)) pc
      evalHornerAux evalLeaf p acc' e rest
    else
      Poly6.add (Poly6.mulPow acc p prevE)
        (Poly6.add (Poly6.mulPow pc p e) (evalHornerAux evalLeaf p [] 0 rest))

def evalHornerMap {α : Type} (evalLeaf : α → Poly6) (p : Poly6) : List (Nat × α) → Poly6
  | [] => []
  | (e, c) :: rest => evalHornerAux evalLeaf p (evalLeaf c) e rest

private theorem evalHornerAux_sound {R : Type u} [CRing R] {α : Type}
    (x r1 r2 r3 r4 r5 : R) (evalLeaf : α → Poly6) (evalV : α → R)
    (hleaf : ∀ c, Poly6.eval x r1 r2 r3 r4 r5 (evalLeaf c) = evalV c)
    (p : Poly6) (acc : Poly6) (prevE : Nat) (xs : List (Nat × α)) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalHornerAux evalLeaf p acc prevE xs) =
      Poly6.eval x r1 r2 r3 r4 r5 acc * CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p) prevE +
        evalMap evalV (Poly6.eval x r1 r2 r3 r4 r5 p) xs := by
  induction xs generalizing acc prevE with
  | nil =>
    simp only [evalHornerAux, evalMap, Poly6.eval_mulPow, CRing.add_zero]
  | cons hd tl ih =>
    rcases hd with ⟨e, c⟩
    simp only [evalHornerAux]
    split
    · rename_i hble
      have hle : e ≤ prevE := Nat.le_of_ble_eq_true hble
      have hsub : (prevE - e) + e = prevE := Nat.sub_add_cancel hle
      rw [ih, Poly6.eval_add, Poly6.eval_mulPow, hleaf c]
      simp only [evalMap]
      rw [CRing.right_distrib, CRing.mul_assoc, ← CRing.pow_add, hsub, CRing.add_assoc]
    · simp only [evalMap, Poly6.eval_add, Poly6.eval_mulPow, hleaf c]
      rw [ih [] 0]
      simp [Poly6.eval, CRing.zero_add]

private theorem evalHornerMap_sound {R : Type u} [CRing R] {α : Type}
    (x r1 r2 r3 r4 r5 : R) (evalLeaf : α → Poly6) (evalV : α → R)
    (hleaf : ∀ c, Poly6.eval x r1 r2 r3 r4 r5 (evalLeaf c) = evalV c)
    (p : Poly6) (xs : List (Nat × α)) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalHornerMap evalLeaf p xs) =
      evalMap evalV (Poly6.eval x r1 r2 r3 r4 r5 p) xs := by
  cases xs with
  | nil => rfl
  | cons hd tl =>
    rcases hd with ⟨e, c⟩
    simp only [evalHornerMap, evalMap]
    rw [evalHornerAux_sound x r1 r2 r3 r4 r5 evalLeaf evalV hleaf p (evalLeaf c) e tl, hleaf c]

abbrev HMap1 := List (Nat × Int)
abbrev HMap2 := List (Nat × HMap1)
abbrev HMap3 := List (Nat × HMap2)
abbrev HMap4 := List (Nat × HMap3)
abbrev HMap5 := List (Nat × HMap4)

def addToHMap5 (a b c d e : Nat) (cf : Int) (m : HMap5) : HMap5 :=
  insertWith [] (insertWith [] (insertWith [] (insertWith []
    (insertWith (0 : Int) (fun z => cf + z) a) b) c) d) e m

def buildHMap5 : List (Nat × Nat × Nat × Nat × Nat × Int) → HMap5
  | [] => []
  | (a, b, c, d, e, cf) :: rest => addToHMap5 a b c d e cf (buildHMap5 rest)

def evalHMap1Poly6 (p1 : Poly6) (p1s : List Poly6) : HMap1 → Poly6
  | [] => []
  | (a, cf) :: rest =>
    Poly6.add (Poly6.scale cf (getPow6Aux p1 a p1s a)) (evalHMap1Poly6 p1 p1s rest)

private theorem evalHMap1Poly6_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p1 : Poly6) (ma : Nat) (m1 : HMap1) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalHMap1Poly6 p1 (Poly6.powList p1 ma) m1) =
      evalMap (fun cf : Int => (CRing.intCast cf : R)) (Poly6.eval x r1 r2 r3 r4 r5 p1) m1 := by
  induction m1 with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, cf⟩
    simp only [evalHMap1Poly6, evalMap, Poly6.eval_add, Poly6.eval_scale,
      eval_getPow6 x r1 r2 r3 r4 r5 p1 ma a, ih]

def evalPentvarPoly6 (p1 p2 p3 p4 p5 : Poly6)
    (terms : List (Nat × Nat × Nat × Nat × Nat × Int)) : Poly6 :=
  let p1s := Poly6.powList p1 (maxDegA6 terms)
  let hm := buildHMap5 terms
  evalHornerMap
    (evalHornerMap
      (evalHornerMap
        (evalHornerMap (evalHMap1Poly6 p1 p1s) p2) p3) p4) p5 hm

private theorem evalHMap5_build {R : Type u} [CRing R] (v1 v2 v3 v4 v5 : R)
    (terms : List (Nat × Nat × Nat × Nat × Nat × Int)) :
    evalMap (evalMap (evalMap (evalMap (evalMap (fun cf : Int => (CRing.intCast cf : R)) v1) v2) v3) v4) v5
      (buildHMap5 terms) =
      evalPentvar v1 v2 v3 v4 v5
        (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, (1 : R) * CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, d, e, cf⟩
    simp only [buildHMap5, addToHMap5, List.map, evalPentvar]
    have h1 : ∀ m1 : HMap1,
        evalMap (fun z : Int => (CRing.intCast z : R)) v1
          (insertWith (0 : Int) (fun z => cf + z) a m1) =
          CRing.intCast cf * CRing.pow v1 a +
            evalMap (fun z : Int => (CRing.intCast z : R)) v1 m1 :=
      fun m1 => evalMap_insertWith (fun z : Int => (CRing.intCast z : R)) 0 CRing.intCast_zero
        (fun z => cf + z) (CRing.intCast cf) (fun z => CRing.intCast_add cf z) v1 a m1
    have h2 : ∀ m2 : HMap2,
        evalMap (evalMap (fun z : Int => (CRing.intCast z : R)) v1) v2
          (insertWith [] (insertWith (0 : Int) (fun z => cf + z) a) b m2) =
          (CRing.intCast cf * CRing.pow v1 a) * CRing.pow v2 b +
            evalMap (evalMap (fun z : Int => (CRing.intCast z : R)) v1) v2 m2 :=
      fun m2 => evalMap_insertWith _ [] rfl _ _ h1 v2 b m2
    have h3 : ∀ m3 : HMap3,
        evalMap (evalMap (evalMap (fun z : Int => (CRing.intCast z : R)) v1) v2) v3
          (insertWith [] (insertWith [] (insertWith (0 : Int) (fun z => cf + z) a) b) c m3) =
          ((CRing.intCast cf * CRing.pow v1 a) * CRing.pow v2 b) * CRing.pow v3 c +
            evalMap (evalMap (evalMap (fun z : Int => (CRing.intCast z : R)) v1) v2) v3 m3 :=
      fun m3 => evalMap_insertWith _ [] rfl _ _ h2 v3 c m3
    have h4 : ∀ m4 : HMap4,
        evalMap (evalMap (evalMap (evalMap (fun z : Int => (CRing.intCast z : R)) v1) v2) v3) v4
          (insertWith [] (insertWith [] (insertWith [] (insertWith (0 : Int) (fun z => cf + z) a) b) c) d m4) =
          (((CRing.intCast cf * CRing.pow v1 a) * CRing.pow v2 b) * CRing.pow v3 c) * CRing.pow v4 d +
            evalMap (evalMap (evalMap (evalMap (fun z : Int => (CRing.intCast z : R)) v1) v2) v3) v4 m4 :=
      fun m4 => evalMap_insertWith _ [] rfl _ _ h3 v4 d m4
    rw [evalMap_insertWith _ [] rfl _ _ h4 v5 e (buildHMap5 tl), ih]
    congr 1
    rw [CRing.one_mul]
    simp only [CRing.mul_assoc]

theorem evalPentvarPoly6_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p1 p2 p3 p4 p5 : Poly6) (terms : List (Nat × Nat × Nat × Nat × Nat × Int)) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalPentvarPoly6 p1 p2 p3 p4 p5 terms) =
      evalPentvar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
        (Poly6.eval x r1 r2 r3 r4 r5 p3) (Poly6.eval x r1 r2 r3 r4 r5 p4)
        (Poly6.eval x r1 r2 r3 r4 r5 p5)
        (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, (1 : R) * CRing.intCast cf)) := by
  unfold evalPentvarPoly6
  rw [evalHornerMap_sound x r1 r2 r3 r4 r5 _ _
        (fun m4 => evalHornerMap_sound x r1 r2 r3 r4 r5 _ _
          (fun m3 => evalHornerMap_sound x r1 r2 r3 r4 r5 _ _
            (fun m2 => evalHornerMap_sound x r1 r2 r3 r4 r5 _ _
              (fun m1 => evalHMap1Poly6_sound x r1 r2 r3 r4 r5 p1 (maxDegA6 terms) m1) p2 m2)
            p3 m3)
          p4 m4)
        p5 (buildHMap5 terms)]
  exact evalHMap5_build _ _ _ _ _ terms

def evalBivarPoly6 (p1 p2 : Poly6) : List (Nat × Nat × Int) → Poly6
  | [] => []
  | (a, b, cf) :: rest =>
    Poly6.add (Poly6.scale cf (Poly6.mulFast (Poly6.pow p1 a) (Poly6.pow p2 b)))
      (evalBivarPoly6 p1 p2 rest)

theorem evalBivarPoly6_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p1 p2 : Poly6) (terms : List (Nat × Nat × Int)) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalBivarPoly6 p1 p2 terms) =
      evalBivar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
        (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, cf⟩
    simp only [evalBivarPoly6, List.map, evalBivar, Poly6.eval_add, Poly6.eval_scale,
      Poly6.eval_mulFast, Poly6.eval_pow, ih]

def evalTrivarPoly6 (p1 p2 p3 : Poly6) : List (Nat × Nat × Nat × Int) → Poly6
  | [] => []
  | (a, b, c, cf) :: rest =>
    Poly6.add
      (Poly6.scale cf (Poly6.mulFast (Poly6.pow p1 a) (Poly6.mulFast (Poly6.pow p2 b) (Poly6.pow p3 c))))
      (evalTrivarPoly6 p1 p2 p3 rest)

theorem evalTrivarPoly6_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p1 p2 p3 : Poly6) (terms : List (Nat × Nat × Nat × Int)) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalTrivarPoly6 p1 p2 p3 terms) =
      evalTrivar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
        (Poly6.eval x r1 r2 r3 r4 r5 p3)
        (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, cf⟩
    simp only [evalTrivarPoly6, List.map, evalTrivar, Poly6.eval_add, Poly6.eval_scale,
      Poly6.eval_mulFast, Poly6.eval_pow, ih]

def evalQuadvarPoly6 (p1 p2 p3 p4 : Poly6) : List (Nat × Nat × Nat × Nat × Int) → Poly6
  | [] => []
  | (a, b, c, d, cf) :: rest =>
    Poly6.add
      (Poly6.scale cf
        (Poly6.mulFast (Poly6.pow p1 a)
          (Poly6.mulFast (Poly6.pow p2 b) (Poly6.mulFast (Poly6.pow p3 c) (Poly6.pow p4 d)))))
      (evalQuadvarPoly6 p1 p2 p3 p4 rest)

theorem evalQuadvarPoly6_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 r5 : R)
    (p1 p2 p3 p4 : Poly6) (terms : List (Nat × Nat × Nat × Nat × Int)) :
    Poly6.eval x r1 r2 r3 r4 r5 (evalQuadvarPoly6 p1 p2 p3 p4 terms) =
      evalQuadvar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
        (Poly6.eval x r1 r2 r3 r4 r5 p3) (Poly6.eval x r1 r2 r3 r4 r5 p4)
        (terms.map fun (a, b, c, d, cf) => (a, b, c, d, CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, d, cf⟩
    simp only [evalQuadvarPoly6, List.map, evalQuadvar, Poly6.eval_add, Poly6.eval_scale,
      Poly6.eval_mulFast, Poly6.eval_pow, ih]

def exec6PolyAux :
    List Pass6PassiveInstr → Poly6 × Poly6 × Poly6 × Poly6 × Poly6 × Poly6 →
      Poly6 × Poly6 × Poly6 × Poly6 × Poly6 × Poly6
  | [], st => st
  | .addOut terms :: rest, (po, p1, p2, p3, p4, p5) =>
    exec6PolyAux rest (Poly6.add po (evalPentvarPoly6 p1 p2 p3 p4 p5 terms), p1, p2, p3, p4, p5)
  | .addWorkR2 c d :: rest, (po, p1, p2, p3, p4, p5) =>
    exec6PolyAux rest (po, p1, Poly6.add p2 (Poly6.scale c (Poly6.pow p1 d)), p3, p4, p5)
  | .addWorkR3 terms :: rest, (po, p1, p2, p3, p4, p5) =>
    exec6PolyAux rest (po, p1, p2, Poly6.add p3 (evalBivarPoly6 p1 p2 terms), p4, p5)
  | .addWorkR4 terms :: rest, (po, p1, p2, p3, p4, p5) =>
    exec6PolyAux rest (po, p1, p2, p3, Poly6.add p4 (evalTrivarPoly6 p1 p2 p3 terms), p5)
  | .addWorkR5 terms :: rest, (po, p1, p2, p3, p4, p5) =>
    exec6PolyAux rest (po, p1, p2, p3, p4, Poly6.add p5 (evalQuadvarPoly6 p1 p2 p3 p4 terms))
  | .addInputR1 α :: rest, (po, p1, p2, p3, p4, p5) =>
    exec6PolyAux rest (po, Poly6.add p1 (Poly6.scale α [(⟨1, 0, 0, 0, 0, 0⟩, 1)]), p2, p3, p4, p5)

def exec6Poly (p : List Pass6PassiveInstr) :
    Poly6 × Poly6 × Poly6 × Poly6 × Poly6 × Poly6 :=
  exec6PolyAux p
    ([], [(⟨0, 1, 0, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0, 0⟩, 1)],
     [(⟨0, 0, 0, 1, 0, 0⟩, 1)], [(⟨0, 0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 0, 1⟩, 1)])

theorem exec6PolyAux_append (p q : List Pass6PassiveInstr)
    (st : Poly6 × Poly6 × Poly6 × Poly6 × Poly6 × Poly6) :
    exec6PolyAux (p ++ q) st = exec6PolyAux q (exec6PolyAux p st) := by
  induction p generalizing st with
  | nil => rfl
  | cons hd tl ih =>
    rcases st with ⟨po, p1, p2, p3, p4, p5⟩
    cases hd <;> exact ih _

theorem exec6PolyAux_addOut_eq (F : List (Nat × Nat × Nat × Nat × Nat × Int))
    (po p1 p2 p3 p4 p5 d : Poly6)
    (hd : evalPentvarPoly6 p1 p2 p3 p4 p5 F = d) :
    exec6PolyAux [.addOut F] (po, p1, p2, p3, p4, p5) =
      (Poly6.add po d, p1, p2, p3, p4, p5) := by
  simp only [exec6PolyAux, hd]

def isWorkOnly6 : Pass6PassiveInstr → Bool
  | .addOut _ => false
  | _ => true

theorem exec6PolyAux_workOnly (p : List Pass6PassiveInstr)
    (hw : p.all isWorkOnly6 = true)
    (po p1 p2 p3 p4 p5 p1' p2' p3' p4' p5' : Poly6)
    (h0 : exec6PolyAux p ([], p1, p2, p3, p4, p5) = ([], p1', p2', p3', p4', p5')) :
    exec6PolyAux p (po, p1, p2, p3, p4, p5) = (po, p1', p2', p3', p4', p5') := by
  induction p generalizing p1 p2 p3 p4 p5 with
  | nil =>
    simp only [exec6PolyAux, Prod.mk.injEq, true_and] at h0 ⊢
    exact h0
  | cons hd tl ih =>
    cases hd with
    | addOut _ => simp [List.all, isWorkOnly6] at hw
    | addWorkR2 c d =>
      simp only [List.all, isWorkOnly6, Bool.true_and] at hw
      exact ih hw _ _ _ _ _ h0
    | addWorkR3 t =>
      simp only [List.all, isWorkOnly6, Bool.true_and] at hw
      exact ih hw _ _ _ _ _ h0
    | addWorkR4 t =>
      simp only [List.all, isWorkOnly6, Bool.true_and] at hw
      exact ih hw _ _ _ _ _ h0
    | addWorkR5 t =>
      simp only [List.all, isWorkOnly6, Bool.true_and] at hw
      exact ih hw _ _ _ _ _ h0
    | addInputR1 α =>
      simp only [List.all, isWorkOnly6, Bool.true_and] at hw
      exact ih hw _ _ _ _ _ h0

private theorem exec6PolyAux_sound {R : Type u} [CRing R] (x o r1 r2 r3 r4 r5 : R)
    (p : List Pass6PassiveInstr) (po p1 p2 p3 p4 p5 : Poly6) :
    Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut (1 : R) p)
      (o + Poly6.eval x r1 r2 r3 r4 r5 po, Poly6.eval x r1 r2 r3 r4 r5 p1,
       Poly6.eval x r1 r2 r3 r4 r5 p2, Poly6.eval x r1 r2 r3 r4 r5 p3,
       Poly6.eval x r1 r2 r3 r4 r5 p4, Poly6.eval x r1 r2 r3 r4 r5 p5) =
      let res := exec6PolyAux p (po, p1, p2, p3, p4, p5)
      (o + Poly6.eval x r1 r2 r3 r4 r5 res.1, Poly6.eval x r1 r2 r3 r4 r5 res.2.1,
       Poly6.eval x r1 r2 r3 r4 r5 res.2.2.1, Poly6.eval x r1 r2 r3 r4 r5 res.2.2.2.1,
       Poly6.eval x r1 r2 r3 r4 r5 res.2.2.2.2.1, Poly6.eval x r1 r2 r3 r4 r5 res.2.2.2.2.2) := by
  induction p generalizing po p1 p2 p3 p4 p5 with
  | nil => rfl
  | cons instr rest ih =>
    cases instr with
    | addOut terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec, exec6PolyAux]
      have h1 : o + Poly6.eval x r1 r2 r3 r4 r5 po +
          evalPentvar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
            (Poly6.eval x r1 r2 r3 r4 r5 p3) (Poly6.eval x r1 r2 r3 r4 r5 p4)
            (Poly6.eval x r1 r2 r3 r4 r5 p5)
            (terms.map fun (a, b, c, d, e, cf) => (a, b, c, d, e, (1 : R) * CRing.intCast cf)) =
          o + Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add po (evalPentvarPoly6 p1 p2 p3 p4 p5 terms)) := by
        rw [Poly6.eval_add, evalPentvarPoly6_sound, CRing.add_assoc]
      rw [h1]
      exact ih (Poly6.add po (evalPentvarPoly6 p1 p2 p3 p4 p5 terms)) p1 p2 p3 p4 p5
    | addWorkR2 c d =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec, exec6PolyAux]
      have h1 : Poly6.eval x r1 r2 r3 r4 r5 p2 +
          CRing.intCast c * CRing.pow (Poly6.eval x r1 r2 r3 r4 r5 p1) d =
          Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add p2 (Poly6.scale c (Poly6.pow p1 d))) := by
        rw [Poly6.eval_add, Poly6.eval_scale, Poly6.eval_pow]
      rw [h1]
      exact ih po p1 (Poly6.add p2 (Poly6.scale c (Poly6.pow p1 d))) p3 p4 p5
    | addWorkR3 terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec, exec6PolyAux]
      have h1 : Poly6.eval x r1 r2 r3 r4 r5 p3 +
          evalBivar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
            (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)) =
          Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add p3 (evalBivarPoly6 p1 p2 terms)) := by
        rw [Poly6.eval_add, evalBivarPoly6_sound]
      rw [h1]
      exact ih po p1 p2 (Poly6.add p3 (evalBivarPoly6 p1 p2 terms)) p4 p5
    | addWorkR4 terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec, exec6PolyAux]
      have h1 : Poly6.eval x r1 r2 r3 r4 r5 p4 +
          evalTrivar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
            (Poly6.eval x r1 r2 r3 r4 r5 p3)
            (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf)) =
          Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add p4 (evalTrivarPoly6 p1 p2 p3 terms)) := by
        rw [Poly6.eval_add, evalTrivarPoly6_sound]
      rw [h1]
      exact ih po p1 p2 p3 (Poly6.add p4 (evalTrivarPoly6 p1 p2 p3 terms)) p5
    | addWorkR5 terms =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec, exec6PolyAux]
      have h1 : Poly6.eval x r1 r2 r3 r4 r5 p5 +
          evalQuadvar (Poly6.eval x r1 r2 r3 r4 r5 p1) (Poly6.eval x r1 r2 r3 r4 r5 p2)
            (Poly6.eval x r1 r2 r3 r4 r5 p3) (Poly6.eval x r1 r2 r3 r4 r5 p4)
            (terms.map fun (a, b, c, d, cf) => (a, b, c, d, CRing.intCast cf)) =
          Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add p5 (evalQuadvarPoly6 p1 p2 p3 p4 terms)) := by
        rw [Poly6.eval_add, evalQuadvarPoly6_sound]
      rw [h1]
      exact ih po p1 p2 p3 p4 (Poly6.add p5 (evalQuadvarPoly6 p1 p2 p3 p4 terms))
    | addInputR1 α =>
      simp only [Pass6PassiveProg.scaleOut, List.map, Pass6PassiveInstr.scaleOut,
        Pass6PassiveProg.exec, Pass6PassiveInstrR.exec, exec6PolyAux]
      have hx : Poly6.eval x r1 r2 r3 r4 r5 (Poly6.scale α [(⟨1, 0, 0, 0, 0, 0⟩, 1)]) =
          CRing.intCast α * x := by
        simp [Poly6.eval_scale, Poly6.eval, Mon6.eval, CRing.one_mul]
      have h1 : Poly6.eval x r1 r2 r3 r4 r5 p1 + CRing.intCast α * x =
          Poly6.eval x r1 r2 r3 r4 r5 (Poly6.add p1 (Poly6.scale α [(⟨1, 0, 0, 0, 0, 0⟩, 1)])) := by
        rw [Poly6.eval_add, hx]
      rw [h1]
      exact ih po (Poly6.add p1 (Poly6.scale α [(⟨1, 0, 0, 0, 0, 0⟩, 1)])) p2 p3 p4 p5

/-- Master soundness bridge for 6-register passive programs over arbitrary `CRing R`. -/
theorem exec6Poly_certifies_monic {R : Type u} [CRing R]
    (p : List Pass6PassiveInstr) (N : Nat) (D : Int)
    (hcert : exec6Poly p =
      ([(⟨N, 0, 0, 0, 0, 0⟩, D)], [(⟨0, 1, 0, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0, 0⟩, 1)],
       [(⟨0, 0, 0, 1, 0, 0⟩, 1)], [(⟨0, 0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 0, 1⟩, 1)]))
    (invD : R) (hinv : invD * CRing.intCast D = 1) (x o r1 r2 r3 r4 r5 : R) :
    Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut invD p) (o, r1, r2, r3, r4, r5) =
      (o + CRing.pow x N, r1, r2, r3, r4, r5) := by
  have h1 := exec6PolyAux_sound (R := R) x o r1 r2 r3 r4 r5 p
    [] [(⟨0, 1, 0, 0, 0, 0⟩, 1)] [(⟨0, 0, 1, 0, 0, 0⟩, 1)]
    [(⟨0, 0, 0, 1, 0, 0⟩, 1)] [(⟨0, 0, 0, 0, 1, 0⟩, 1)] [(⟨0, 0, 0, 0, 0, 1⟩, 1)]
  have he0 : Poly6.eval x r1 r2 r3 r4 r5 [] = (0 : R) := rfl
  have he1 : Poly6.eval x r1 r2 r3 r4 r5 [(⟨0, 1, 0, 0, 0, 0⟩, 1)] = r1 := by
    simp [Poly6.eval, Mon6.eval, CRing.one_mul]
  have he2 : Poly6.eval x r1 r2 r3 r4 r5 [(⟨0, 0, 1, 0, 0, 0⟩, 1)] = r2 := by
    simp [Poly6.eval, Mon6.eval, CRing.one_mul]
  have he3 : Poly6.eval x r1 r2 r3 r4 r5 [(⟨0, 0, 0, 1, 0, 0⟩, 1)] = r3 := by
    simp [Poly6.eval, Mon6.eval, CRing.one_mul]
  have he4 : Poly6.eval x r1 r2 r3 r4 r5 [(⟨0, 0, 0, 0, 1, 0⟩, 1)] = r4 := by
    simp [Poly6.eval, Mon6.eval, CRing.one_mul]
  have he5 : Poly6.eval x r1 r2 r3 r4 r5 [(⟨0, 0, 0, 0, 0, 1⟩, 1)] = r5 := by
    simp [Poly6.eval, Mon6.eval, CRing.one_mul]
  rw [he0, he1, he2, he3, he4, he5, CRing.add_zero] at h1
  change Pass6PassiveProg.exec x (Pass6PassiveProg.scaleOut (1 : R) p) (o, r1, r2, r3, r4, r5) =
    let res := exec6Poly p
    (o + Poly6.eval x r1 r2 r3 r4 r5 res.1, Poly6.eval x r1 r2 r3 r4 r5 res.2.1,
     Poly6.eval x r1 r2 r3 r4 r5 res.2.2.1, Poly6.eval x r1 r2 r3 r4 r5 res.2.2.2.1,
     Poly6.eval x r1 r2 r3 r4 r5 res.2.2.2.2.1, Poly6.eval x r1 r2 r3 r4 r5 res.2.2.2.2.2) at h1
  rw [hcert] at h1
  simp only [Poly6.eval, Mon6.eval, CRing.pow_zero, CRing.pow_one, CRing.mul_one, CRing.add_zero,
    CRing.intCast_one, CRing.one_mul] at h1
  have hscale := Pass6PassiveProg.exec_scaleOut (R := R) invD x o o r1 r2 r3 r4 r5 p
  have h2 := hscale.1
  have h3 := hscale.2 (CRing.intCast D * CRing.pow x N) (by rw [h1])
  rw [h1] at h2
  have hprod : invD * (CRing.intCast D * CRing.pow x N) = CRing.pow x N := by
    rw [← CRing.mul_assoc, hinv, CRing.one_mul]
  rw [hprod] at h3
  exact Prod.ext h3 h2

end CatalyticN11
