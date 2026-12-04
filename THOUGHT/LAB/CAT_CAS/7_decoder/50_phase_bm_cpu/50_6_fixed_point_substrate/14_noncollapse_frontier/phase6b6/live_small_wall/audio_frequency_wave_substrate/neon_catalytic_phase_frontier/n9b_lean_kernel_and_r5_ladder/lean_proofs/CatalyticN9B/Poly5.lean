-- SPDX-License-Identifier: Apache-2.0
import CatalyticN9B.CommRing
import CatalyticN9B.Poly3
import CatalyticN9B.Poly4

/-!
# Five-Register Passive Model & Sparse 5-Variable Kernel Reflection (`CatalyticN9B.Poly5`)

Literal Vinciguerra Definition 2.2 passive-output 5-register model on `(O, r1, r2, r3, r4)`:
  * `addOut terms`:   `O ← O + ∑ (a, b, c, d, cf) => cf * r1^a * r2^b * r3^c * r4^d` (0 accesses; passive!)
  * `addWorkR2 c d`:  `r2 ← r2 + c * r1^d`                                            (0 accesses)
  * `addWorkR3 t`:    `r3 ← r3 + ∑ (a, b, cf) => cf * r1^a * r2^b`                    (0 accesses; triangular)
  * `addWorkR4 t`:    `r4 ← r4 + ∑ (a, b, c, cf) => cf * r1^a * r2^b * r3^c`          (0 accesses; triangular)
  * `addInputR1 α`:   `r1 ← r1 + α * x`                                               (**1 input access**)

Proves the complete `CRing R` soundness bridge `exec5Poly_certifies_monic` using a
fast structurally-recursive sparse 5-variable polynomial reducer (`Poly5`) with
precomputed power tables (`powList`) for pure kernel `rfl` certification.
-/

namespace CatalyticN9B

universe u

/-! ## 1. Literal 5-Register Passive-Output Register Program Model (Vinciguerra Def. 2.2) -/

inductive Pass5PassiveInstrR (R : Type u) where
  | addOut (terms : List (Nat × Nat × Nat × Nat × R)) : Pass5PassiveInstrR R
  | addWorkR2 (coeff : R) (deg : Nat) : Pass5PassiveInstrR R
  | addWorkR3 (terms : List (Nat × Nat × R)) : Pass5PassiveInstrR R
  | addWorkR4 (terms : List (Nat × Nat × Nat × R)) : Pass5PassiveInstrR R
  | addInputR1 (alpha : R) : Pass5PassiveInstrR R

abbrev Pass5PassiveInstr := Pass5PassiveInstrR Int

def Pass5PassiveProg.accesses {R : Type u} : List (Pass5PassiveInstrR R) → Nat
  | [] => 0
  | .addOut _ :: rest => Pass5PassiveProg.accesses rest
  | .addWorkR2 _ _ :: rest => Pass5PassiveProg.accesses rest
  | .addWorkR3 _ :: rest => Pass5PassiveProg.accesses rest
  | .addWorkR4 _ :: rest => Pass5PassiveProg.accesses rest
  | .addInputR1 _ :: rest => 1 + Pass5PassiveProg.accesses rest

def evalQuadvar {R : Type u} [CRing R] (r1 r2 r3 r4 : R) :
    List (Nat × Nat × Nat × Nat × R) → R
  | [] => 0
  | (a, b, c, d, cf) :: rest =>
    cf * (CRing.pow r1 a * (CRing.pow r2 b * (CRing.pow r3 c * CRing.pow r4 d))) +
      evalQuadvar r1 r2 r3 r4 rest

def Pass5PassiveInstrR.exec {R : Type u} [CRing R] (x : R) (st : R × R × R × R × R) :
    Pass5PassiveInstrR R → R × R × R × R × R
  | .addOut terms =>
    (st.1 + evalQuadvar st.2.1 st.2.2.1 st.2.2.2.1 st.2.2.2.2 terms,
     st.2.1, st.2.2.1, st.2.2.2.1, st.2.2.2.2)
  | .addWorkR2 c d =>
    (st.1, st.2.1, st.2.2.1 + c * CRing.pow st.2.1 d, st.2.2.2.1, st.2.2.2.2)
  | .addWorkR3 terms =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2.1 + evalBivar st.2.1 st.2.2.1 terms, st.2.2.2.2)
  | .addWorkR4 terms =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2.1,
     st.2.2.2.2 + evalTrivar st.2.1 st.2.2.1 st.2.2.2.1 terms)
  | .addInputR1 α =>
    (st.1, st.2.1 + α * x, st.2.2.1, st.2.2.2.1, st.2.2.2.2)

def Pass5PassiveProg.exec {R : Type u} [CRing R] (x : R) :
    List (Pass5PassiveInstrR R) → (R × R × R × R × R) → (R × R × R × R × R)
  | [], st => st
  | i :: rest, st => Pass5PassiveProg.exec x rest (i.exec x st)

def Pass5PassiveInstr.scaleOut {R : Type u} [CRing R] (s : R) :
    Pass5PassiveInstr → Pass5PassiveInstrR R
  | .addOut terms =>
    .addOut (terms.map fun (a, b, c, d, cf) => (a, b, c, d, s * CRing.intCast cf))
  | .addWorkR2 c d => .addWorkR2 (CRing.intCast c) d
  | .addWorkR3 terms => .addWorkR3 (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf))
  | .addWorkR4 terms => .addWorkR4 (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf))
  | .addInputR1 α => .addInputR1 (CRing.intCast α)

def Pass5PassiveProg.scaleOut {R : Type u} [CRing R] (s : R) (p : List Pass5PassiveInstr) :
    List (Pass5PassiveInstrR R) :=
  p.map (Pass5PassiveInstr.scaleOut s)

def step5Strang (F : List (Nat × Nat × Nat × Nat × Int)) (h2 c_r1 : Int)
    (h3 : List (Nat × Nat × Int)) (h4 : List (Nat × Nat × Nat × Int)) :
    List Pass5PassiveInstr :=
  let h3Neg := h3.map fun (a, b, cf) => (a, b, -cf)
  let h4Neg := h4.map fun (a, b, c, cf) => (a, b, c, -cf)
  [.addOut F, .addWorkR4 h4, .addWorkR3 h3, .addWorkR2 h2 2,
   .addInputR1 c_r1,
   .addWorkR2 (-h2) 2, .addWorkR3 h3Neg, .addWorkR4 h4Neg]

theorem Pass5PassiveProg.scaleOut_accesses {R : Type u} [CRing R] (s : R)
    (p : List Pass5PassiveInstr) :
    Pass5PassiveProg.accesses (Pass5PassiveProg.scaleOut s p) = Pass5PassiveProg.accesses p := by
  induction p with
  | nil => rfl
  | cons i rest ih =>
    cases i <;>
      exact (by
        change Pass5PassiveProg.accesses
          (Pass5PassiveInstr.scaleOut s _ :: Pass5PassiveProg.scaleOut s rest) = _
        simp only [Pass5PassiveInstr.scaleOut, Pass5PassiveProg.accesses, ih])

private theorem evalQuadvar_scale {R : Type u} [CRing R] (s r1 r2 r3 r4 : R)
    (terms : List (Nat × Nat × Nat × Nat × Int)) :
    evalQuadvar r1 r2 r3 r4
      (terms.map fun (a, b, c, d, cf) => (a, b, c, d, s * CRing.intCast cf)) =
      s * evalQuadvar r1 r2 r3 r4
        (terms.map fun (a, b, c, d, cf) => (a, b, c, d, CRing.intCast cf)) := by
  induction terms with
  | nil => simp [evalQuadvar]
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, d, cf⟩
    simp only [List.map, evalQuadvar, ih, CRing.left_distrib, CRing.mul_assoc]

theorem Pass5PassiveProg.exec_scaleOut {R : Type u} [CRing R] (s x o o' r1 r2 r3 r4 : R)
    (p : List Pass5PassiveInstr) :
    let res1 := Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut (1 : R) p) (o, r1, r2, r3, r4)
    let resS := Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut s p) (o', r1, r2, r3, r4)
    resS.2 = res1.2 ∧
    ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ := by
  induction p generalizing o o' r1 r2 r3 r4 with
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
      change let res1 := Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut (1 : R) rest)
               (o + evalQuadvar r1 r2 r3 r4 (terms.map fun (a, b, c, d, cf) => (a, b, c, d, (1 : R) * CRing.intCast cf)),
                r1, r2, r3, r4)
             let resS := Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut s rest)
               (o' + evalQuadvar r1 r2 r3 r4 (terms.map fun (a, b, c, d, cf) => (a, b, c, d, s * CRing.intCast cf)),
                r1, r2, r3, r4)
             resS.2 = res1.2 ∧ ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ
      let raw := evalQuadvar r1 r2 r3 r4 (terms.map fun (a, b, c, d, cf) => (a, b, c, d, CRing.intCast cf))
      have h1 : evalQuadvar r1 r2 r3 r4
          (terms.map fun (a, b, c, d, cf) => (a, b, c, d, (1 : R) * CRing.intCast cf)) = raw := by
        rw [evalQuadvar_scale, CRing.one_mul]
      have hS : evalQuadvar r1 r2 r3 r4
          (terms.map fun (a, b, c, d, cf) => (a, b, c, d, s * CRing.intCast cf)) = s * raw :=
        evalQuadvar_scale s r1 r2 r3 r4 terms
      rw [h1, hS]
      have hrec := ih (o + raw) (o' + s * raw) r1 r2 r3 r4
      refine ⟨hrec.1, ?_⟩
      intro Δ hΔ
      have hΔ' : (Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut (1 : R) rest)
          (o + raw, r1, r2, r3, r4)).1 = (o + raw) + (Δ + -raw) := by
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
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec]
      exact ih o o' r1 (r2 + CRing.intCast c * CRing.pow r1 d) r3 r4
    | addWorkR3 terms =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec]
      exact ih o o' r1 r2 (r3 + evalBivar r1 r2 (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf))) r4
    | addWorkR4 terms =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec]
      exact ih o o' r1 r2 r3
        (r4 + evalTrivar r1 r2 r3 (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf)))
    | addInputR1 α =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec]
      exact ih o o' (r1 + CRing.intCast α * x) r2 r3 r4

/-! ## 2. Verified Sparse 5-Variable Integer Polynomial Reducer (`Poly5`) -/

structure Mon5 where
  dx : Nat
  d1 : Nat
  d2 : Nat
  d3 : Nat
  d4 : Nat
  deriving DecidableEq

def Mon5.lt (a b : Mon5) : Bool :=
  if a.dx != b.dx then a.dx < b.dx
  else if a.d1 != b.d1 then a.d1 < b.d1
  else if a.d2 != b.d2 then a.d2 < b.d2
  else if a.d3 != b.d3 then a.d3 < b.d3
  else a.d4 < b.d4

def Mon5.add (a b : Mon5) : Mon5 :=
  ⟨a.dx + b.dx, a.d1 + b.d1, a.d2 + b.d2, a.d3 + b.d3, a.d4 + b.d4⟩

abbrev Poly5 := List (Mon5 × Int)

def Mon5.eval {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (m : Mon5) : R :=
  CRing.pow x m.dx * (CRing.pow r1 m.d1 * (CRing.pow r2 m.d2 * (CRing.pow r3 m.d3 * CRing.pow r4 m.d4)))

private theorem mul_four_interchange {R : Type u} [CRing R] (a1 a2 b1 b2 : R) :
    (a1 * a2) * (b1 * b2) = (a1 * b1) * (a2 * b2) := by
  rw [CRing.mul_assoc, ← CRing.mul_assoc a2 b1 b2, CRing.mul_comm a2 b1,
      CRing.mul_assoc b1 a2 b2, ← CRing.mul_assoc]

theorem Mon5.eval_add {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (a b : Mon5) :
    Mon5.eval x r1 r2 r3 r4 (Mon5.add a b) =
      Mon5.eval x r1 r2 r3 r4 a * Mon5.eval x r1 r2 r3 r4 b := by
  unfold Mon5.eval Mon5.add
  simp only [CRing.pow_add]
  rw [mul_four_interchange (CRing.pow r3 a.d3) (CRing.pow r3 b.d3)
        (CRing.pow r4 a.d4) (CRing.pow r4 b.d4)]
  rw [mul_four_interchange (CRing.pow r2 a.d2) (CRing.pow r2 b.d2)]
  rw [mul_four_interchange (CRing.pow r1 a.d1) (CRing.pow r1 b.d1)]
  rw [mul_four_interchange (CRing.pow x a.dx) (CRing.pow x b.dx)]

def Poly5.eval {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) : Poly5 → R
  | [] => 0
  | (m, c) :: rest => CRing.intCast c * Mon5.eval x r1 r2 r3 r4 m + Poly5.eval x r1 r2 r3 r4 rest

def Poly5.addAux (m1 : Mon5) (c1 : Int) (addR1 : Poly5 → Poly5) : Poly5 → Poly5
  | [] => (m1, c1) :: addR1 []
  | (m2, c2) :: r2 =>
    if m1 == m2 then
      let c := c1 + c2
      if c == 0 then addR1 r2
      else (m1, c) :: addR1 r2
    else if Mon5.lt m1 m2 then
      (m1, c1) :: addR1 ((m2, c2) :: r2)
    else
      (m2, c2) :: Poly5.addAux m1 c1 addR1 r2

def Poly5.add : Poly5 → Poly5 → Poly5
  | [], q => q
  | p, [] => p
  | (m1, c1) :: p1, q => Poly5.addAux m1 c1 (Poly5.add p1) q

def Poly5.scale (k : Int) (p : Poly5) : Poly5 :=
  if k == 0 then []
  else p.map fun (m, c) => (m, k * c)

def Poly5.mulTerm (m : Mon5) (c : Int) (p : Poly5) : Poly5 :=
  if c == 0 then []
  else p.map fun (m', c') => (Mon5.add m m', c * c')

def Poly5.mul : Poly5 → Poly5 → Poly5
  | [], _ => []
  | [(m, c)], q => Poly5.mulTerm m c q
  | (m, c) :: rest, q => Poly5.add (Poly5.mulTerm m c q) (Poly5.mul rest q)

def Poly5.one : Poly5 := [(⟨0, 0, 0, 0, 0⟩, 1)]

def Poly5.mulFast (p q : Poly5) : Poly5 :=
  match p, q with
  | [], _ => []
  | _, [] => []
  | [(⟨0, 0, 0, 0, 0⟩, 1)], q => q
  | p, [(⟨0, 0, 0, 0, 0⟩, 1)] => p
  | _, _ => if p.length ≤ q.length then Poly5.mul p q else Poly5.mul q p

def Poly5.pow (p : Poly5) : Nat → Poly5
  | 0 => Poly5.one
  | n + 1 => Poly5.mulFast p (Poly5.pow p n)

def Poly5.powListAux (p acc : Poly5) : Nat → List Poly5
  | 0 => [acc]
  | n + 1 => acc :: Poly5.powListAux p (Poly5.mulFast p acc) n

def Poly5.powList (p : Poly5) (n : Nat) : List Poly5 :=
  Poly5.powListAux p Poly5.one n

def listGetPoly5 : List Poly5 → Nat → Poly5
  | [], _ => []
  | hd :: _, 0 => hd
  | _ :: tl, n + 1 => listGetPoly5 tl n

private theorem Poly5.eval_addAux {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (m1 : Mon5) (c1 : Int) (p1 : Poly5) (addP1 : Poly5 → Poly5)
    (hadd : ∀ q, Poly5.eval x r1 r2 r3 r4 (addP1 q) =
      Poly5.eval x r1 r2 r3 r4 p1 + Poly5.eval x r1 r2 r3 r4 q)
    (q : Poly5) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.addAux m1 c1 addP1 q) =
      (CRing.intCast c1 * Mon5.eval x r1 r2 r3 r4 m1 + Poly5.eval x r1 r2 r3 r4 p1) +
        Poly5.eval x r1 r2 r3 r4 q := by
  induction q with
  | nil => simp only [Poly5.addAux, Poly5.eval, hadd [], CRing.add_zero]
  | cons t2 p2 ih2 =>
    rcases t2 with ⟨m2, c2⟩
    simp only [Poly5.addAux]
    split
    · rename_i heq
      have hmeq : m1 = m2 := beq_iff_eq.mp heq
      cases hmeq
      split
      · rename_i hc0
        have hc : c1 + c2 = 0 := beq_iff_eq.mp hc0
        rw [hadd p2]
        simp only [Poly5.eval]
        let M := Mon5.eval x r1 r2 r3 r4 m1
        have hsum : (CRing.intCast c1 : R) * M + (CRing.intCast c2 : R) * M = 0 := by
          rw [← CRing.right_distrib, ← CRing.intCast_add, hc, CRing.intCast_zero, CRing.zero_mul]
        calc
          Poly5.eval x r1 r2 r3 r4 p1 + Poly5.eval x r1 r2 r3 r4 p2
              = 0 + (Poly5.eval x r1 r2 r3 r4 p1 + Poly5.eval x r1 r2 r3 r4 p2) := (CRing.zero_add _).symm
          _   = ((CRing.intCast c1 * M + CRing.intCast c2 * M) +
                 (Poly5.eval x r1 r2 r3 r4 p1 + Poly5.eval x r1 r2 r3 r4 p2)) := by rw [hsum]
          _   = (CRing.intCast c1 * M + Poly5.eval x r1 r2 r3 r4 p1) +
                (CRing.intCast c2 * M + Poly5.eval x r1 r2 r3 r4 p2) := by
                  rw [CRing.add_assoc, ← CRing.add_assoc (CRing.intCast c2 * M),
                      CRing.add_comm (CRing.intCast c2 * M) (Poly5.eval x r1 r2 r3 r4 p1),
                      CRing.add_assoc (Poly5.eval x r1 r2 r3 r4 p1), ← CRing.add_assoc]
      · rw [Poly5.eval, hadd p2, CRing.intCast_add, CRing.right_distrib]
        simp only [Poly5.eval]
        let A := CRing.intCast c1 * Mon5.eval x r1 r2 r3 r4 m1
        let B := CRing.intCast c2 * Mon5.eval x r1 r2 r3 r4 m1
        let E1 := Poly5.eval x r1 r2 r3 r4 p1
        let E2 := Poly5.eval x r1 r2 r3 r4 p2
        change (A + B) + (E1 + E2) = (A + E1) + (B + E2)
        rw [CRing.add_assoc, ← CRing.add_assoc B E1 E2, CRing.add_comm B E1,
            CRing.add_assoc E1 B E2, ← CRing.add_assoc]
    · split
      · rw [Poly5.eval, hadd ((m2, c2) :: p2)]
        simp only [Poly5.eval, CRing.add_assoc]
      · rw [Poly5.eval, ih2]
        simp only [Poly5.eval]
        let A := CRing.intCast c1 * Mon5.eval x r1 r2 r3 r4 m1
        let B := CRing.intCast c2 * Mon5.eval x r1 r2 r3 r4 m2
        let E1 := Poly5.eval x r1 r2 r3 r4 p1
        let E2 := Poly5.eval x r1 r2 r3 r4 p2
        change B + ((A + E1) + E2) = (A + E1) + (B + E2)
        rw [← CRing.add_assoc, CRing.add_comm B (A + E1), CRing.add_assoc]

theorem Poly5.eval_add {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (p q : Poly5) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.add p q) =
      Poly5.eval x r1 r2 r3 r4 p + Poly5.eval x r1 r2 r3 r4 q := by
  induction p generalizing q with
  | nil => simp [Poly5.add, Poly5.eval, CRing.zero_add]
  | cons t1 p1 ih1 =>
    rcases t1 with ⟨m1, c1⟩
    cases q with
    | nil => simp [Poly5.add, Poly5.eval, CRing.add_zero]
    | cons t2 p2 =>
      simp only [Poly5.add, Poly5.eval]
      exact Poly5.eval_addAux x r1 r2 r3 r4 m1 c1 p1 (Poly5.add p1) ih1 (t2 :: p2)

theorem Poly5.eval_scale {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (k : Int) (p : Poly5) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.scale k p) = CRing.intCast k * Poly5.eval x r1 r2 r3 r4 p := by
  simp only [Poly5.scale]
  split
  · rename_i hk0
    have hk : k = 0 := beq_iff_eq.mp hk0
    subst hk; simp [Poly5.eval]
  · induction p with
    | nil => simp [Poly5.eval]
    | cons hd tl ih =>
      rcases hd with ⟨m, c⟩
      simp only [List.map, Poly5.eval, ih, CRing.intCast_mul, CRing.left_distrib, CRing.mul_assoc]

theorem Poly5.eval_mulTerm {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (m : Mon5) (c : Int) (p : Poly5) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.mulTerm m c p) =
      CRing.intCast c * Mon5.eval x r1 r2 r3 r4 m * Poly5.eval x r1 r2 r3 r4 p := by
  simp only [Poly5.mulTerm]
  split
  · rename_i hc0
    have hc : c = 0 := beq_iff_eq.mp hc0
    subst hc; simp [Poly5.eval]
  · induction p with
    | nil => simp [Poly5.eval]
    | cons hd tl ih =>
      rcases hd with ⟨m', c'⟩
      simp only [List.map, Poly5.eval, ih, CRing.intCast_mul, Mon5.eval_add, CRing.left_distrib]
      congr 1
      exact mul_four_interchange (CRing.intCast c) (CRing.intCast c')
        (Mon5.eval x r1 r2 r3 r4 m) (Mon5.eval x r1 r2 r3 r4 m')

theorem Poly5.eval_mul {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (p q : Poly5) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.mul p q) =
      Poly5.eval x r1 r2 r3 r4 p * Poly5.eval x r1 r2 r3 r4 q := by
  induction p with
  | nil => simp [Poly5.mul, Poly5.eval]
  | cons hd tl ih =>
    rcases hd with ⟨m, c⟩
    cases tl with
    | nil =>
      simp only [Poly5.mul, Poly5.eval_mulTerm, Poly5.eval, CRing.add_zero]
    | cons hd2 tl2 =>
      simp only [Poly5.mul, Poly5.eval_add, Poly5.eval_mulTerm, ih, Poly5.eval, CRing.right_distrib]

theorem Poly5.eval_one {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) :
    Poly5.eval x r1 r2 r3 r4 Poly5.one = 1 := by
  simp [Poly5.one, Poly5.eval, Mon5.eval]

theorem Poly5.eval_mulFast {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (p q : Poly5) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.mulFast p q) =
      Poly5.eval x r1 r2 r3 r4 p * Poly5.eval x r1 r2 r3 r4 q := by
  unfold Poly5.mulFast
  split
  · simp [Poly5.eval]
  · simp [Poly5.eval]
  · simp [Poly5.eval, Mon5.eval, CRing.one_mul]
  · simp [Poly5.eval, Mon5.eval, CRing.mul_one]
  · split
    · exact Poly5.eval_mul x r1 r2 r3 r4 p q
    · rw [Poly5.eval_mul, CRing.mul_comm]

theorem Poly5.eval_pow {R : Type u} [CRing R] (x r1 r2 r3 r4 : R) (p : Poly5) (n : Nat) :
    Poly5.eval x r1 r2 r3 r4 (Poly5.pow p n) = CRing.pow (Poly5.eval x r1 r2 r3 r4 p) n := by
  induction n with
  | zero => exact Poly5.eval_one x r1 r2 r3 r4
  | succ k ih =>
    simp only [Poly5.pow, Poly5.eval_mulFast, ih, CRing.pow, CRing.mul_comm]

private theorem Poly5.eval_powListAux {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (p acc : Poly5) (n k : Nat) (hk : k ≤ n) :
    Poly5.eval x r1 r2 r3 r4 (listGetPoly5 (Poly5.powListAux p acc n) k) =
      Poly5.eval x r1 r2 r3 r4 acc * CRing.pow (Poly5.eval x r1 r2 r3 r4 p) k := by
  induction n generalizing acc k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0
    simp [Poly5.powListAux, listGetPoly5]
  | succ m ih =>
    cases k with
    | zero => simp [Poly5.powListAux, listGetPoly5]
    | succ j =>
      simp only [Poly5.powListAux, listGetPoly5]
      rw [ih (Poly5.mulFast p acc) j (by omega), Poly5.eval_mulFast]
      rw [CRing.mul_comm (Poly5.eval x r1 r2 r3 r4 p) (Poly5.eval x r1 r2 r3 r4 acc), CRing.mul_assoc]
      rw [CRing.mul_comm (Poly5.eval x r1 r2 r3 r4 p) (CRing.pow (Poly5.eval x r1 r2 r3 r4 p) j)]
      rfl

theorem Poly5.eval_powList {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (p : Poly5) (n k : Nat) (hk : k ≤ n) :
    Poly5.eval x r1 r2 r3 r4 (listGetPoly5 (Poly5.powList p n) k) =
      CRing.pow (Poly5.eval x r1 r2 r3 r4 p) k := by
  unfold Poly5.powList
  rw [Poly5.eval_powListAux x r1 r2 r3 r4 p Poly5.one n k hk, Poly5.eval_one, CRing.one_mul]

/-! ## 3. Symbolic Evaluators & Master Soundness Bridge -/

def maxDegA5 : List (Nat × Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (a, _, _, _, _) :: rest => Nat.max a (maxDegA5 rest)

def maxDegB5 : List (Nat × Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (_, b, _, _, _) :: rest => Nat.max b (maxDegB5 rest)

def maxDegC5 : List (Nat × Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (_, _, c, _, _) :: rest => Nat.max c (maxDegC5 rest)

def maxDegD5 : List (Nat × Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (_, _, _, d, _) :: rest => Nat.max d (maxDegD5 rest)

def evalQuadvarFromPows5 (p1s p2s p3s p4s : List Poly5) :
    List (Nat × Nat × Nat × Nat × Int) → Poly5
  | [] => []
  | (a, b, c, d, cf) :: rest =>
    let mon := Poly5.mulFast (listGetPoly5 p1s a)
                 (Poly5.mulFast (listGetPoly5 p2s b)
                   (Poly5.mulFast (listGetPoly5 p3s c) (listGetPoly5 p4s d)))
    Poly5.add (Poly5.scale cf mon) (evalQuadvarFromPows5 p1s p2s p3s p4s rest)

def evalQuadvarPoly5 (p1 p2 p3 p4 : Poly5) (terms : List (Nat × Nat × Nat × Nat × Int)) : Poly5 :=
  evalQuadvarFromPows5
    (Poly5.powList p1 (maxDegA5 terms))
    (Poly5.powList p2 (maxDegB5 terms))
    (Poly5.powList p3 (maxDegC5 terms))
    (Poly5.powList p4 (maxDegD5 terms))
    terms

private theorem evalQuadvarFromPows5_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (p1 p2 p3 p4 : Poly5) (ma mb mc md : Nat) (terms : List (Nat × Nat × Nat × Nat × Int))
    (ha : maxDegA5 terms ≤ ma) (hb : maxDegB5 terms ≤ mb)
    (hc : maxDegC5 terms ≤ mc) (hd : maxDegD5 terms ≤ md) :
    Poly5.eval x r1 r2 r3 r4
      (evalQuadvarFromPows5 (Poly5.powList p1 ma) (Poly5.powList p2 mb)
        (Poly5.powList p3 mc) (Poly5.powList p4 md) terms) =
      evalQuadvar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
        (Poly5.eval x r1 r2 r3 r4 p3) (Poly5.eval x r1 r2 r3 r4 p4)
        (terms.map fun (a, b, c, d, cf) => (a, b, c, d, (1 : R) * CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons h tl ih =>
    rcases h with ⟨a, b, c, d, cf⟩
    simp only [maxDegA5, maxDegB5, maxDegC5, maxDegD5] at ha hb hc hd
    have ha1 : a ≤ ma := Nat.le_trans (Nat.le_max_left a _) ha
    have hat : maxDegA5 tl ≤ ma := Nat.le_trans (Nat.le_max_right a _) ha
    have hb1 : b ≤ mb := Nat.le_trans (Nat.le_max_left b _) hb
    have hbt : maxDegB5 tl ≤ mb := Nat.le_trans (Nat.le_max_right b _) hb
    have hc1 : c ≤ mc := Nat.le_trans (Nat.le_max_left c _) hc
    have hct : maxDegC5 tl ≤ mc := Nat.le_trans (Nat.le_max_right c _) hc
    have hd1 : d ≤ md := Nat.le_trans (Nat.le_max_left d _) hd
    have hdt : maxDegD5 tl ≤ md := Nat.le_trans (Nat.le_max_right d _) hd
    simp only [evalQuadvarFromPows5, List.map, evalQuadvar, Poly5.eval_add, Poly5.eval_scale,
      Poly5.eval_mulFast, Poly5.eval_powList x r1 r2 r3 r4 p1 ma a ha1,
      Poly5.eval_powList x r1 r2 r3 r4 p2 mb b hb1,
      Poly5.eval_powList x r1 r2 r3 r4 p3 mc c hc1,
      Poly5.eval_powList x r1 r2 r3 r4 p4 md d hd1,
      ih hat hbt hct hdt, CRing.one_mul]

theorem evalQuadvarPoly5_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (p1 p2 p3 p4 : Poly5) (terms : List (Nat × Nat × Nat × Nat × Int)) :
    Poly5.eval x r1 r2 r3 r4 (evalQuadvarPoly5 p1 p2 p3 p4 terms) =
      evalQuadvar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
        (Poly5.eval x r1 r2 r3 r4 p3) (Poly5.eval x r1 r2 r3 r4 p4)
        (terms.map fun (a, b, c, d, cf) => (a, b, c, d, (1 : R) * CRing.intCast cf)) :=
  evalQuadvarFromPows5_sound x r1 r2 r3 r4 p1 p2 p3 p4
    (maxDegA5 terms) (maxDegB5 terms) (maxDegC5 terms) (maxDegD5 terms) terms
    (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _)

def evalBivarPoly5 (p1 p2 : Poly5) : List (Nat × Nat × Int) → Poly5
  | [] => []
  | (a, b, cf) :: rest =>
    Poly5.add (Poly5.scale cf (Poly5.mulFast (Poly5.pow p1 a) (Poly5.pow p2 b)))
      (evalBivarPoly5 p1 p2 rest)

theorem evalBivarPoly5_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (p1 p2 : Poly5) (terms : List (Nat × Nat × Int)) :
    Poly5.eval x r1 r2 r3 r4 (evalBivarPoly5 p1 p2 terms) =
      evalBivar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
        (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, cf⟩
    simp only [evalBivarPoly5, List.map, evalBivar, Poly5.eval_add, Poly5.eval_scale,
      Poly5.eval_mulFast, Poly5.eval_pow, ih]

def evalTrivarPoly5 (p1 p2 p3 : Poly5) : List (Nat × Nat × Nat × Int) → Poly5
  | [] => []
  | (a, b, c, cf) :: rest =>
    Poly5.add
      (Poly5.scale cf (Poly5.mulFast (Poly5.pow p1 a) (Poly5.mulFast (Poly5.pow p2 b) (Poly5.pow p3 c))))
      (evalTrivarPoly5 p1 p2 p3 rest)

theorem evalTrivarPoly5_sound {R : Type u} [CRing R] (x r1 r2 r3 r4 : R)
    (p1 p2 p3 : Poly5) (terms : List (Nat × Nat × Nat × Int)) :
    Poly5.eval x r1 r2 r3 r4 (evalTrivarPoly5 p1 p2 p3 terms) =
      evalTrivar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
        (Poly5.eval x r1 r2 r3 r4 p3)
        (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, cf⟩
    simp only [evalTrivarPoly5, List.map, evalTrivar, Poly5.eval_add, Poly5.eval_scale,
      Poly5.eval_mulFast, Poly5.eval_pow, ih]

def exec5PolyAux :
    List Pass5PassiveInstr → Poly5 × Poly5 × Poly5 × Poly5 × Poly5 →
      Poly5 × Poly5 × Poly5 × Poly5 × Poly5
  | [], st => st
  | .addOut terms :: rest, (po, p1, p2, p3, p4) =>
    exec5PolyAux rest (Poly5.add po (evalQuadvarPoly5 p1 p2 p3 p4 terms), p1, p2, p3, p4)
  | .addWorkR2 c d :: rest, (po, p1, p2, p3, p4) =>
    exec5PolyAux rest (po, p1, Poly5.add p2 (Poly5.scale c (Poly5.pow p1 d)), p3, p4)
  | .addWorkR3 terms :: rest, (po, p1, p2, p3, p4) =>
    exec5PolyAux rest (po, p1, p2, Poly5.add p3 (evalBivarPoly5 p1 p2 terms), p4)
  | .addWorkR4 terms :: rest, (po, p1, p2, p3, p4) =>
    exec5PolyAux rest (po, p1, p2, p3, Poly5.add p4 (evalTrivarPoly5 p1 p2 p3 terms))
  | .addInputR1 α :: rest, (po, p1, p2, p3, p4) =>
    exec5PolyAux rest (po, Poly5.add p1 (Poly5.scale α [(⟨1, 0, 0, 0, 0⟩, 1)]), p2, p3, p4)

def exec5Poly (p : List Pass5PassiveInstr) : Poly5 × Poly5 × Poly5 × Poly5 × Poly5 :=
  exec5PolyAux p
    ([], [(⟨0, 1, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0⟩, 1)],
     [(⟨0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 1⟩, 1)])

private theorem exec5PolyAux_sound {R : Type u} [CRing R] (x o r1 r2 r3 r4 : R)
    (p : List Pass5PassiveInstr) (po p1 p2 p3 p4 : Poly5) :
    Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut (1 : R) p)
      (o + Poly5.eval x r1 r2 r3 r4 po, Poly5.eval x r1 r2 r3 r4 p1,
       Poly5.eval x r1 r2 r3 r4 p2, Poly5.eval x r1 r2 r3 r4 p3,
       Poly5.eval x r1 r2 r3 r4 p4) =
      let res := exec5PolyAux p (po, p1, p2, p3, p4)
      (o + Poly5.eval x r1 r2 r3 r4 res.1, Poly5.eval x r1 r2 r3 r4 res.2.1,
       Poly5.eval x r1 r2 r3 r4 res.2.2.1, Poly5.eval x r1 r2 r3 r4 res.2.2.2.1,
       Poly5.eval x r1 r2 r3 r4 res.2.2.2.2) := by
  induction p generalizing po p1 p2 p3 p4 with
  | nil => rfl
  | cons instr rest ih =>
    cases instr with
    | addOut terms =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec, exec5PolyAux]
      have h1 : o + Poly5.eval x r1 r2 r3 r4 po +
          evalQuadvar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
            (Poly5.eval x r1 r2 r3 r4 p3) (Poly5.eval x r1 r2 r3 r4 p4)
            (terms.map fun (a, b, c, d, cf) => (a, b, c, d, (1 : R) * CRing.intCast cf)) =
          o + Poly5.eval x r1 r2 r3 r4 (Poly5.add po (evalQuadvarPoly5 p1 p2 p3 p4 terms)) := by
        rw [Poly5.eval_add, evalQuadvarPoly5_sound, CRing.add_assoc]
      rw [h1]
      exact ih (Poly5.add po (evalQuadvarPoly5 p1 p2 p3 p4 terms)) p1 p2 p3 p4
    | addWorkR2 c d =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec, exec5PolyAux]
      have h1 : Poly5.eval x r1 r2 r3 r4 p2 +
          CRing.intCast c * CRing.pow (Poly5.eval x r1 r2 r3 r4 p1) d =
          Poly5.eval x r1 r2 r3 r4 (Poly5.add p2 (Poly5.scale c (Poly5.pow p1 d))) := by
        rw [Poly5.eval_add, Poly5.eval_scale, Poly5.eval_pow]
      rw [h1]
      exact ih po p1 (Poly5.add p2 (Poly5.scale c (Poly5.pow p1 d))) p3 p4
    | addWorkR3 terms =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec, exec5PolyAux]
      have h1 : Poly5.eval x r1 r2 r3 r4 p3 +
          evalBivar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
            (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)) =
          Poly5.eval x r1 r2 r3 r4 (Poly5.add p3 (evalBivarPoly5 p1 p2 terms)) := by
        rw [Poly5.eval_add, evalBivarPoly5_sound]
      rw [h1]
      exact ih po p1 p2 (Poly5.add p3 (evalBivarPoly5 p1 p2 terms)) p4
    | addWorkR4 terms =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec, exec5PolyAux]
      have h1 : Poly5.eval x r1 r2 r3 r4 p4 +
          evalTrivar (Poly5.eval x r1 r2 r3 r4 p1) (Poly5.eval x r1 r2 r3 r4 p2)
            (Poly5.eval x r1 r2 r3 r4 p3)
            (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf)) =
          Poly5.eval x r1 r2 r3 r4 (Poly5.add p4 (evalTrivarPoly5 p1 p2 p3 terms)) := by
        rw [Poly5.eval_add, evalTrivarPoly5_sound]
      rw [h1]
      exact ih po p1 p2 p3 (Poly5.add p4 (evalTrivarPoly5 p1 p2 p3 terms))
    | addInputR1 α =>
      simp only [Pass5PassiveProg.scaleOut, List.map, Pass5PassiveInstr.scaleOut,
        Pass5PassiveProg.exec, Pass5PassiveInstrR.exec, exec5PolyAux]
      have hx : Poly5.eval x r1 r2 r3 r4 (Poly5.scale α [(⟨1, 0, 0, 0, 0⟩, 1)]) =
          CRing.intCast α * x := by
        simp [Poly5.eval_scale, Poly5.eval, Mon5.eval, CRing.one_mul]
      have h1 : Poly5.eval x r1 r2 r3 r4 p1 + CRing.intCast α * x =
          Poly5.eval x r1 r2 r3 r4 (Poly5.add p1 (Poly5.scale α [(⟨1, 0, 0, 0, 0⟩, 1)])) := by
        rw [Poly5.eval_add, hx]
      rw [h1]
      exact ih po (Poly5.add p1 (Poly5.scale α [(⟨1, 0, 0, 0, 0⟩, 1)])) p2 p3 p4

/-- Master soundness bridge for 5-register passive programs over arbitrary `CRing R`. -/
theorem exec5Poly_certifies_monic {R : Type u} [CRing R]
    (p : List Pass5PassiveInstr) (N : Nat) (D : Int)
    (hcert : exec5Poly p =
      ([(⟨N, 0, 0, 0, 0⟩, D)], [(⟨0, 1, 0, 0, 0⟩, 1)], [(⟨0, 0, 1, 0, 0⟩, 1)],
       [(⟨0, 0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 0, 1⟩, 1)]))
    (invD : R) (hinv : invD * CRing.intCast D = 1) (x o r1 r2 r3 r4 : R) :
    Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut invD p) (o, r1, r2, r3, r4) =
      (o + CRing.pow x N, r1, r2, r3, r4) := by
  have h1 := exec5PolyAux_sound (R := R) x o r1 r2 r3 r4 p
    [] [(⟨0, 1, 0, 0, 0⟩, 1)] [(⟨0, 0, 1, 0, 0⟩, 1)]
    [(⟨0, 0, 0, 1, 0⟩, 1)] [(⟨0, 0, 0, 0, 1⟩, 1)]
  have he0 : Poly5.eval x r1 r2 r3 r4 [] = (0 : R) := rfl
  have he1 : Poly5.eval x r1 r2 r3 r4 [(⟨0, 1, 0, 0, 0⟩, 1)] = r1 := by
    simp [Poly5.eval, Mon5.eval, CRing.one_mul]
  have he2 : Poly5.eval x r1 r2 r3 r4 [(⟨0, 0, 1, 0, 0⟩, 1)] = r2 := by
    simp [Poly5.eval, Mon5.eval, CRing.one_mul]
  have he3 : Poly5.eval x r1 r2 r3 r4 [(⟨0, 0, 0, 1, 0⟩, 1)] = r3 := by
    simp [Poly5.eval, Mon5.eval, CRing.one_mul]
  have he4 : Poly5.eval x r1 r2 r3 r4 [(⟨0, 0, 0, 0, 1⟩, 1)] = r4 := by
    simp [Poly5.eval, Mon5.eval, CRing.one_mul]
  rw [he0, he1, he2, he3, he4, CRing.add_zero] at h1
  change Pass5PassiveProg.exec x (Pass5PassiveProg.scaleOut (1 : R) p) (o, r1, r2, r3, r4) =
    let res := exec5Poly p
    (o + Poly5.eval x r1 r2 r3 r4 res.1, Poly5.eval x r1 r2 r3 r4 res.2.1,
     Poly5.eval x r1 r2 r3 r4 res.2.2.1, Poly5.eval x r1 r2 r3 r4 res.2.2.2.1,
     Poly5.eval x r1 r2 r3 r4 res.2.2.2.2) at h1
  rw [hcert] at h1
  simp only [Poly5.eval, Mon5.eval, CRing.pow_zero, CRing.pow_one, CRing.mul_one, CRing.add_zero,
    CRing.intCast_one, CRing.one_mul] at h1
  have hscale := Pass5PassiveProg.exec_scaleOut (R := R) invD x o o r1 r2 r3 r4 p
  have h2 := hscale.1
  have h3 := hscale.2 (CRing.intCast D * CRing.pow x N) (by rw [h1])
  rw [h1] at h2
  have hprod : invD * (CRing.intCast D * CRing.pow x N) = CRing.pow x N := by
    rw [← CRing.mul_assoc, hinv, CRing.one_mul]
  rw [hprod] at h3
  exact Prod.ext h3 h2

end CatalyticN9B
