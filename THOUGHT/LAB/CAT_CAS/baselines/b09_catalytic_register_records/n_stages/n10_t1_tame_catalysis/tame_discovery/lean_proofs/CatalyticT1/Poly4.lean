-- SPDX-License-Identifier: Apache-2.0
import CatalyticT1.CommRing
import CatalyticT1.Poly3

/-!
# Four-Register Passive Model & Sparse 4-Variable Kernel Reflection (`CatalyticT1.Poly4`)

Literal Vinciguerra Definition 2.2 passive-output 4-register model on `(O, u, v, w)`:
  * `addOut terms`:   `O ← O + ∑ (a, b, c, coeff) => coeff * u^a * v^b * w^c` (0 accesses; passive!)
  * `addWorkV c d`:   `v ← v + c * u^d`                                        (0 accesses; reads only `u`)
  * `addWorkW c d`:   `w ← w + c * u^d`                                        (0 accesses; parallel shear)
  * `addWorkWUV t`:   `w ← w + ∑ (a, b, coeff) => coeff * u^a * v^b`           (0 accesses; triangular, never reads `w` or `O`)
  * `addInputU α`:    `u ← u + α * x`                                          (**1 input access**)

Proves the complete `CRing R` soundness bridge `exec4Poly_certifies_monic` using a
fast structurally-recursive sparse 4-variable polynomial reducer (`Poly4`) with
precomputed power tables (`powList`) for pure kernel `rfl` certification.
-/

namespace CatalyticT1

universe u

/-! ## 1. Literal 4-Register Passive-Output Register Program Model (Vinciguerra Def. 2.2) -/

inductive Pass4PassiveInstrR (R : Type u) where
  | addOut (terms : List (Nat × Nat × Nat × R)) : Pass4PassiveInstrR R
  | addWorkV (coeff : R) (deg : Nat) : Pass4PassiveInstrR R
  | addWorkW (coeff : R) (deg : Nat) : Pass4PassiveInstrR R
  | addWorkWUV (terms : List (Nat × Nat × R)) : Pass4PassiveInstrR R
  | addInputU (alpha : R) : Pass4PassiveInstrR R

abbrev Pass4PassiveInstr := Pass4PassiveInstrR Int

def Pass4PassiveProg.accesses {R : Type u} : List (Pass4PassiveInstrR R) → Nat
  | [] => 0
  | .addOut _ :: rest => Pass4PassiveProg.accesses rest
  | .addWorkV _ _ :: rest => Pass4PassiveProg.accesses rest
  | .addWorkW _ _ :: rest => Pass4PassiveProg.accesses rest
  | .addWorkWUV _ :: rest => Pass4PassiveProg.accesses rest
  | .addInputU _ :: rest => 1 + Pass4PassiveProg.accesses rest

def evalTrivar {R : Type u} [CRing R] (u v w : R) : List (Nat × Nat × Nat × R) → R
  | [] => 0
  | (a, b, c, coeff) :: rest =>
    coeff * (CRing.pow u a * (CRing.pow v b * CRing.pow w c)) + evalTrivar u v w rest

def Pass4PassiveInstrR.exec {R : Type u} [CRing R] (x : R) (st : R × R × R × R) :
    Pass4PassiveInstrR R → R × R × R × R
  | .addOut terms =>
    (st.1 + evalTrivar st.2.1 st.2.2.1 st.2.2.2 terms, st.2.1, st.2.2.1, st.2.2.2)
  | .addWorkV c d =>
    (st.1, st.2.1, st.2.2.1 + c * CRing.pow st.2.1 d, st.2.2.2)
  | .addWorkW c d =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2 + c * CRing.pow st.2.1 d)
  | .addWorkWUV terms =>
    (st.1, st.2.1, st.2.2.1, st.2.2.2 + evalBivar st.2.1 st.2.2.1 terms)
  | .addInputU α =>
    (st.1, st.2.1 + α * x, st.2.2.1, st.2.2.2)

def Pass4PassiveProg.exec {R : Type u} [CRing R] (x : R) :
    List (Pass4PassiveInstrR R) → (R × R × R × R) → (R × R × R × R)
  | [], st => st
  | i :: rest, st => Pass4PassiveProg.exec x rest (i.exec x st)

def Pass4PassiveInstr.scaleOut {R : Type u} [CRing R] (s : R) :
    Pass4PassiveInstr → Pass4PassiveInstrR R
  | .addOut terms => .addOut (terms.map fun (a, b, c, cf) => (a, b, c, s * CRing.intCast cf))
  | .addWorkV c d => .addWorkV (CRing.intCast c) d
  | .addWorkW c d => .addWorkW (CRing.intCast c) d
  | .addWorkWUV terms => .addWorkWUV (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf))
  | .addInputU α => .addInputU (CRing.intCast α)

def Pass4PassiveProg.scaleOut {R : Type u} [CRing R] (s : R) (p : List Pass4PassiveInstr) :
    List (Pass4PassiveInstrR R) :=
  p.map (Pass4PassiveInstr.scaleOut s)

/-- Helper for Stage N8-B parallel Pascal-row shear steps (`w` reads only `u`). -/
def step4Parallel (d1 d2 : Nat) (F : List (Nat × Nat × Nat × Int)) (av aw α : Int) :
    List Pass4PassiveInstr :=
  [.addOut F, .addWorkV av d1, .addWorkW aw d2, .addInputU α]

/--
Helper for Stage N9-B Iterated Strang-Chain steps (Vinciguerra Lemma 2.7 conjugation):
  1. `O ← O + F(u, v, w)`
  2. `Π`: `w ← w + h3(u, v)`, `v ← v + h2 * u^2`
  3. **1 input access**: `u ← u + c_u * x`
  4. `Π⁻¹`: `v ← v - h2 * u^2`, `w ← w - h3(u, v)`
-/
def step4Strang (F : List (Nat × Nat × Nat × Int)) (h2 c_u : Int)
    (h3 : List (Nat × Nat × Int)) : List Pass4PassiveInstr :=
  let h3Neg := h3.map fun (a, b, cf) => (a, b, -cf)
  [.addOut F, .addWorkWUV h3, .addWorkV h2 2, .addInputU c_u, .addWorkV (-h2) 2, .addWorkWUV h3Neg]

/--
Helper for Stage N10 Track T1 4-register `SL_2(ℤ)`-conjugated weight-`(1,1,2)` steps:
  1. First half-shear:  `w ← w + H(u, v)`
  2. Passive output:    `O ← O + F(u, v, w)`
  3. Second half-shear: `w ← w + H(u, v)`
  4. `SL_2(ℤ)`-conjugated single input access (`u` pivot):
     `v ← v - q * u`, `u ← u + α * x`, `v ← v + q * u`
Uses ONLY literal Vinciguerra Def. 2.2 elementary polynomial shears and 1 input access.
-/
def step4SL2Quad (H : List (Nat × Nat × Int)) (F : List (Nat × Nat × Nat × Int))
    (q α : Int) : List Pass4PassiveInstr :=
  [.addWorkWUV H, .addOut F, .addWorkWUV H,
   .addWorkV (-q) 1, .addInputU α, .addWorkV q 1]

theorem Pass4PassiveProg.scaleOut_accesses {R : Type u} [CRing R] (s : R)
    (p : List Pass4PassiveInstr) :
    Pass4PassiveProg.accesses (Pass4PassiveProg.scaleOut s p) = Pass4PassiveProg.accesses p := by
  induction p with
  | nil => rfl
  | cons i rest ih =>
    cases i <;>
      exact (by
        change Pass4PassiveProg.accesses
          (Pass4PassiveInstr.scaleOut s _ :: Pass4PassiveProg.scaleOut s rest) = _
        simp only [Pass4PassiveInstr.scaleOut, Pass4PassiveProg.accesses, ih])

private theorem evalTrivar_scale {R : Type u} [CRing R] (s u v w : R)
    (terms : List (Nat × Nat × Nat × Int)) :
    evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, s * CRing.intCast cf)) =
      s * evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf)) := by
  induction terms with
  | nil => simp [evalTrivar]
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, cf⟩
    simp only [List.map, evalTrivar, ih, CRing.left_distrib, CRing.mul_assoc]

theorem Pass4PassiveProg.exec_scaleOut {R : Type u} [CRing R] (s x o o' u v w : R)
    (p : List Pass4PassiveInstr) :
    let res1 := Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut (1 : R) p) (o, u, v, w)
    let resS := Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut s p) (o', u, v, w)
    resS.2 = res1.2 ∧
    ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ := by
  induction p generalizing o o' u v w with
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
      change let res1 := Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut (1 : R) rest)
               (o + evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, (1 : R) * CRing.intCast cf)), u, v, w)
             let resS := Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut s rest)
               (o' + evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, s * CRing.intCast cf)), u, v, w)
             resS.2 = res1.2 ∧ ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ
      let raw := evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, CRing.intCast cf))
      have h1 : evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, (1 : R) * CRing.intCast cf)) = raw := by
        rw [evalTrivar_scale, CRing.one_mul]
      have hS : evalTrivar u v w (terms.map fun (a, b, c, cf) => (a, b, c, s * CRing.intCast cf)) = s * raw :=
        evalTrivar_scale s u v w terms
      rw [h1, hS]
      have hrec := ih (o + raw) (o' + s * raw) u v w
      refine ⟨hrec.1, ?_⟩
      intro Δ hΔ
      have hΔ' : (Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut (1 : R) rest) (o + raw, u, v, w)).1 =
          (o + raw) + (Δ + -raw) := by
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
    | addWorkV c d =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec]
      exact ih o o' u (v + CRing.intCast c * CRing.pow u d) w
    | addWorkW c d =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec]
      exact ih o o' u v (w + CRing.intCast c * CRing.pow u d)
    | addWorkWUV terms =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec]
      exact ih o o' u v (w + evalBivar u v (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)))
    | addInputU α =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec]
      exact ih o o' (u + CRing.intCast α * x) v w

/-! ## 2. Verified Sparse 4-Variable Integer Polynomial Reducer (`Poly4`) -/

/-- Flat 4-variable monomial `(dx, du, dv, dw)` for fast kernel reduction. -/
structure Mon4 where
  dx : Nat
  du : Nat
  dv : Nat
  dw : Nat
  deriving DecidableEq

def Mon4.lt (a b : Mon4) : Bool :=
  if a.dx != b.dx then a.dx < b.dx
  else if a.du != b.du then a.du < b.du
  else if a.dv != b.dv then a.dv < b.dv
  else a.dw < b.dw

def Mon4.add (a b : Mon4) : Mon4 :=
  ⟨a.dx + b.dx, a.du + b.du, a.dv + b.dv, a.dw + b.dw⟩

abbrev Poly4 := List (Mon4 × Int)

def Mon4.eval {R : Type u} [CRing R] (x u v w : R) (m : Mon4) : R :=
  CRing.pow x m.dx * (CRing.pow u m.du * (CRing.pow v m.dv * CRing.pow w m.dw))

theorem Mon4.eval_add {R : Type u} [CRing R] (x u v w : R) (a b : Mon4) :
    Mon4.eval x u v w (Mon4.add a b) = Mon4.eval x u v w a * Mon4.eval x u v w b := by
  unfold Mon4.eval Mon4.add
  simp only [CRing.pow_add]
  let X1 := CRing.pow x a.dx; let X2 := CRing.pow x b.dx
  let U1 := CRing.pow u a.du; let U2 := CRing.pow u b.du
  let V1 := CRing.pow v a.dv; let V2 := CRing.pow v b.dv
  let W1 := CRing.pow w a.dw; let W2 := CRing.pow w b.dw
  change (X1 * X2) * ((U1 * U2) * ((V1 * V2) * (W1 * W2))) =
    (X1 * (U1 * (V1 * W1))) * (X2 * (U2 * (V2 * W2)))
  have hVW : (V1 * V2) * (W1 * W2) = (V1 * W1) * (V2 * W2) := by
    rw [CRing.mul_assoc, ← CRing.mul_assoc V2 W1 W2, CRing.mul_comm V2 W1,
        CRing.mul_assoc W1 V2 W2, ← CRing.mul_assoc]
  have hUVW : (U1 * U2) * ((V1 * W1) * (V2 * W2)) = (U1 * (V1 * W1)) * (U2 * (V2 * W2)) := by
    rw [CRing.mul_assoc, ← CRing.mul_assoc U2 (V1 * W1), CRing.mul_comm U2 (V1 * W1),
        CRing.mul_assoc (V1 * W1) U2, ← CRing.mul_assoc]
  rw [hVW, hUVW]
  rw [CRing.mul_assoc, ← CRing.mul_assoc X2 (U1 * (V1 * W1)), CRing.mul_comm X2 (U1 * (V1 * W1)),
      CRing.mul_assoc (U1 * (V1 * W1)) X2, ← CRing.mul_assoc]

def Poly4.eval {R : Type u} [CRing R] (x u v w : R) : Poly4 → R
  | [] => 0
  | (m, c) :: rest => CRing.intCast c * Mon4.eval x u v w m + Poly4.eval x u v w rest

def Poly4.addAux (m1 : Mon4) (c1 : Int) (addR1 : Poly4 → Poly4) : Poly4 → Poly4
  | [] => (m1, c1) :: addR1 []
  | (m2, c2) :: r2 =>
    if m1 == m2 then
      let c := c1 + c2
      if c == 0 then addR1 r2
      else (m1, c) :: addR1 r2
    else if Mon4.lt m1 m2 then
      (m1, c1) :: addR1 ((m2, c2) :: r2)
    else
      (m2, c2) :: Poly4.addAux m1 c1 addR1 r2

def Poly4.add : Poly4 → Poly4 → Poly4
  | [], q => q
  | p, [] => p
  | (m1, c1) :: r1, q => Poly4.addAux m1 c1 (Poly4.add r1) q

def Poly4.scale (k : Int) (p : Poly4) : Poly4 :=
  if k == 0 then []
  else p.map fun (m, c) => (m, k * c)

def Poly4.mulTerm (m : Mon4) (c : Int) (p : Poly4) : Poly4 :=
  if c == 0 then []
  else p.map fun (m', c') => (Mon4.add m m', c * c')

def Poly4.mul : Poly4 → Poly4 → Poly4
  | [], _ => []
  | [(m, c)], q => Poly4.mulTerm m c q
  | (m, c) :: rest, q => Poly4.add (Poly4.mulTerm m c q) (Poly4.mul rest q)

def Poly4.one : Poly4 := [(⟨0, 0, 0, 0⟩, 1)]

def Poly4.mulFast (p q : Poly4) : Poly4 :=
  match p, q with
  | [], _ => []
  | _, [] => []
  | [(⟨0, 0, 0, 0⟩, 1)], q => q
  | p, [(⟨0, 0, 0, 0⟩, 1)] => p
  | _, _ => if p.length ≤ q.length then Poly4.mul p q else Poly4.mul q p

def Poly4.pow (p : Poly4) : Nat → Poly4
  | 0 => Poly4.one
  | n + 1 => Poly4.mulFast p (Poly4.pow p n)

def Poly4.powListAux (p acc : Poly4) : Nat → List Poly4
  | 0 => [acc]
  | n + 1 => acc :: Poly4.powListAux p (Poly4.mulFast p acc) n

def Poly4.powList (p : Poly4) (n : Nat) : List Poly4 :=
  Poly4.powListAux p Poly4.one n

def listGetPoly4 : List Poly4 → Nat → Poly4
  | [], _ => []
  | hd :: _, 0 => hd
  | _ :: tl, n + 1 => listGetPoly4 tl n

private theorem Poly4.eval_addAux {R : Type u} [CRing R] (x u v w : R)
    (m1 : Mon4) (c1 : Int) (r1 : Poly4) (addR1 : Poly4 → Poly4)
    (hadd : ∀ q, Poly4.eval x u v w (addR1 q) = Poly4.eval x u v w r1 + Poly4.eval x u v w q)
    (q : Poly4) :
    Poly4.eval x u v w (Poly4.addAux m1 c1 addR1 q) =
      (CRing.intCast c1 * Mon4.eval x u v w m1 + Poly4.eval x u v w r1) + Poly4.eval x u v w q := by
  induction q with
  | nil => simp only [Poly4.addAux, Poly4.eval, hadd [], CRing.add_zero]
  | cons t2 r2 ih2 =>
    rcases t2 with ⟨m2, c2⟩
    simp only [Poly4.addAux]
    split
    · rename_i heq
      have hmeq : m1 = m2 := beq_iff_eq.mp heq
      cases hmeq
      split
      · rename_i hc0
        have hc : c1 + c2 = 0 := beq_iff_eq.mp hc0
        rw [hadd r2]
        simp only [Poly4.eval]
        let M := Mon4.eval x u v w m1
        have hsum : (CRing.intCast c1 : R) * M + (CRing.intCast c2 : R) * M = 0 := by
          rw [← CRing.right_distrib, ← CRing.intCast_add, hc, CRing.intCast_zero, CRing.zero_mul]
        calc
          Poly4.eval x u v w r1 + Poly4.eval x u v w r2
              = 0 + (Poly4.eval x u v w r1 + Poly4.eval x u v w r2) := (CRing.zero_add _).symm
          _   = ((CRing.intCast c1 * M + CRing.intCast c2 * M) +
                 (Poly4.eval x u v w r1 + Poly4.eval x u v w r2)) := by rw [hsum]
          _   = (CRing.intCast c1 * M + Poly4.eval x u v w r1) +
                (CRing.intCast c2 * M + Poly4.eval x u v w r2) := by
                  rw [CRing.add_assoc, ← CRing.add_assoc (CRing.intCast c2 * M),
                      CRing.add_comm (CRing.intCast c2 * M) (Poly4.eval x u v w r1),
                      CRing.add_assoc (Poly4.eval x u v w r1), ← CRing.add_assoc]
      · rw [Poly4.eval, hadd r2, CRing.intCast_add, CRing.right_distrib]
        simp only [Poly4.eval]
        let A := CRing.intCast c1 * Mon4.eval x u v w m1
        let B := CRing.intCast c2 * Mon4.eval x u v w m1
        let E1 := Poly4.eval x u v w r1
        let E2 := Poly4.eval x u v w r2
        change (A + B) + (E1 + E2) = (A + E1) + (B + E2)
        rw [CRing.add_assoc, ← CRing.add_assoc B E1 E2, CRing.add_comm B E1,
            CRing.add_assoc E1 B E2, ← CRing.add_assoc]
    · split
      · rw [Poly4.eval, hadd ((m2, c2) :: r2)]
        simp only [Poly4.eval, CRing.add_assoc]
      · rw [Poly4.eval, ih2]
        simp only [Poly4.eval]
        let A := CRing.intCast c1 * Mon4.eval x u v w m1
        let B := CRing.intCast c2 * Mon4.eval x u v w m2
        let E1 := Poly4.eval x u v w r1
        let E2 := Poly4.eval x u v w r2
        change B + ((A + E1) + E2) = (A + E1) + (B + E2)
        rw [← CRing.add_assoc, CRing.add_comm B (A + E1), CRing.add_assoc]

theorem Poly4.eval_add {R : Type u} [CRing R] (x u v w : R) (p q : Poly4) :
    Poly4.eval x u v w (Poly4.add p q) = Poly4.eval x u v w p + Poly4.eval x u v w q := by
  induction p generalizing q with
  | nil => simp [Poly4.add, Poly4.eval, CRing.zero_add]
  | cons t1 r1 ih1 =>
    rcases t1 with ⟨m1, c1⟩
    cases q with
    | nil => simp [Poly4.add, Poly4.eval, CRing.add_zero]
    | cons t2 r2 =>
      simp only [Poly4.add, Poly4.eval]
      exact Poly4.eval_addAux x u v w m1 c1 r1 (Poly4.add r1) ih1 (t2 :: r2)

theorem Poly4.eval_scale {R : Type u} [CRing R] (x u v w : R) (k : Int) (p : Poly4) :
    Poly4.eval x u v w (Poly4.scale k p) = CRing.intCast k * Poly4.eval x u v w p := by
  simp only [Poly4.scale]
  split
  · rename_i hk0
    have hk : k = 0 := beq_iff_eq.mp hk0
    subst hk; simp [Poly4.eval]
  · induction p with
    | nil => simp [Poly4.eval]
    | cons hd tl ih =>
      rcases hd with ⟨m, c⟩
      simp only [List.map, Poly4.eval, ih, CRing.intCast_mul, CRing.left_distrib, CRing.mul_assoc]

theorem Poly4.eval_mulTerm {R : Type u} [CRing R] (x u v w : R) (m : Mon4) (c : Int) (p : Poly4) :
    Poly4.eval x u v w (Poly4.mulTerm m c p) =
      CRing.intCast c * Mon4.eval x u v w m * Poly4.eval x u v w p := by
  simp only [Poly4.mulTerm]
  split
  · rename_i hc0
    have hc : c = 0 := beq_iff_eq.mp hc0
    subst hc; simp [Poly4.eval]
  · induction p with
    | nil => simp [Poly4.eval]
    | cons hd tl ih =>
      rcases hd with ⟨m', c'⟩
      simp only [List.map, Poly4.eval, ih, CRing.intCast_mul, Mon4.eval_add, CRing.left_distrib]
      congr 1
      let C1 : R := CRing.intCast c
      let C2 : R := CRing.intCast c'
      let M1 := Mon4.eval x u v w m
      let M2 := Mon4.eval x u v w m'
      change (C1 * C2) * (M1 * M2) = (C1 * M1) * (C2 * M2)
      rw [CRing.mul_assoc, ← CRing.mul_assoc C2 M1 M2, CRing.mul_comm C2 M1,
          CRing.mul_assoc M1 C2 M2, ← CRing.mul_assoc]

theorem Poly4.eval_mul {R : Type u} [CRing R] (x u v w : R) (p q : Poly4) :
    Poly4.eval x u v w (Poly4.mul p q) = Poly4.eval x u v w p * Poly4.eval x u v w q := by
  induction p with
  | nil => simp [Poly4.mul, Poly4.eval]
  | cons hd tl ih =>
    rcases hd with ⟨m, c⟩
    cases tl with
    | nil =>
      simp only [Poly4.mul, Poly4.eval_mulTerm, Poly4.eval, CRing.add_zero]
    | cons hd2 tl2 =>
      simp only [Poly4.mul, Poly4.eval_add, Poly4.eval_mulTerm, ih, Poly4.eval, CRing.right_distrib]

theorem Poly4.eval_one {R : Type u} [CRing R] (x u v w : R) :
    Poly4.eval x u v w Poly4.one = 1 := by
  simp [Poly4.one, Poly4.eval, Mon4.eval]

theorem Poly4.eval_mulFast {R : Type u} [CRing R] (x u v w : R) (p q : Poly4) :
    Poly4.eval x u v w (Poly4.mulFast p q) = Poly4.eval x u v w p * Poly4.eval x u v w q := by
  unfold Poly4.mulFast
  split
  · simp [Poly4.eval]
  · simp [Poly4.eval]
  · simp [Poly4.eval, Mon4.eval, CRing.one_mul]
  · simp [Poly4.eval, Mon4.eval, CRing.mul_one]
  · split
    · exact Poly4.eval_mul x u v w p q
    · rw [Poly4.eval_mul, CRing.mul_comm]

theorem Poly4.eval_pow {R : Type u} [CRing R] (x u v w : R) (p : Poly4) (n : Nat) :
    Poly4.eval x u v w (Poly4.pow p n) = CRing.pow (Poly4.eval x u v w p) n := by
  induction n with
  | zero => exact Poly4.eval_one x u v w
  | succ k ih =>
    simp only [Poly4.pow, Poly4.eval_mulFast, ih, CRing.pow, CRing.mul_comm]

private theorem Poly4.eval_powListAux {R : Type u} [CRing R] (x u v w : R)
    (p acc : Poly4) (n k : Nat) (hk : k ≤ n) :
    Poly4.eval x u v w (listGetPoly4 (Poly4.powListAux p acc n) k) =
      Poly4.eval x u v w acc * CRing.pow (Poly4.eval x u v w p) k := by
  induction n generalizing acc k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0
    simp [Poly4.powListAux, listGetPoly4]
  | succ m ih =>
    cases k with
    | zero => simp [Poly4.powListAux, listGetPoly4]
    | succ j =>
      simp only [Poly4.powListAux, listGetPoly4]
      rw [ih (Poly4.mulFast p acc) j (by omega), Poly4.eval_mulFast]
      rw [CRing.mul_comm (Poly4.eval x u v w p) (Poly4.eval x u v w acc), CRing.mul_assoc]
      rw [CRing.mul_comm (Poly4.eval x u v w p) (CRing.pow (Poly4.eval x u v w p) j)]
      rfl

theorem Poly4.eval_powList {R : Type u} [CRing R] (x u v w : R)
    (p : Poly4) (n k : Nat) (hk : k ≤ n) :
    Poly4.eval x u v w (listGetPoly4 (Poly4.powList p n) k) =
      CRing.pow (Poly4.eval x u v w p) k := by
  unfold Poly4.powList
  rw [Poly4.eval_powListAux x u v w p Poly4.one n k hk, Poly4.eval_one, CRing.one_mul]

/-! ## 3. Symbolic Evaluators for `addOut` and `addWorkWUV` Using Precomputed Power Tables -/

def maxDegU4 : List (Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (a, _, _, _) :: rest => Nat.max a (maxDegU4 rest)

def maxDegV4 : List (Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (_, b, _, _) :: rest => Nat.max b (maxDegV4 rest)

def maxDegW4 : List (Nat × Nat × Nat × Int) → Nat
  | [] => 0
  | (_, _, c, _) :: rest => Nat.max c (maxDegW4 rest)

def evalTrivarFromPows4 (uPows vPows wPows : List Poly4) : List (Nat × Nat × Nat × Int) → Poly4
  | [] => []
  | (a, b, c, coeff) :: rest =>
    let mon := Poly4.mulFast (listGetPoly4 uPows a)
                 (Poly4.mulFast (listGetPoly4 vPows b) (listGetPoly4 wPows c))
    Poly4.add (Poly4.scale coeff mon) (evalTrivarFromPows4 uPows vPows wPows rest)

def evalTrivarPoly4 (pu pv pw : Poly4) (terms : List (Nat × Nat × Nat × Int)) : Poly4 :=
  let uPows := Poly4.powList pu (maxDegU4 terms)
  let vPows := Poly4.powList pv (maxDegV4 terms)
  let wPows := Poly4.powList pw (maxDegW4 terms)
  evalTrivarFromPows4 uPows vPows wPows terms

private theorem evalTrivarFromPows4_sound {R : Type u} [CRing R] (x u v w : R)
    (pu pv pw : Poly4) (mu mv mw : Nat) (terms : List (Nat × Nat × Nat × Int))
    (hu : maxDegU4 terms ≤ mu) (hv : maxDegV4 terms ≤ mv) (hw : maxDegW4 terms ≤ mw) :
    Poly4.eval x u v w
      (evalTrivarFromPows4 (Poly4.powList pu mu) (Poly4.powList pv mv) (Poly4.powList pw mw) terms) =
      evalTrivar (Poly4.eval x u v w pu) (Poly4.eval x u v w pv) (Poly4.eval x u v w pw)
        (terms.map fun (a, b, c, cf) => (a, b, c, (1 : R) * CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c, cf⟩
    simp only [maxDegU4, maxDegV4, maxDegW4] at hu hv hw
    have ha : a ≤ mu := Nat.le_trans (Nat.le_max_left a _) hu
    have htu : maxDegU4 tl ≤ mu := Nat.le_trans (Nat.le_max_right a _) hu
    have hb : b ≤ mv := Nat.le_trans (Nat.le_max_left b _) hv
    have htv : maxDegV4 tl ≤ mv := Nat.le_trans (Nat.le_max_right b _) hv
    have hc : c ≤ mw := Nat.le_trans (Nat.le_max_left c _) hw
    have htw : maxDegW4 tl ≤ mw := Nat.le_trans (Nat.le_max_right c _) hw
    simp only [evalTrivarFromPows4, List.map, evalTrivar, Poly4.eval_add, Poly4.eval_scale,
      Poly4.eval_mulFast, Poly4.eval_powList x u v w pu mu a ha, Poly4.eval_powList x u v w pv mv b hb,
      Poly4.eval_powList x u v w pw mw c hc, ih htu htv htw, CRing.one_mul]

theorem evalTrivarPoly4_sound {R : Type u} [CRing R] (x u v w : R)
    (pu pv pw : Poly4) (terms : List (Nat × Nat × Nat × Int)) :
    Poly4.eval x u v w (evalTrivarPoly4 pu pv pw terms) =
      evalTrivar (Poly4.eval x u v w pu) (Poly4.eval x u v w pv) (Poly4.eval x u v w pw)
        (terms.map fun (a, b, c, cf) => (a, b, c, (1 : R) * CRing.intCast cf)) :=
  evalTrivarFromPows4_sound x u v w pu pv pw (maxDegU4 terms) (maxDegV4 terms) (maxDegW4 terms)
    terms (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _)

def evalBivarPoly4 (pu pv : Poly4) : List (Nat × Nat × Int) → Poly4
  | [] => []
  | (a, b, cf) :: rest =>
    Poly4.add (Poly4.scale cf (Poly4.mulFast (Poly4.pow pu a) (Poly4.pow pv b)))
      (evalBivarPoly4 pu pv rest)

theorem evalBivarPoly4_sound {R : Type u} [CRing R] (x u v w : R)
    (pu pv : Poly4) (terms : List (Nat × Nat × Int)) :
    Poly4.eval x u v w (evalBivarPoly4 pu pv terms) =
      evalBivar (Poly4.eval x u v w pu) (Poly4.eval x u v w pv)
        (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, cf⟩
    simp only [evalBivarPoly4, List.map, evalBivar, Poly4.eval_add, Poly4.eval_scale,
      Poly4.eval_mulFast, Poly4.eval_pow, ih]

/-! ## 4. Symbolic Program Execution & Master Soundness Bridge -/

def exec4PolyAux :
    List Pass4PassiveInstr → Poly4 × Poly4 × Poly4 × Poly4 → Poly4 × Poly4 × Poly4 × Poly4
  | [], st => st
  | .addOut terms :: rest, (po, pu, pv, pw) =>
    exec4PolyAux rest (Poly4.add po (evalTrivarPoly4 pu pv pw terms), pu, pv, pw)
  | .addWorkV c d :: rest, (po, pu, pv, pw) =>
    exec4PolyAux rest (po, pu, Poly4.add pv (Poly4.scale c (Poly4.pow pu d)), pw)
  | .addWorkW c d :: rest, (po, pu, pv, pw) =>
    exec4PolyAux rest (po, pu, pv, Poly4.add pw (Poly4.scale c (Poly4.pow pu d)))
  | .addWorkWUV terms :: rest, (po, pu, pv, pw) =>
    exec4PolyAux rest (po, pu, pv, Poly4.add pw (evalBivarPoly4 pu pv terms))
  | .addInputU α :: rest, (po, pu, pv, pw) =>
    exec4PolyAux rest (po, Poly4.add pu (Poly4.scale α [(⟨1, 0, 0, 0⟩, 1)]), pv, pw)

def exec4Poly (p : List Pass4PassiveInstr) : Poly4 × Poly4 × Poly4 × Poly4 :=
  exec4PolyAux p ([], [(⟨0, 1, 0, 0⟩, 1)], [(⟨0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 1⟩, 1)])

private theorem exec4PolyAux_sound {R : Type u} [CRing R] (x o u v w : R)
    (p : List Pass4PassiveInstr) (po pu pv pw : Poly4) :
    Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut (1 : R) p)
      (o + Poly4.eval x u v w po, Poly4.eval x u v w pu, Poly4.eval x u v w pv, Poly4.eval x u v w pw) =
      let res := exec4PolyAux p (po, pu, pv, pw)
      (o + Poly4.eval x u v w res.1, Poly4.eval x u v w res.2.1,
       Poly4.eval x u v w res.2.2.1, Poly4.eval x u v w res.2.2.2) := by
  induction p generalizing po pu pv pw with
  | nil => rfl
  | cons instr rest ih =>
    cases instr with
    | addOut terms =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec, exec4PolyAux]
      have h1 : o + Poly4.eval x u v w po +
          evalTrivar (Poly4.eval x u v w pu) (Poly4.eval x u v w pv) (Poly4.eval x u v w pw)
            (terms.map fun (a, b, c, cf) => (a, b, c, (1 : R) * CRing.intCast cf)) =
          o + Poly4.eval x u v w (Poly4.add po (evalTrivarPoly4 pu pv pw terms)) := by
        rw [Poly4.eval_add, evalTrivarPoly4_sound, CRing.add_assoc]
      rw [h1]
      exact ih (Poly4.add po (evalTrivarPoly4 pu pv pw terms)) pu pv pw
    | addWorkV c d =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec, exec4PolyAux]
      have h1 : Poly4.eval x u v w pv + CRing.intCast c * CRing.pow (Poly4.eval x u v w pu) d =
          Poly4.eval x u v w (Poly4.add pv (Poly4.scale c (Poly4.pow pu d))) := by
        rw [Poly4.eval_add, Poly4.eval_scale, Poly4.eval_pow]
      rw [h1]
      exact ih po pu (Poly4.add pv (Poly4.scale c (Poly4.pow pu d))) pw
    | addWorkW c d =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec, exec4PolyAux]
      have h1 : Poly4.eval x u v w pw + CRing.intCast c * CRing.pow (Poly4.eval x u v w pu) d =
          Poly4.eval x u v w (Poly4.add pw (Poly4.scale c (Poly4.pow pu d))) := by
        rw [Poly4.eval_add, Poly4.eval_scale, Poly4.eval_pow]
      rw [h1]
      exact ih po pu pv (Poly4.add pw (Poly4.scale c (Poly4.pow pu d)))
    | addWorkWUV terms =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec, exec4PolyAux]
      have h1 : Poly4.eval x u v w pw +
          evalBivar (Poly4.eval x u v w pu) (Poly4.eval x u v w pv)
            (terms.map fun (a, b, cf) => (a, b, CRing.intCast cf)) =
          Poly4.eval x u v w (Poly4.add pw (evalBivarPoly4 pu pv terms)) := by
        rw [Poly4.eval_add, evalBivarPoly4_sound]
      rw [h1]
      exact ih po pu pv (Poly4.add pw (evalBivarPoly4 pu pv terms))
    | addInputU α =>
      simp only [Pass4PassiveProg.scaleOut, List.map, Pass4PassiveInstr.scaleOut,
        Pass4PassiveProg.exec, Pass4PassiveInstrR.exec, exec4PolyAux]
      have hx : Poly4.eval x u v w (Poly4.scale α [(⟨1, 0, 0, 0⟩, 1)]) = CRing.intCast α * x := by
        simp [Poly4.eval_scale, Poly4.eval, Mon4.eval, CRing.one_mul]
      have h1 : Poly4.eval x u v w pu + CRing.intCast α * x =
          Poly4.eval x u v w (Poly4.add pu (Poly4.scale α [(⟨1, 0, 0, 0⟩, 1)])) := by
        rw [Poly4.eval_add, hx]
      rw [h1]
      exact ih po (Poly4.add pu (Poly4.scale α [(⟨1, 0, 0, 0⟩, 1)])) pv pw

/-- Master soundness bridge for 4-register passive programs over arbitrary `CRing R`. -/
theorem exec4Poly_certifies_monic {R : Type u} [CRing R]
    (p : List Pass4PassiveInstr) (N : Nat) (D : Int)
    (hcert : exec4Poly p =
      ([(⟨N, 0, 0, 0⟩, D)], [(⟨0, 1, 0, 0⟩, 1)], [(⟨0, 0, 1, 0⟩, 1)], [(⟨0, 0, 0, 1⟩, 1)]))
    (invD : R) (hinv : invD * CRing.intCast D = 1) (x o u v w : R) :
    Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut invD p) (o, u, v, w) =
      (o + CRing.pow x N, u, v, w) := by
  have h1 := exec4PolyAux_sound (R := R) x o u v w p
    [] [(⟨0, 1, 0, 0⟩, 1)] [(⟨0, 0, 1, 0⟩, 1)] [(⟨0, 0, 0, 1⟩, 1)]
  have he0 : Poly4.eval x u v w [] = (0 : R) := rfl
  have heu : Poly4.eval x u v w [(⟨0, 1, 0, 0⟩, 1)] = u := by
    simp [Poly4.eval, Mon4.eval, CRing.one_mul]
  have hev : Poly4.eval x u v w [(⟨0, 0, 1, 0⟩, 1)] = v := by
    simp [Poly4.eval, Mon4.eval, CRing.one_mul]
  have hew : Poly4.eval x u v w [(⟨0, 0, 0, 1⟩, 1)] = w := by
    simp [Poly4.eval, Mon4.eval, CRing.one_mul]
  rw [he0, heu, hev, hew, CRing.add_zero] at h1
  change Pass4PassiveProg.exec x (Pass4PassiveProg.scaleOut (1 : R) p) (o, u, v, w) =
    let res := exec4Poly p
    (o + Poly4.eval x u v w res.1, Poly4.eval x u v w res.2.1,
     Poly4.eval x u v w res.2.2.1, Poly4.eval x u v w res.2.2.2) at h1
  rw [hcert] at h1
  simp only [Poly4.eval, Mon4.eval, CRing.pow_zero, CRing.pow_one, CRing.mul_one, CRing.add_zero,
    CRing.intCast_one, CRing.one_mul] at h1
  have hscale := Pass4PassiveProg.exec_scaleOut (R := R) invD x o o u v w p
  have h2 := hscale.1
  have h3 := hscale.2 (CRing.intCast D * CRing.pow x N) (by rw [h1])
  rw [h1] at h2
  have hprod : invD * (CRing.intCast D * CRing.pow x N) = CRing.pow x N := by
    rw [← CRing.mul_assoc, hinv, CRing.one_mul]
  rw [hprod] at h3
  exact Prod.ext h3 h2

end CatalyticT1
