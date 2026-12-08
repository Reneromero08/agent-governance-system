-- SPDX-License-Identifier: Apache-2.0
import CatalyticN9B.CommRing

/-!
# Three-Register Passive Model & Sparse Trivariate Kernel Reflection (`CatalyticN9B.Poly3`)

Verbatim match to A. S. Donahue's `Pass3InstrR` / `Pass3Prog.exec` / `loopStep`
(`ThreeRegisterBreakthrough.lean`, `catalytic-register-frontiers` v1.1.0), with
a fast structurally-recursive `Poly3` reducer (zero Mathlib, pure kernel `rfl`).
-/

namespace CatalyticN9B

universe u

/-! ## 1. Literal 3-Register Passive-Output Register Program Model (Vinciguerra Def. 2.2) -/

inductive Pass3InstrR (R : Type u) where
  | addOut (terms : List (Nat × Nat × R)) : Pass3InstrR R
  | addWorkV (coeff : R) (deg : Nat) : Pass3InstrR R
  | addInputU (alpha : R) : Pass3InstrR R

abbrev Pass3Instr := Pass3InstrR Int

def Pass3Prog.accesses {R : Type u} : List (Pass3InstrR R) → Nat
  | [] => 0
  | .addOut _ :: rest => Pass3Prog.accesses rest
  | .addWorkV _ _ :: rest => Pass3Prog.accesses rest
  | .addInputU _ :: rest => 1 + Pass3Prog.accesses rest

def evalBivar {R : Type u} [CRing R] (u v : R) : List (Nat × Nat × R) → R
  | [] => 0
  | (a, b, c) :: rest => c * (CRing.pow u a * CRing.pow v b) + evalBivar u v rest

def Pass3InstrR.exec {R : Type u} [CRing R] (x : R) (st : R × R × R) :
    Pass3InstrR R → R × R × R
  | .addOut terms => (st.1 + evalBivar st.2.1 st.2.2 terms, st.2.1, st.2.2)
  | .addWorkV c d => (st.1, st.2.1, st.2.2 + c * CRing.pow st.2.1 d)
  | .addInputU α => (st.1, st.2.1 + α * x, st.2.2)

def Pass3Prog.exec {R : Type u} [CRing R] (x : R) :
    List (Pass3InstrR R) → (R × R × R) → (R × R × R)
  | [], st => st
  | i :: rest, st => Pass3Prog.exec x rest (i.exec x st)

def Pass3Instr.scaleOut {R : Type u} [CRing R] (s : R) : Pass3Instr → Pass3InstrR R
  | .addOut terms => .addOut (terms.map fun (a, b, c) => (a, b, s * CRing.intCast c))
  | .addWorkV c d => .addWorkV (CRing.intCast c) d
  | .addInputU α => .addInputU (CRing.intCast α)

def Pass3Prog.scaleOut {R : Type u} [CRing R] (s : R) (p : List Pass3Instr) :
    List (Pass3InstrR R) :=
  p.map (Pass3Instr.scaleOut s)

def loopStep (d : Nat) (F : List (Nat × Nat × Int)) (q_next alpha : Int) : List Pass3Instr :=
  [.addOut F] ++
  (if q_next == 0 then [] else [.addWorkV (-q_next) d]) ++
  [.addInputU alpha] ++
  (if q_next == 0 then [] else [.addWorkV q_next d])

theorem Pass3Prog.scaleOut_accesses {R : Type u} [CRing R] (s : R) (p : List Pass3Instr) :
    Pass3Prog.accesses (Pass3Prog.scaleOut s p) = Pass3Prog.accesses p := by
  induction p with
  | nil => rfl
  | cons i rest ih =>
    cases i <;>
      exact (by
        change Pass3Prog.accesses (Pass3Instr.scaleOut s _ :: Pass3Prog.scaleOut s rest) = _
        simp only [Pass3Instr.scaleOut, Pass3Prog.accesses, ih])

theorem evalBivar_scale {R : Type u} [CRing R] (s u v : R)
    (terms : List (Nat × Nat × Int)) :
    evalBivar u v (terms.map fun (a, b, c) => (a, b, s * CRing.intCast c)) =
      s * evalBivar u v (terms.map fun (a, b, c) => (a, b, CRing.intCast c)) := by
  induction terms with
  | nil => simp [evalBivar]
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c⟩
    simp only [List.map, evalBivar, ih, CRing.left_distrib, CRing.mul_assoc]

theorem Pass3Prog.exec_scaleOut {R : Type u} [CRing R] (s x o o' u v : R) (p : List Pass3Instr) :
    let res1 := Pass3Prog.exec x (Pass3Prog.scaleOut (1 : R) p) (o, u, v)
    let resS := Pass3Prog.exec x (Pass3Prog.scaleOut s p) (o', u, v)
    resS.2 = res1.2 ∧
    ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ := by
  induction p generalizing o o' u v with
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
      change let res1 := Pass3Prog.exec x (Pass3Prog.scaleOut (1 : R) rest)
               (o + evalBivar u v (terms.map fun (a, b, c) => (a, b, (1 : R) * CRing.intCast c)), u, v)
             let resS := Pass3Prog.exec x (Pass3Prog.scaleOut s rest)
               (o' + evalBivar u v (terms.map fun (a, b, c) => (a, b, s * CRing.intCast c)), u, v)
             resS.2 = res1.2 ∧ ∀ Δ : R, res1.1 = o + Δ → resS.1 = o' + s * Δ
      let raw := evalBivar u v (terms.map fun (a, b, c) => (a, b, CRing.intCast c))
      have h1 : evalBivar u v (terms.map fun (a, b, c) => (a, b, (1 : R) * CRing.intCast c)) = raw := by
        rw [evalBivar_scale, CRing.one_mul]
      have hS : evalBivar u v (terms.map fun (a, b, c) => (a, b, s * CRing.intCast c)) = s * raw :=
        evalBivar_scale s u v terms
      rw [h1, hS]
      have hrec := ih (o + raw) (o' + s * raw) u v
      refine ⟨hrec.1, ?_⟩
      intro Δ hΔ
      have hΔ' : (Pass3Prog.exec x (Pass3Prog.scaleOut (1 : R) rest) (o + raw, u, v)).1 =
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
      simp only [Pass3Prog.scaleOut, List.map, Pass3Instr.scaleOut, Pass3Prog.exec, Pass3InstrR.exec]
      exact ih o o' u (v + CRing.intCast c * CRing.pow u d)
    | addInputU α =>
      simp only [Pass3Prog.scaleOut, List.map, Pass3Instr.scaleOut, Pass3Prog.exec, Pass3InstrR.exec]
      exact ih o o' (u + CRing.intCast α * x) v

/-! ## 2. Verified Sparse Trivariate Integer Polynomial Reducer (`Poly3`) -/

abbrev Mon3 := Nat × Nat × Nat

def Mon3.lt (a b : Mon3) : Bool :=
  if a.1 != b.1 then a.1 < b.1
  else if a.2.1 != b.2.1 then a.2.1 < b.2.1
  else a.2.2 < b.2.2

abbrev Poly3 := List (Mon3 × Int)

def Poly3.eval {R : Type u} [CRing R] (x u v : R) : Poly3 → R
  | [] => 0
  | ((dx, du, dv), c) :: rest =>
    CRing.intCast c * (CRing.pow x dx * (CRing.pow u du * CRing.pow v dv)) + Poly3.eval x u v rest

def Poly3.addAux (m1 : Mon3) (c1 : Int) (addR1 : Poly3 → Poly3) : Poly3 → Poly3
  | [] => (m1, c1) :: addR1 []
  | (m2, c2) :: r2 =>
    if m1 == m2 then
      let c := c1 + c2
      if c == 0 then addR1 r2
      else (m1, c) :: addR1 r2
    else if Mon3.lt m1 m2 then
      (m1, c1) :: addR1 ((m2, c2) :: r2)
    else
      (m2, c2) :: Poly3.addAux m1 c1 addR1 r2

def Poly3.add : Poly3 → Poly3 → Poly3
  | [], q => q
  | (m1, c1) :: r1, q => Poly3.addAux m1 c1 (Poly3.add r1) q

def Poly3.scale (k : Int) (p : Poly3) : Poly3 :=
  if k == 0 then []
  else p.map fun (m, c) => (m, k * c)

def Poly3.mulTerm (m : Mon3) (c : Int) (p : Poly3) : Poly3 :=
  if c == 0 then []
  else p.map fun (m', c') => ((m.1 + m'.1, m.2.1 + m'.2.1, m.2.2 + m'.2.2), c * c')

def Poly3.mul : Poly3 → Poly3 → Poly3
  | [], _ => []
  | (m, c) :: rest, q => Poly3.add (Poly3.mulTerm m c q) (Poly3.mul rest q)

/-- Fast multiplication putting the shorter polynomial on the left. -/
def Poly3.mulFast (p q : Poly3) : Poly3 :=
  if p.length ≤ q.length then Poly3.mul p q else Poly3.mul q p

/-- Power table `[1, p, p^2, ..., p^n]` built with `p` on the left of every multiply. -/
def Poly3.powListAux (p acc : Poly3) : Nat → List Poly3
  | 0 => [acc]
  | n + 1 => acc :: Poly3.powListAux p (Poly3.mulFast p acc) n

def Poly3.powList (p : Poly3) (n : Nat) : List Poly3 :=
  Poly3.powListAux p [((0, 0, 0), 1)] n

def Poly3.pow (p : Poly3) : Nat → Poly3
  | 0 => [((0, 0, 0), 1)]
  | n + 1 => Poly3.mulFast p (Poly3.pow p n)

private theorem Poly3.eval_addAux {R : Type u} [CRing R] (x u v : R)
    (m1 : Mon3) (c1 : Int) (r1 : Poly3) (addR1 : Poly3 → Poly3)
    (hadd : ∀ q, Poly3.eval x u v (addR1 q) = Poly3.eval x u v r1 + Poly3.eval x u v q)
    (q : Poly3) :
    Poly3.eval x u v (Poly3.addAux m1 c1 addR1 q) =
      (CRing.intCast c1 * (CRing.pow x m1.1 * (CRing.pow u m1.2.1 * CRing.pow v m1.2.2)) +
        Poly3.eval x u v r1) + Poly3.eval x u v q := by
  induction q with
  | nil =>
    rcases m1 with ⟨dx1, du1, dv1⟩
    simp only [Poly3.addAux, Poly3.eval, hadd [], CRing.add_zero]
  | cons t2 r2 ih2 =>
    rcases m1 with ⟨dx1, du1, dv1⟩
    rcases t2 with ⟨⟨dx2, du2, dv2⟩, c2⟩
    simp only [Poly3.addAux]
    split
    · rename_i heq
      have hmeq : (dx1, du1, dv1) = (dx2, du2, dv2) := beq_iff_eq.mp heq
      cases hmeq
      split
      · rename_i hc0
        have hc : c1 + c2 = 0 := beq_iff_eq.mp hc0
        rw [hadd r2]
        simp only [Poly3.eval]
        let M := CRing.pow x dx1 * (CRing.pow u du1 * CRing.pow v dv1)
        have hsum : (CRing.intCast c1 : R) * M + (CRing.intCast c2 : R) * M = 0 := by
          rw [← CRing.right_distrib, ← CRing.intCast_add, hc, CRing.intCast_zero, CRing.zero_mul]
        calc
          Poly3.eval x u v r1 + Poly3.eval x u v r2
              = 0 + (Poly3.eval x u v r1 + Poly3.eval x u v r2) := (CRing.zero_add _).symm
          _   = ((CRing.intCast c1 * M + CRing.intCast c2 * M) +
                 (Poly3.eval x u v r1 + Poly3.eval x u v r2)) := by rw [hsum]
          _   = (CRing.intCast c1 * M + Poly3.eval x u v r1) +
                (CRing.intCast c2 * M + Poly3.eval x u v r2) := by
                  rw [CRing.add_assoc, ← CRing.add_assoc (CRing.intCast c2 * M),
                      CRing.add_comm (CRing.intCast c2 * M) (Poly3.eval x u v r1),
                      CRing.add_assoc (Poly3.eval x u v r1), ← CRing.add_assoc]
      · rw [Poly3.eval, hadd r2, CRing.intCast_add, CRing.right_distrib]
        simp only [Poly3.eval]
        let A := CRing.intCast c1 * (CRing.pow x dx1 * (CRing.pow u du1 * CRing.pow v dv1))
        let B := CRing.intCast c2 * (CRing.pow x dx1 * (CRing.pow u du1 * CRing.pow v dv1))
        let E1 := Poly3.eval x u v r1
        let E2 := Poly3.eval x u v r2
        change (A + B) + (E1 + E2) = (A + E1) + (B + E2)
        rw [CRing.add_assoc, ← CRing.add_assoc B E1 E2, CRing.add_comm B E1,
            CRing.add_assoc E1 B E2, ← CRing.add_assoc]
    · split
      · rw [Poly3.eval, hadd (((dx2, du2, dv2), c2) :: r2)]
        simp only [Poly3.eval, CRing.add_assoc]
      · rw [Poly3.eval, ih2]
        simp only [Poly3.eval]
        let A := CRing.intCast c1 * (CRing.pow x dx1 * (CRing.pow u du1 * CRing.pow v dv1))
        let B := CRing.intCast c2 * (CRing.pow x dx2 * (CRing.pow u du2 * CRing.pow v dv2))
        let E1 := Poly3.eval x u v r1
        let E2 := Poly3.eval x u v r2
        change B + ((A + E1) + E2) = (A + E1) + (B + E2)
        rw [← CRing.add_assoc, CRing.add_comm B (A + E1), CRing.add_assoc]

theorem Poly3.eval_add {R : Type u} [CRing R] (x u v : R) (p q : Poly3) :
    Poly3.eval x u v (Poly3.add p q) = Poly3.eval x u v p + Poly3.eval x u v q := by
  induction p generalizing q with
  | nil => simp [Poly3.add, Poly3.eval, CRing.zero_add]
  | cons t1 r1 ih1 =>
    rcases t1 with ⟨m1, c1⟩
    simp only [Poly3.add, Poly3.eval]
    exact Poly3.eval_addAux x u v m1 c1 r1 (Poly3.add r1) ih1 q

theorem Poly3.eval_scale {R : Type u} [CRing R] (x u v : R) (k : Int) (p : Poly3) :
    Poly3.eval x u v (Poly3.scale k p) = CRing.intCast k * Poly3.eval x u v p := by
  simp only [Poly3.scale]
  split
  · rename_i hk0
    have hk : k = 0 := beq_iff_eq.mp hk0
    subst hk; simp [Poly3.eval]
  · induction p with
    | nil => simp [Poly3.eval]
    | cons hd tl ih =>
      rcases hd with ⟨⟨dx, du, dv⟩, c⟩
      simp only [List.map, Poly3.eval, ih, CRing.intCast_mul, CRing.left_distrib, CRing.mul_assoc]

theorem Poly3.eval_mulTerm {R : Type u} [CRing R] (x u v : R) (m : Mon3) (c : Int) (p : Poly3) :
    Poly3.eval x u v (Poly3.mulTerm m c p) =
      CRing.intCast c * (CRing.pow x m.1 * (CRing.pow u m.2.1 * CRing.pow v m.2.2)) *
        Poly3.eval x u v p := by
  simp only [Poly3.mulTerm]
  split
  · rename_i hc0
    have hc : c = 0 := beq_iff_eq.mp hc0
    subst hc; simp [Poly3.eval]
  · induction p with
    | nil => simp [Poly3.eval]
    | cons hd tl ih =>
      rcases hd with ⟨⟨dx, du, dv⟩, c'⟩
      simp only [List.map, Poly3.eval, ih, CRing.intCast_mul, CRing.pow_add, CRing.left_distrib]
      congr 1
      let C1 : R := CRing.intCast c
      let C2 : R := CRing.intCast c'
      let X1 := CRing.pow x m.1; let X2 := CRing.pow x dx
      let U1 := CRing.pow u m.2.1; let U2 := CRing.pow u du
      let V1 := CRing.pow v m.2.2; let V2 := CRing.pow v dv
      change (C1 * C2) * ((X1 * X2) * ((U1 * U2) * (V1 * V2))) =
        C1 * (X1 * (U1 * V1)) * (C2 * (X2 * (U2 * V2)))
      have hUV : (U1 * U2) * (V1 * V2) = (U1 * V1) * (U2 * V2) := by
        rw [CRing.mul_assoc, ← CRing.mul_assoc U2 V1 V2, CRing.mul_comm U2 V1,
            CRing.mul_assoc V1 U2 V2, ← CRing.mul_assoc]
      have hXUV : (X1 * X2) * ((U1 * V1) * (U2 * V2)) = (X1 * (U1 * V1)) * (X2 * (U2 * V2)) := by
        rw [CRing.mul_assoc, ← CRing.mul_assoc X2 (U1 * V1), CRing.mul_comm X2 (U1 * V1),
            CRing.mul_assoc (U1 * V1) X2, ← CRing.mul_assoc]
      rw [hUV, hXUV]
      rw [CRing.mul_assoc, ← CRing.mul_assoc C2 (X1 * (U1 * V1)), CRing.mul_comm C2 (X1 * (U1 * V1)),
          CRing.mul_assoc (X1 * (U1 * V1)) C2, ← CRing.mul_assoc]

theorem Poly3.eval_mul {R : Type u} [CRing R] (x u v : R) (p q : Poly3) :
    Poly3.eval x u v (Poly3.mul p q) = Poly3.eval x u v p * Poly3.eval x u v q := by
  induction p with
  | nil => simp [Poly3.mul, Poly3.eval]
  | cons hd tl ih =>
    rcases hd with ⟨⟨dx, du, dv⟩, c⟩
    simp only [Poly3.mul, Poly3.eval_add, Poly3.eval_mulTerm, ih, Poly3.eval, CRing.right_distrib]

theorem Poly3.eval_mulFast {R : Type u} [CRing R] (x u v : R) (p q : Poly3) :
    Poly3.eval x u v (Poly3.mulFast p q) = Poly3.eval x u v p * Poly3.eval x u v q := by
  unfold Poly3.mulFast
  split
  · exact Poly3.eval_mul x u v p q
  · rw [Poly3.eval_mul, CRing.mul_comm]

theorem Poly3.eval_pow {R : Type u} [CRing R] (x u v : R) (p : Poly3) (n : Nat) :
    Poly3.eval x u v (Poly3.pow p n) = CRing.pow (Poly3.eval x u v p) n := by
  induction n with
  | zero => simp [Poly3.pow, Poly3.eval]
  | succ k ih =>
    simp only [Poly3.pow, Poly3.eval_mulFast, ih, CRing.pow, CRing.mul_comm]

def listGetPoly3 : List Poly3 → Nat → Poly3
  | [], _ => []
  | hd :: _, 0 => hd
  | _ :: tl, n + 1 => listGetPoly3 tl n

private theorem Poly3.eval_powListAux {R : Type u} [CRing R] (x u v : R)
    (p acc : Poly3) (n k : Nat) (hk : k ≤ n) :
    Poly3.eval x u v (listGetPoly3 (Poly3.powListAux p acc n) k) =
      Poly3.eval x u v acc * CRing.pow (Poly3.eval x u v p) k := by
  induction n generalizing acc k with
  | zero =>
    have hk0 : k = 0 := by omega
    subst hk0
    simp [Poly3.powListAux, listGetPoly3]
  | succ m ih =>
    cases k with
    | zero => simp [Poly3.powListAux, listGetPoly3]
    | succ j =>
      simp only [Poly3.powListAux, listGetPoly3]
      rw [ih (Poly3.mulFast p acc) j (by omega), Poly3.eval_mulFast]
      rw [CRing.mul_comm (Poly3.eval x u v p) (Poly3.eval x u v acc), CRing.mul_assoc]
      rw [CRing.mul_comm (Poly3.eval x u v p) (CRing.pow (Poly3.eval x u v p) j)]
      rfl

theorem Poly3.eval_powList {R : Type u} [CRing R] (x u v : R)
    (p : Poly3) (n k : Nat) (hk : k ≤ n) :
    Poly3.eval x u v (listGetPoly3 (Poly3.powList p n) k) =
      CRing.pow (Poly3.eval x u v p) k := by
  unfold Poly3.powList
  rw [Poly3.eval_powListAux x u v p [((0, 0, 0), 1)] n k hk]
  simp [Poly3.eval, CRing.one_mul]

def maxDegU3 : List (Nat × Nat × Int) → Nat
  | [] => 0
  | (a, _, _) :: rest => Nat.max a (maxDegU3 rest)

def maxDegV3 : List (Nat × Nat × Int) → Nat
  | [] => 0
  | (_, b, _) :: rest => Nat.max b (maxDegV3 rest)

def evalBivarFromPows3 (uPows vPows : List Poly3) : List (Nat × Nat × Int) → Poly3
  | [] => []
  | (a, b, c) :: rest =>
    Poly3.add (Poly3.scale c (Poly3.mulFast (listGetPoly3 uPows a) (listGetPoly3 vPows b)))
      (evalBivarFromPows3 uPows vPows rest)

def evalBivarPoly3 (pu pv : Poly3) (terms : List (Nat × Nat × Int)) : Poly3 :=
  let uPows := Poly3.powList pu (maxDegU3 terms)
  let vPows := Poly3.powList pv (maxDegV3 terms)
  evalBivarFromPows3 uPows vPows terms

private theorem evalBivarFromPows3_sound {R : Type u} [CRing R] (x u v : R)
    (pu pv : Poly3) (mu mv : Nat) (terms : List (Nat × Nat × Int))
    (hu : maxDegU3 terms ≤ mu) (hv : maxDegV3 terms ≤ mv) :
    Poly3.eval x u v (evalBivarFromPows3 (Poly3.powList pu mu) (Poly3.powList pv mv) terms) =
      evalBivar (Poly3.eval x u v pu) (Poly3.eval x u v pv)
        (terms.map fun (a, b, c) => (a, b, (1 : R) * CRing.intCast c)) := by
  induction terms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨a, b, c⟩
    simp only [maxDegU3, maxDegV3] at hu hv
    have ha : a ≤ mu := Nat.le_trans (Nat.le_max_left a (maxDegU3 tl)) hu
    have htl_u : maxDegU3 tl ≤ mu := Nat.le_trans (Nat.le_max_right a (maxDegU3 tl)) hu
    have hb : b ≤ mv := Nat.le_trans (Nat.le_max_left b (maxDegV3 tl)) hv
    have htl_v : maxDegV3 tl ≤ mv := Nat.le_trans (Nat.le_max_right b (maxDegV3 tl)) hv
    simp only [evalBivarFromPows3, List.map, evalBivar, Poly3.eval_add, Poly3.eval_scale,
      Poly3.eval_mulFast, Poly3.eval_powList x u v pu mu a ha, Poly3.eval_powList x u v pv mv b hb,
      ih htl_u htl_v, CRing.one_mul]

theorem evalBivarPoly3_sound {R : Type u} [CRing R] (x u v : R)
    (pu pv : Poly3) (terms : List (Nat × Nat × Int)) :
    Poly3.eval x u v (evalBivarPoly3 pu pv terms) =
      evalBivar (Poly3.eval x u v pu) (Poly3.eval x u v pv)
        (terms.map fun (a, b, c) => (a, b, (1 : R) * CRing.intCast c)) :=
  evalBivarFromPows3_sound x u v pu pv (maxDegU3 terms) (maxDegV3 terms) terms
    (Nat.le_refl _) (Nat.le_refl _)

def exec3PolyAux : List Pass3Instr → Poly3 × Poly3 × Poly3 → Poly3 × Poly3 × Poly3
  | [], st => st
  | .addOut terms :: rest, (po, pu, pv) =>
    exec3PolyAux rest (Poly3.add po (evalBivarPoly3 pu pv terms), pu, pv)
  | .addWorkV c d :: rest, (po, pu, pv) =>
    exec3PolyAux rest (po, pu, Poly3.add pv (Poly3.scale c (Poly3.pow pu d)))
  | .addInputU α :: rest, (po, pu, pv) =>
    exec3PolyAux rest (po, Poly3.add pu (Poly3.scale α [((1, 0, 0), 1)]), pv)

def exec3Poly (p : List Pass3Instr) : Poly3 × Poly3 × Poly3 :=
  exec3PolyAux p ([], [((0, 1, 0), 1)], [((0, 0, 1), 1)])

private theorem exec3PolyAux_sound {R : Type u} [CRing R] (x o u v : R)
    (p : List Pass3Instr) (po pu pv : Poly3) :
    Pass3Prog.exec x (Pass3Prog.scaleOut (1 : R) p)
      (o + Poly3.eval x u v po, Poly3.eval x u v pu, Poly3.eval x u v pv) =
      let res := exec3PolyAux p (po, pu, pv)
      (o + Poly3.eval x u v res.1, Poly3.eval x u v res.2.1, Poly3.eval x u v res.2.2) := by
  induction p generalizing po pu pv with
  | nil => rfl
  | cons instr rest ih =>
    cases instr with
    | addOut terms =>
      simp only [Pass3Prog.scaleOut, List.map, Pass3Instr.scaleOut, Pass3Prog.exec,
        Pass3InstrR.exec, exec3PolyAux]
      have h1 : o + Poly3.eval x u v po +
          evalBivar (Poly3.eval x u v pu) (Poly3.eval x u v pv)
            (terms.map fun (a, b, c) => (a, b, (1 : R) * CRing.intCast c)) =
          o + Poly3.eval x u v (Poly3.add po (evalBivarPoly3 pu pv terms)) := by
        rw [Poly3.eval_add, evalBivarPoly3_sound, CRing.add_assoc]
      rw [h1]
      exact ih (Poly3.add po (evalBivarPoly3 pu pv terms)) pu pv
    | addWorkV c d =>
      simp only [Pass3Prog.scaleOut, List.map, Pass3Instr.scaleOut, Pass3Prog.exec,
        Pass3InstrR.exec, exec3PolyAux]
      have h1 : Poly3.eval x u v pv + CRing.intCast c * CRing.pow (Poly3.eval x u v pu) d =
          Poly3.eval x u v (Poly3.add pv (Poly3.scale c (Poly3.pow pu d))) := by
        rw [Poly3.eval_add, Poly3.eval_scale, Poly3.eval_pow]
      rw [h1]
      exact ih po pu (Poly3.add pv (Poly3.scale c (Poly3.pow pu d)))
    | addInputU α =>
      simp only [Pass3Prog.scaleOut, List.map, Pass3Instr.scaleOut, Pass3Prog.exec,
        Pass3InstrR.exec, exec3PolyAux]
      have hx : Poly3.eval x u v (Poly3.scale α [((1, 0, 0), 1)]) = CRing.intCast α * x := by
        simp [Poly3.eval_scale, Poly3.eval, CRing.one_mul]
      have h1 : Poly3.eval x u v pu + CRing.intCast α * x =
          Poly3.eval x u v (Poly3.add pu (Poly3.scale α [((1, 0, 0), 1)])) := by
        rw [Poly3.eval_add, hx]
      rw [h1]
      exact ih po (Poly3.add pu (Poly3.scale α [((1, 0, 0), 1)])) pv

/-- Master soundness bridge for 3-register passive programs over arbitrary `CRing R`. -/
theorem exec3Poly_certifies_monic {R : Type u} [CRing R]
    (p : List Pass3Instr) (N : Nat) (D : Int)
    (hcert : exec3Poly p = ([((N, 0, 0), D)], [((0, 1, 0), 1)], [((0, 0, 1), 1)]))
    (invD : R) (hinv : invD * CRing.intCast D = 1) (x o u v : R) :
    Pass3Prog.exec x (Pass3Prog.scaleOut invD p) (o, u, v) =
      (o + CRing.pow x N, u, v) := by
  have h1 := exec3PolyAux_sound (R := R) x o u v p [] [((0, 1, 0), 1)] [((0, 0, 1), 1)]
  have he0 : Poly3.eval x u v [] = (0 : R) := rfl
  have heu : Poly3.eval x u v [((0, 1, 0), 1)] = u := by
    simp [Poly3.eval, CRing.one_mul]
  have hev : Poly3.eval x u v [((0, 0, 1), 1)] = v := by
    simp [Poly3.eval, CRing.one_mul]
  rw [he0, heu, hev, CRing.add_zero] at h1
  change Pass3Prog.exec x (Pass3Prog.scaleOut (1 : R) p) (o, u, v) =
    let res := exec3Poly p
    (o + Poly3.eval x u v res.1, Poly3.eval x u v res.2.1, Poly3.eval x u v res.2.2) at h1
  rw [hcert] at h1
  simp only [Poly3.eval, CRing.pow_zero, CRing.pow_one, CRing.mul_one, CRing.add_zero,
    CRing.intCast_one, CRing.one_mul] at h1
  have hscale := Pass3Prog.exec_scaleOut (R := R) invD x o o u v p
  have h2 := hscale.1
  have h3 := hscale.2 (CRing.intCast D * CRing.pow x N) (by rw [h1])
  rw [h1] at h2
  have hprod : invD * (CRing.intCast D * CRing.pow x N) = CRing.pow x N := by
    rw [← CRing.mul_assoc, hinv, CRing.one_mul]
  rw [hprod] at h3
  exact Prod.ext h3 h2

end CatalyticN9B
