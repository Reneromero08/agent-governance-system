/- A flagged erasure with probability 1/2. The flag is level 2.
Integer scales are attached to matrix names. No numerical square root. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace FormalGen.Flagged

abbrev Site := Fin 3
abbrev Ix := Bool × Site
abbrev Mat := Ix → Ix → Int
def site (d : Bool) : Site := if d then 1 else 0
def eqI {A : Type} [DecidableEq A] (i j : A) : Int := if i = j then 1 else 0
def sum3 (f : Site → Int) : Int := f 0 + f 1 + f 2
def sum6 (f : Ix → Int) : Int :=
  sum3 (fun i => f (false, i)) + sum3 (fun i => f (true, i))

-- Amplitudes times two for the normalized reference, environment and receiver.
def amp (r : Bool) (e b : Site) : Int :=
  eqI (site r) b * eqI e 2 + eqI (site r) e * eqI b 2

def joint4 (i j : Ix) : Int := sum3 fun b => amp i.1 i.2 b * amp j.1 j.2 b
def survivor4 (i j : Ix) : Int := sum3 fun e => amp i.1 e i.2 * amp j.1 e j.2
def marginal4 (i j : Site) : Int :=
  joint4 (false,i) (false,j) + joint4 (true,i) (true,j)
def product8 (i j : Ix) : Int := eqI i.1 j.1 * marginal4 i.2 j.2
def mul (x y : Mat) (i j : Ix) : Int := sum6 fun k => x i k * y k j
def tr (m : Mat) : Int := sum6 fun i => m i i
def factor (i : Ix) (k : Site) : Int :=
  eqI (site i.1) i.2 * eqI k 2 + eqI i.2 2 * eqI k (site i.1)

-- Explicit Gram factor (two identical columns for each flag diagonal).
def root8 (i j : Ix) : Int :=
  (sum3 fun k => factor i k * factor j k) + eqI i j * eqI i.2 2
def gramFactor (i k : Ix) : Int :=
  if k.1 then eqI i.2 2 * eqI (site i.1) k.2 else factor i k.2

def SquareRootCertificate (root : Mat) : Prop :=
  (∀ i j, mul joint4 product8 i j = mul product8 joint4 i j) ∧
  (∀ i j, root i j = sum6 fun k => gramFactor i k * gramFactor j k) ∧
  (∀ i j, mul root root i j = 2 * mul joint4 product8 i j)

-- Keep the two data levels. Test the flag and prepare I/2 if it is set.
def output8 (r s a b : Bool) : Int :=
  2 * survivor4 (r,site a) (s,site b) + eqI a b * survivor4 (r,2) (s,2)
def fixedScore : Rat := ((tr root8 : Rat) / 8)^2
def receivedScore : Rat :=
  ((output8 false false false false + output8 false true false true +
    output8 true false true false + output8 true true true true : Int) : Rat) / 16

theorem fixed_marginal_gap :
    tr joint4 = 4 ∧ tr product8 = 8 ∧ SquareRootCertificate root8 ∧
    (∀ r s a b : Bool, output8 r s a b =
      2 * eqI r a * eqI s b + eqI r s * eqI a b) ∧
    fixedScore = 9/16 ∧ receivedScore = 5/8 ∧ fixedScore < receivedScore := by
  unfold SquareRootCertificate
  simp only [Ix, Prod.forall]
  decide +kernel

section
open Lean.Grind
variable {R : Type} [Field R] [LE R] [LT R] [Std.IsLinearOrder R]
  [Std.LawfulOrderLT R] [OrderedRing R]

-- For the orthogonal flag family, derive the whole open-interval gap.
-- The successful branch retains the diary. In the flag branch the
-- reference is independent and I/2, so the Bell expectation is tr(out)/4.
theorem erasure_family (p : R) (hp : 0 < p) (hq : p < 1) :
    (p + (1-p)/4) - (p+(1-p)/2)^2 = p*(1-p)/4 ∧
    (p+(1-p)/2)^2 < p + (1-p)/4 := by
  have hx : 0 < p*(1-p) := OrderedRing.mul_pos hp (by grind)
  grind

theorem flagged_upper (success a b : R) (hs : success ≤ 1) (ht : a + b = 1) :
    success/2 + (a+b)/8 ≤ 5/8 := by grind
end
end FormalGen.Flagged
