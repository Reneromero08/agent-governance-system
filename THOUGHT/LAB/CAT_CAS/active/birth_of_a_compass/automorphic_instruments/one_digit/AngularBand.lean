/- Algebra for angular-band obstructions, precision and orientation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace AngularBand
open Std Lean.Grind
set_option maxHeartbeats 1400000

variable {R : Type} [CommRing R]

-- Contributions to a contrast from the two parity classes.
theorem balanced (x y a b u v : R) (h : x+y=0) (g : a+b=0) :
    x*u+y*u+a*v+b*v = 0 := by
-- BEGIN_PROOF:balanced
  have z : x*u+y*u+a*v+b*v = (x+y)*u+(a+b)*v := by grind
  rw [z,h,g]
  grind
-- END_PROOF:balanced

-- Reflect both the input and the filter. State updates commute with exchange.
theorem reflect (x y a b p q u v : R) :
    x*p+y*q-(a*u+b*v) = y*q+x*p-(b*v+a*u) := by
-- BEGIN_PROOF:reflect
  grind
-- END_PROOF:reflect

theorem oddPower (s x : R) :
    ((x*x-2)*x-x)*(3*s-4*s^3) = (x^3-3*x)*(3*s-4*s^3) := by
-- BEGIN_PROOF:oddPower
  grind
-- END_PROOF:oddPower

theorem centering (n x y z : R) :
    n*(x+z)-(y+n*z) = n*x-y := by
-- BEGIN_PROOF:centering
  grind
-- END_PROOF:centering

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- The cubic price is largest inside the height interval. The whole
-- envelope is still controlled by its endpoint if edge >= 2*c.
theorem envelope (v edge c : R) (a : 0 <= v) (b : v <= 1)
    (d : 0 <= c) (h : 2*c <= edge) :
    v*edge + v*(1-v*v)*c <= edge := by
-- BEGIN_PROOF:envelope
  have v2 := OrderedRing.mul_le_mul_of_nonneg_left b a
  have w := OrderedRing.mul_nonneg (show 0 <= 2-v-v*v by grind) d
  have := OrderedRing.mul_nonneg (show 0 <= 1-v by grind)
    (show 0 <= edge-2*c+(2-v-v*v)*c by grind)
  grind
-- END_PROOF:envelope

theorem iterate (e f l base a b : R) (h : 0 <= l)
    (small : e <= a) (step : f <= base+l*e) (rounding : base+l*a <= b) :
    f <= b := by
-- BEGIN_PROOF:iterate
  have := OrderedRing.mul_le_mul_of_nonneg_left small h
  grind
-- END_PROOF:iterate

-- A common answer to the two exchanged targets fails when the gap exceeds two radii.
theorem ordered (a b v e : R) (gap : 2*e < a-b) (ha : a-v <= e)
    (hb : v-b <= e) : False := by
-- BEGIN_PROOF:ordered
  grind
-- END_PROOF:ordered

theorem margin (x y a b e : R) (h : 4*e < y-x)
    (ha : a-x <= 2*e) (hb : y-b <= 2*e) : a < b := by
-- BEGIN_PROOF:margin
  grind
-- END_PROOF:margin

def orient {X : Type} (bit : Bool) (x : X × X) : X × X :=
  if bit then x.swap else x

theorem oneBit {X : Type} (bit : Bool) (x : X × X) :
    orient bit (orient bit x) = x := by
-- BEGIN_PROOF:oneBit
  cases bit <;> cases x <;> rfl
-- END_PROOF:oneBit

-- Given a necessary band at the larger height and a sufficient
-- band at the smaller height, use monotonicity of the feasible set.
theorem plateau (N : Nat -> Nat) (mono : forall i j, i <= j -> N j <= N i)
    (s t u m : Nat) (a : s <= t) (b : t <= u)
    (lo : m < N u) (hi : N s <= m+1) : N t = m+1 := by
-- BEGIN_PROOF:plateau
  have := mono s t a
  have := mono t u b
  omega
-- END_PROOF:plateau

end AngularBand
#print axioms AngularBand.balanced
#print axioms AngularBand.reflect
#print axioms AngularBand.oddPower
#print axioms AngularBand.centering
#print axioms AngularBand.envelope
#print axioms AngularBand.iterate
#print axioms AngularBand.ordered
#print axioms AngularBand.margin
#print axioms AngularBand.oneBit
#print axioms AngularBand.plateau
