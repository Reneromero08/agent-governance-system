/- Algebraic parts of the angular height interval and calibration bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace PositionLaw
open Std Lean.Grind
set_option maxHeartbeats 1800000

variable {R : Type} [CommRing R]

def F (r x u : R) := (1-r*r)^2 + r*r*x*x + 4*r*r*u*u - 2*r*(1+r*r)*x*u
def N (r x u : R) := r*(1+r*r)*u-r*r*x
def B (r u : R) := (1-r*r)^2+4*r*r*u*u

theorem swap (r c u : R) :
    F r c u + F r (-c) u = 2*(B r u+r*r*c*c) ∧
    F r (-c) u - F r c u = 4*r*(1+r*r)*c*u := by
-- BEGIN_PROOF:swap
  unfold F B
  grind
-- END_PROOF:swap

theorem slope (r x u : R) :
    N r x u * F r x (-u) - N r x (-u) * F r x u =
      2*r*(1+r*r)*u*(B r u-r*r*x*x) ∧
    F r x u * F r x (-u) = (B r u+r*r*x*x)^2-(2*r*(1+r*r)*x*u)^2 := by
-- BEGIN_PROOF:slope
  unfold N F B
  grind
-- END_PROOF:slope

theorem parity (a b p q : R) (h : a+b=0) (k : a*p+b*q=0) :
    a*(p-q)=0 := by
-- BEGIN_PROOF:parity
  have z : a*(p-q) = a*p+b*q-(a+b)*q := by grind
  rw [z,k,h]
  grind
-- END_PROOF:parity

-- Each of the four channels may have the same gain, but a free gain
-- per channel can absorb a change of signal on every coordinate.
theorem erase (g h x y : R) : (g*y)*x = (g*x)*y ∧ h*(x*y) = h*(y*x) := by
-- BEGIN_PROOF:erase
  grind
-- END_PROOF:erase

theorem contrast (g u x y v w : R) :
    (g+u+x+v)-(g+u+y+v) = x-y ∧
    (g+u+x+v)+(g+u+y+v)-(g-u+x+w)-(g-u+y+w) = 4*u+2*(v-w) := by
-- BEGIN_PROOF:contrast
  grind
-- END_PROOF:contrast

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem quadratic (a b : R) (ha : 0 ≤ a) (hb : a ≤ b) : a*a ≤ b*b := by
-- BEGIN_PROOF:quadratic
  have h := OrderedRing.mul_nonneg (show 0 ≤ b-a by grind) (show 0 ≤ b+a by grind)
  grind
-- END_PROOF:quadratic

theorem scale (a b p q u v : R) (h : a+b=0) (k : a*p+b*q=0)
    (hp : p ≠ q) : a*u+b*v=0 := by
-- BEGIN_PROOF:scale
  have d := parity a b p q h k
  have e : a=0 := by
    by_cases e : 0 < a
    · by_cases f : q < p
      · have := OrderedRing.mul_pos e (show 0 < p-q by grind)
        grind
      · have := OrderedRing.mul_pos e (show 0 < q-p by grind)
        grind
    · by_cases f : q < p
      · have := OrderedRing.mul_nonneg (show 0 ≤ -a by grind) (show 0 ≤ p-q by grind)
        by_cases z : a=0
        · exact z
        · have := OrderedRing.mul_pos (show 0 < -a by grind) (show 0 < p-q by grind)
          grind
      · by_cases z : a=0
        · exact z
        · have := OrderedRing.mul_pos (show 0 < -a by grind) (show 0 < q-p by grind)
          grind
  have eb : b=0 := by grind
  rw [e,eb]
  grind
-- END_PROOF:scale

theorem separate (x a b e : R) (hab : 2*e < a-b)
    (ha : -e ≤ x-a) (hb : x-b ≤ e) : False := by
-- BEGIN_PROOF:separate
  grind
-- END_PROOF:separate

-- If m is a lower slope and b bounds the contrast error, b<m*t suffices.
theorem resolve (d b m t : R) (hm : 0 ≤ m)
    (h : m*d ≤ b) (gap : b < m*t) : d < t := by
-- BEGIN_PROOF:resolve
  by_cases z : d < t
  · exact z
  · have := OrderedRing.mul_le_mul_of_nonneg_left (show t ≤ d by grind) hm
    grind
-- END_PROOF:resolve

theorem shared (x y e c : R) (h : -c ≤ e ∧ e ≤ c) (hs : 0 ≤ x+y) :
    -((x+y)*c) ≤ x*e+y*e ∧ x*e+y*e ≤ (x+y)*c := by
-- BEGIN_PROOF:shared
  have := OrderedRing.mul_le_mul_of_nonneg_left h.1 hs
  have := OrderedRing.mul_le_mul_of_nonneg_left h.2 hs
  grind
-- END_PROOF:shared

theorem jitter (x y u v c : R) (h : -c ≤ u ∧ u ≤ c)
    (k : -c ≤ v ∧ v ≤ c) (hx : 0 ≤ x) (hy : y ≤ 0) :
    -((x-y)*c) ≤ x*u+y*v ∧ x*u+y*v ≤ (x-y)*c := by
-- BEGIN_PROOF:jitter
  have a := OrderedRing.mul_le_mul_of_nonneg_left h.1 hx
  have b := OrderedRing.mul_le_mul_of_nonneg_left h.2 hx
  have d := OrderedRing.mul_le_mul_of_nonneg_left k.1 (show 0 ≤ -y by grind)
  have f := OrderedRing.mul_le_mul_of_nonneg_left k.2 (show 0 ≤ -y by grind)
  grind
-- END_PROOF:jitter

end PositionLaw
#print axioms PositionLaw.swap
#print axioms PositionLaw.slope
#print axioms PositionLaw.parity
#print axioms PositionLaw.erase
#print axioms PositionLaw.contrast
#print axioms PositionLaw.quadratic
#print axioms PositionLaw.scale
#print axioms PositionLaw.separate
#print axioms PositionLaw.resolve
#print axioms PositionLaw.shared
#print axioms PositionLaw.jitter
