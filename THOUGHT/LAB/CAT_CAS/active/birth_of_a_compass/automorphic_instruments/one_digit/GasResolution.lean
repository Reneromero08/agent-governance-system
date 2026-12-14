/- Arithmetic underlying a minimax resolution threshold for one free Euler coefficient.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolution224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 compare gas precision with the metric on the hidden coordinate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational inequalities after the analytic reduction
OFF-FRAME: estimates a free coefficient with every other factor held fixed
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace GasResolution
set_option maxHeartbeats 1500000

def D (x u : Rat) := 1 - x*u + u*u

theorem identity (a b u v : Rat) :
    D a u * D b v - D b u * D a v = (b-a)*(u-v)*(1-u*v) := by
-- BEGIN_PROOF:identity
  unfold D
  grind
-- END_PROOF:identity

-- On the boundary put t = 1 + cos(angle). Relative to the
-- antipodal numerator, its square is (1-t/2)(1-c*t).
-- The denominator square is b - d*t + r*t*t, with d <= b/2.
theorem angular (t c b d r : Rat)
    (ht : 0 ≤ t) (ht' : t ≤ 2) (hc : 0 ≤ c) (hb : 0 < b)
    (hd : 2*d ≤ b) (hr : 0 ≤ r) :
    (2-t)*(1-c*t)*b ≤ 2*(b-d*t+r*t*t) := by
-- BEGIN_PROOF:angular
  have h := Rat.mul_nonneg (show 0 ≤ 2-t by grind)
    (Rat.mul_nonneg hc (Rat.mul_nonneg ht (show 0 ≤ b by grind)))
  have g := Rat.mul_nonneg (show 0 ≤ b-2*d by grind) ht
  have k := Rat.mul_nonneg hr (Rat.mul_nonneg ht ht)
  grind
-- END_PROOF:angular

-- At the opposite phase the two values, after removing a common
-- nonzero scale, are positive. Cross multiply their sum and difference.
theorem cross (a b w : Rat) :
    (1-a*w)*(1+b*w) - (1-b*w)*(1+a*w) = 2*(b-a)*w ∧
    (1-a*w)*(1+b*w) + (1-b*w)*(1+a*w) = 2*(1-a*b*w*w) := by
-- BEGIN_PROOF:cross
  grind
-- END_PROOF:cross

-- For a fixed gap 2*h the symmetric pair has least contrast.
theorem least (a b h w : Rat) (gap : b-a = 2*h) :
    1-a*b*w*w ≤ 1+h*h*w*w := by
-- BEGIN_PROOF:least
  have sq : 0 ≤ ((a+h)*w)*((a+h)*w) := by
    by_cases k : 0 ≤ (a+h)*w
    · exact Rat.mul_nonneg k k
    · have hn : 0 ≤ -((a+h)*w) := by grind
      have := Rat.mul_nonneg hn hn
      grind
  have v := congrArg (fun z : Rat => a*z*w*w) gap
  grind
-- END_PROOF:least

-- For 0 <= x < y < 1 the score 2*x/(1+x*x) is increasing.
theorem monotone (x y : Rat) (h : x < y) (h' : x*y < 1) :
    2*x*(1+y*y) < 2*y*(1+x*x) := by
-- BEGIN_PROOF:monotone
  have := Rat.mul_pos (show 0 < y-x by grind) (show 0 < 1-x*y by grind)
  grind
-- END_PROOF:monotone

-- If both positive magnitudes agree with one observation of
-- magnitude z within relative error t, their contrast is below t.
theorem common (a b z t : Rat) (ht : 0 < t) (ht' : t < 1)
    (ha : a < (1+t)*z) (hb : (1-t)*z < b) : a-b < t*(a+b) := by
-- BEGIN_PROOF:common
  have x := Rat.mul_pos (show 0 < 1-t by grind) (show 0 < (1+t)*z-a by grind)
  have y := Rat.mul_pos (show 0 < 1+t by grind) (show 0 < b-(1-t)*z by grind)
  grind
-- END_PROOF:common

theorem ambiguous (a b e x : Rat) (gap : 2*e < b-a) :
    x-a > e ∨ b-x > e := by
-- BEGIN_PROOF:ambiguous
  grind
-- END_PROOF:ambiguous

-- If one fit exists and any other prediction changes by a fraction
-- d of that fit, a widening t+(1+t)*k with k >= d cannot separate them.
theorem widen (t d k u f r : Rat) (hf : f < t) (hu : u ≤ 1+t) (hp : 0 ≤ u)
    (hd : d ≤ k) (hk : 0 ≤ k) (hr : r ≤ f+u*d) : r < t+(1+t)*k := by
-- BEGIN_PROOF:widen
  have h := Rat.mul_nonneg hp (show 0 ≤ k-d by grind)
  have g := Rat.mul_nonneg hk (show 0 ≤ 1+t-u by grind)
  grind
-- END_PROOF:widen

end GasResolution
#print axioms GasResolution.identity
#print axioms GasResolution.angular
#print axioms GasResolution.cross
#print axioms GasResolution.least
#print axioms GasResolution.monotone
#print axioms GasResolution.common
#print axioms GasResolution.ambiguous
#print axioms GasResolution.widen
