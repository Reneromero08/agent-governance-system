/- Scalar identities for the fourth angular measurement.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace ReturnLaw
open Std Lean.Grind
set_option maxHeartbeats 1800000

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

def F (d p : R) := 3969 + 64*(d*d) + 256*(p*p) - 1040*(p*d)
def N (d p : R) := 520*p-64*d
def K (d p q : R) := 520*(3969-64*(d*d)-256*(p*q)) + 16384*(d*(p+q))

theorem box (x y u v : R) (hx : -u ≤ x ∧ x ≤ u) (hy : -v ≤ y ∧ y ≤ v) :
    -(u*v) ≤ x*y ∧ x*y ≤ u*v := by
-- BEGIN_PROOF:box
  have a := OrderedRing.mul_nonneg (show 0 ≤ u-x by grind) (show 0 ≤ v-y by grind)
  have b := OrderedRing.mul_nonneg (show 0 ≤ u+x by grind) (show 0 ≤ v+y by grind)
  have c := OrderedRing.mul_nonneg (show 0 ≤ u-x by grind) (show 0 ≤ v+y by grind)
  have e := OrderedRing.mul_nonneg (show 0 ≤ u+x by grind) (show 0 ≤ v-y by grind)
  grind
-- END_PROOF:box

theorem den (d p : R) (hd : -2 ≤ d ∧ d ≤ 2) (hp : -1 ≤ p ∧ p ≤ 1) :
    0 < F d p ∧ F d p ≤ 6561 := by
-- BEGIN_PROOF:den
  have a := box d d 2 2 hd hd
  have b := box p p 1 1 hp hp
  have c := box p d 1 2 hp hd
  unfold F
  grind
-- END_PROOF:den

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem factor (d p q : R) :
    N d q * F d p - N d p * F d q = (q-p)*K d p q := by
-- BEGIN_PROOF:factor
  unfold N F K
  grind
-- END_PROOF:factor

theorem slope (d p q : R) (hd : -2 ≤ d ∧ d ≤ 2)
    (hp : -1 ≤ p ∧ p ≤ 1) (hq : -1 ≤ q ∧ q ≤ 1) (h : p ≤ q) :
    (q-p)*(F d p * F d q) ≤ 25*(N d q * F d p - N d p * F d q) := by
-- BEGIN_PROOF:slope
  have u := den d p hd hp
  have v := den d q hd hq
  have ab := box (F d p) (F d q) 6561 6561 (by grind) (by grind)
  have g : 1732104 ≤ K d p q := by
    have a := box d d 2 2 hd hd
    have b := box p q 1 1 hp hq
    have c := box d (p+q) 2 2 hd (by grind)
    unfold K
    grind
  have a : F d p * F d q ≤ 25*K d p q := by grind
  have b := OrderedRing.mul_le_mul_of_nonneg_left a (show 0 ≤ q-p by grind)
  rw [factor]
  grind
-- END_PROOF:slope

-- c is the difference of fitted and true nuisance contrasts at the
-- interior height. It lies between zero and the change at the return,
-- which itself lies between zero and the observed noise difference.
theorem nested (u v b c z : R)
    (hu : -b ≤ u ∧ u ≤ b) (hv : -b ≤ v ∧ v ≤ b)
    (hz : (0 ≤ z ∧ z ≤ v-u) ∨ (v-u ≤ z ∧ z ≤ 0))
    (hc : (0 ≤ c ∧ c ≤ z) ∨ (z ≤ c ∧ c ≤ 0)) :
    -b ≤ u+c ∧ u+c ≤ b := by
-- BEGIN_PROOF:nested
  grind
-- END_PROOF:nested

-- A common offset across the three logs changes only the intercept.
theorem recenter (e a b h k : R) :
    (e-h)+(h-k) = e-k ∧ (a-k)-(b-k) = a-b := by
-- BEGIN_PROOF:recenter
  grind
-- END_PROOF:recenter

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem zeroReturn (d p q : R) :
    F d q - F d p = 16*(q-p)*(16*(p+q)-65*d) := by
-- BEGIN_PROOF:zeroReturn
  unfold F
  grind
-- END_PROOF:zeroReturn

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem eliminate (a b x y u v : R) :
    v*(a*x-b*u)-u*(a*y-b*v) = a*(x*v-y*u) := by
-- BEGIN_PROOF:eliminate
  grind
-- END_PROOF:eliminate

end ReturnLaw
#print axioms ReturnLaw.box
#print axioms ReturnLaw.den
#print axioms ReturnLaw.factor
#print axioms ReturnLaw.slope
#print axioms ReturnLaw.nested
#print axioms ReturnLaw.recenter
#print axioms ReturnLaw.zeroReturn
#print axioms ReturnLaw.eliminate
