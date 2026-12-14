/- A common transcript for a range of free coefficients.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh brackets224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound estimator error on the same readings in both directions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: pointwise perturbation of a normalized local Euler factor
OFF-FRAME: estimate a single free weight through its contribution at all sites
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace LogBracket
open Std Lean.Grind
set_option maxHeartbeats 1200000

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

structure Size (K R : Type) [CommRing K] [CommRing R] [LE R] where
  n : K -> R
  nonneg : forall a, 0 ≤ n a
  one : n 1 = 1
  zero : n 0 = 0
  prod : forall a b, n (a*b) = n a * n b
  plus : forall a b, n (a+b) ≤ n a + n b
  sub : forall a b, n (a-b) ≤ n a + n b

-- x is the local coefficient. Here the response is divided by
-- the response at x=0. w and z are the transformed local powers.
theorem perturb {K : Type} [Field K] (s : Size K R) (x w z : K)
    (h u r t : R) (hx : s.n x ≤ h) (hw : s.n w ≤ u) (hz : s.n z ≤ r)
    (ht : 0 < t) (fit : h*(u+r) < t*(1-h*r)) :
    1-x*z ≠ 0 ∧ s.n ((1-x*w)/(1-x*z)-1) < t := by
-- BEGIN_PROOF:perturb
  have h0 : 0 ≤ h := by have := s.nonneg x; grind
  have a := OrderedRing.mul_le_mul_of_nonneg_right hx (s.nonneg z)
  have b := OrderedRing.mul_le_mul_of_nonneg_left hz h0
  have c := s.plus (1-x*z) (x*z)
  rw [show 1-x*z+x*z=1 by grind,s.one,s.prod] at c
  have lo : 1-h*r ≤ s.n (1-x*z) := by grind
  have d := s.sub z w
  have e := OrderedRing.mul_le_mul_of_nonneg_right hx (s.nonneg (z-w))
  have g := OrderedRing.mul_le_mul_of_nonneg_left (show s.n (z-w) ≤ u+r by grind) h0
  have l := OrderedRing.mul_le_mul_of_nonneg_left lo (show 0 ≤ t by grind)
  have bound : s.n (x*(z-w)) < t*s.n (1-x*z) := by
    rw [s.prod]
    grind
  have ne : 1-x*z ≠ 0 := by
    intro eq
    rw [eq,s.zero] at bound
    have := s.nonneg (x*(z-w))
    grind
  refine ⟨ne,?_⟩
  let y := (1-x*w)/(1-x*z)-1
  have eq : y*(1-x*z)=x*(z-w) := by
    have u1 : (1-x*w)/(1-x*z)*(1-x*z)=1-x*w := Field.div_mul_cancel ne
    unfold y
    grind
  rw [← eq,s.prod] at bound
  by_cases contra : t ≤ s.n y
  · have := OrderedRing.mul_le_mul_of_nonneg_right contra (s.nonneg (1-x*z))
    grind
  · exact (show s.n y < t by grind)
-- END_PROOF:perturb

-- If the same transcript is compatible with +/-h then any estimate a
-- misses at least one by h, including estimates formed from all other outputs.
theorem endpoints (a h : R) : h ≤ a+h ∨ h ≤ h-a := by
-- BEGIN_PROOF:endpoints
  grind
-- END_PROOF:endpoints

end LogBracket
#print axioms LogBracket.perturb
#print axioms LogBracket.endpoints
