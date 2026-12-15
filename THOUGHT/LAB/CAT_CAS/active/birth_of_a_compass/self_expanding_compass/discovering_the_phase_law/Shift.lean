/-
FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Shift71

-- An invariant of an extra common offset on two observed readings.
theorem common_origin (q x y d : Int) :
    ((x+d)-(y+d))%q = (x-y)%q := by
-- BEGIN_PROOF:common_origin
  have h : (x+d)-(y+d) = x-y := by omega
  rw [h]
-- END_PROOF:common_origin

-- Before reducing to symbols, compare two worlds whose original
-- measurements t+d are equal. A is input drift, B is output drift.
def response (k a b t d : Int) : Int := k*(t+a*d)+b*d

theorem aligned_gap (k a b t d s : Int) :
    response k a b (t+s) (d-s) - response k a b t d =
      (k*(1-a)-b)*s := by
-- BEGIN_PROOF:aligned_gap
  unfold response
  simp only [Int.mul_add, Int.mul_sub, Int.sub_mul, Int.mul_one,
    Int.mul_assoc]
  omega
-- END_PROOF:aligned_gap

theorem original (q k t d s : Int) :
    (response k 0 1 (t+s) (d-s) - response k 0 1 t d)%q = ((k-1)*s)%q := by
-- BEGIN_PROOF:original
  rw [aligned_gap]
  simp
-- END_PROOF:original

-- A collapse independent of any choice of deterministic f.
theorem indistinguishable {I O R : Type}
    (x y : I) (p r : O → R) (f : I → O)
    (input : x=y) (output : ∀ z, p z=r z) : p (f x)=r (f y) := by
-- BEGIN_PROOF:indistinguishable
  rw [input, output]
-- END_PROOF:indistinguishable

-- The ranking prior constrains what "discovery" means. On four
-- symbols, a uniform nonzero increment and just one required split
-- at offset two already force the step.
theorem forced (f : Int → Int) (step : Int)
    (stable : ∀ x, (f (x+1)-f x)%4=step)
    (informative : (f 1-f 0)%4 ≠ 0)
    (separates : (f 2-f 0-2)%4 ≠ 0) : step=2 := by
-- BEGIN_PROOF:forced
  have zero := stable 0
  have one := stable 1
  simp at zero one
  omega
-- END_PROOF:forced

theorem aliases (t : Int) : (2*t)%4 = ((-2)*t)%4 := by
-- BEGIN_PROOF:aliases
  omega
-- END_PROOF:aliases

theorem six : ((-2-1)*2 : Int)%6=0 ∧ ((2-1)*2 : Int)%6 ≠ 0 := by
-- BEGIN_PROOF:six
  decide
-- END_PROOF:six

#print axioms common_origin
#print axioms aligned_gap
#print axioms original
#print axioms indistinguishable
#print axioms forced
#print axioms aliases
#print axioms six
end Shift71
