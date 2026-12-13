/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace SignFunctions

-- A constructed observation may expose a new split to the policy,
-- yet it cannot distinguish rows invisible to all its arguments.
theorem limit {S : Type} (f : Bool → Bool → Bool → Bool)
    (a b c : S → Bool) (x y : S)
    (ha : a x = a y) (hb : b x = b y) (hc : c x = c y) :
    f (a x) (b x) (c x) = f (a y) (b y) (c y) := by
-- BEGIN_PROOF:limit
  rw [ha,hb,hc]
-- END_PROOF:limit

theorem complement (a b : Bool) : ((!a) = (!b)) ↔ a = b := by
-- BEGIN_PROOF:complement
  cases a <;> cases b <;> decide
-- END_PROOF:complement

-- A four-corner rectangle gives a certificate excluding affine
-- combinations of binary signs. Each linear term occurs twice.
def delta (f : Bool → Bool → Bool) : Bool :=
  xor (xor (f false false) (f false true)) (xor (f true false) (f true true))

theorem affine (a b c : Bool) :
    delta (fun x y => xor c (xor (a && x) (b && y))) = false := by
-- BEGIN_PROOF:affine
  cases a <;> cases b <;> cases c <;> decide
-- END_PROOF:affine

theorem obstruction (f : Bool → Bool → Bool) (proof : delta f = true) :
    ¬ ∃ a b c, f = (fun x y => xor c (xor (a && x) (b && y))) := by
-- BEGIN_PROOF:obstruction
  rintro ⟨a,b,c,h⟩
  rw [h,affine] at proof
  contradiction
-- END_PROOF:obstruction

#print axioms limit
#print axioms complement
#print axioms affine
#print axioms obstruction
end SignFunctions
