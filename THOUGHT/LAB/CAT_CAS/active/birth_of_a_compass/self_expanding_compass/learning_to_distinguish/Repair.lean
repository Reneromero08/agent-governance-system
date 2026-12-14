/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
-/
import Std

set_option autoImplicit false

namespace Reader38

variable {A : Type} (add : A → A → A) (z u : A)
  (empty : ∀ a, add z a = a)
  (comm : ∀ a b, add a b = add b a)
  (assoc : ∀ a b c, add (add a b) c = add a (add b c))
  (cancel : ∀ c a b, add a c = add b c → a = b)

include empty comm assoc cancel

-- The left interface satisfies H(a,b) + b = a + u.
theorem leftRepair (h : A → A → A)
    (wire : ∀ a b, add (h a b) b = add a u) (x y : A) :
    (h x (h z y)) = add x y := by
-- BEGIN_PROOF:leftRepair
  apply cancel (h z y)
  rw [wire, assoc, comm y (h z y), wire, empty]
-- END_PROOF:leftRepair

-- The right interface satisfies H(a,b) + a = b + u.
theorem rightRepair (h : A → A → A)
    (wire : ∀ a b, add (h a b) a = add b u) (x y : A) :
    (h (h x z) y) = add x y := by
-- BEGIN_PROOF:rightRepair
  rw [comm x y]
  apply cancel (h x z)
  rw [wire, assoc, comm x (h x z), wire, empty]
-- END_PROOF:rightRepair

end Reader38

#print axioms Reader38.leftRepair
#print axioms Reader38.rightRepair
