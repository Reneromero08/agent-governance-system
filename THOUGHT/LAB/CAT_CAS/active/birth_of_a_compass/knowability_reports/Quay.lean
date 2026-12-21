/-
FRAME: readout
OFF-FRAME: reconstructing an unknown linear response before irreversible interference
CARRIER: catalytic_tape
REPRO: python3 -B audit_quay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving future experimental access from paid responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact rational software instrument, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Quay

-- A correct next launch must work in every still possible frame.
theorem common {V : Type} (allowed : Bool → V → Prop)
    (choose : List Int → V) (receipt : Bool → List Int)
    (same : receipt false = receipt true)
    (safe : ∀ s, allowed s (choose (receipt s))) :
    allowed false (choose (receipt false)) ∧ allowed true (choose (receipt false)) := by
-- BEGIN_PROOF:common
  exact ⟨safe false, by rw [same]; exact safe true⟩
-- END_PROOF:common

-- Shifting two individual constraints in opposite directions preserves
-- their sum on every meter argument, including after arbitrary additions.
theorem cancellation (a b z rest : Int) :
    a + z + (b - z) + rest = a + b + rest := by
-- BEGIN_PROOF:cancellation
  omega
-- END_PROOF:cancellation

-- In the bad branch the two frames require v to annihilate
-- e0,e1 and e0+e3,e1-e3 at the same time.
theorem onlyThird (x y w : Int) :
    (x = 0 ∧ y = 0 ∧ x+w = 0 ∧ y-w = 0) ↔
    (x = 0 ∧ y = 0 ∧ w = 0) := by
-- BEGIN_PROOF:onlyThird
  omega
-- END_PROOF:onlyThird

theorem exhausted (x y z w t : Int) (nonzero : t ≠ 0)
    (both : x = 0 ∧ y = 0 ∧ x+w = 0 ∧ y-w = 0)
    (last : t*z = 0) : x = 0 ∧ y = 0 ∧ z = 0 ∧ w = 0 := by
-- BEGIN_PROOF:exhausted
  have h := (Int.mul_eq_zero.mp last).resolve_left nonzero
  omega
-- END_PROOF:exhausted

-- In the good branch the extra scalar reading is the shear s.
theorem complete (s : Int) :
    -s + s * 1 = 0 ∧ s - s * 1 = 0 ∧ (1 : Int) ≠ 0 := by
-- BEGIN_PROOF:complete
  omega
-- END_PROOF:complete

end Quay
#print axioms Quay.common
#print axioms Quay.cancellation
#print axioms Quay.onlyThird
#print axioms Quay.exhausted
#print axioms Quay.complete
