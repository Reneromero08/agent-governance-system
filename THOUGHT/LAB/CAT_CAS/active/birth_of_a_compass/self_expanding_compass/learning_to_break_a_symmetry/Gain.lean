/-
FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Gain70

-- The difference of two responses before drift is t. A reference sees
-- the same difference. Compare a k-th power at the same relative drift s.
def visible (k t s : Int) : Prop := (k*t-s)%4 ≠ 0

theorem doubled (t s : Int) (alias : (t-s)%4=0) (shift : s%4 ≠ 0) :
    visible 2 t s := by
-- BEGIN_PROOF:doubled
  unfold visible
  omega
-- END_PROOF:doubled

theorem conjugated (t s : Int) (alias : (t-s)%4=0) :
    visible 3 t s ↔ s%2=1 := by
-- BEGIN_PROOF:conjugated
  unfold visible
  omega
-- END_PROOF:conjugated

-- On the four possible exponents, only the even characters separate
-- *every* nonzero shift relative to the raw reference.
theorem universal (k : Int) (lo : 0 ≤ k) (hi : k < 4) :
    (∀ t s : Int, (t-s)%4=0 → s%4 ≠ 0 → visible k t s) ↔ k%2=0 := by
-- BEGIN_PROOF:universal
  constructor
  · intro h
    have bad := h 2 2 (by decide) (by decide)
    unfold visible at bad
    omega
  · intro even t s alias shift
    have either : k=0 ∨ k=2 := by omega
    rcases either with rfl|rfl
    · unfold visible
      simp only [Int.zero_mul]
      omega
    · exact doubled t s alias shift
-- END_PROOF:universal

#print axioms doubled
#print axioms conjugated
#print axioms universal
end Gain70
