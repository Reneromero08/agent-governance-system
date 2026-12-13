/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
-/
import Std
set_option autoImplicit false
namespace Width

theorem twoActive (r a b : Nat) (ha : a < r) (hb : b < r) :
    a + b < 2*r - 1 := by
-- BEGIN_PROOF:twoActive
  omega
-- END_PROOF:twoActive

theorem singleActive (r free blocked depth : Nat) (big : 3 ≤ r)
    (counts : free + blocked = r)
    (rows : depth ≤ free) (cols : depth ≤ blocked) :
    r + depth < 2*r - 1 := by
-- BEGIN_PROOF:singleActive
  omega
-- END_PROOF:singleActive

theorem oneBill (n classes pairs : Nat) (even : n = 2*classes)
    (matched : n = 3*pairs + 1) (size : n ≥ 16) :
    pairs + 1 < classes := by
-- BEGIN_PROOF:oneBill
  omega
-- END_PROOF:oneBill

theorem noSecondSeparation {S Obs Ans : Type}
    (first : S → Obs) (next : Obs → S → Obs) (goal : S → Ans)
    (q : Obs) (collision : ∃ a b, first a = q ∧ first b = q ∧
      next q a = next q b ∧ goal a ≠ goal b)
    (observer : Obs → Obs → Ans) :
    ∃ s, observer (first s) (next (first s) s) ≠ goal s := by
-- BEGIN_PROOF:noSecondSeparation
  obtain ⟨a,b,h,k,v,ne⟩ := collision
  by_cases ok : observer q (next q a) = goal a
  · refine ⟨b,?_⟩
    rw [k, ← v, ok]
    exact ne
  · refine ⟨a,?_⟩
    rw [h]
    exact ok
-- END_PROOF:noSecondSeparation

#print axioms twoActive
#print axioms singleActive
#print axioms oneBill
#print axioms noSecondSeparation
end Width
