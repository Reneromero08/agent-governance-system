/- The same offset can be arbitrary. Its uncertainty cancels in a difference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassContrast269

theorem doubleFee (per both : Nat) (eq : both = per + per)
    (left right : Nat) (h : left ≤ per) (k : right ≤ per) :
    left + right ≤ both := by
-- BEGIN_PROOF:doubleFee
  omega
-- END_PROOF:doubleFee

theorem strictFee (both guard : Nat) (eq : guard = both + 1)
    (gap : Nat) (h : guard ≤ gap) : both < gap := by
-- BEGIN_PROOF:strictFee
  omega
-- END_PROOF:strictFee

theorem oneSite (observed prediction : Int) :
    ∃ gain : Int, observed = gain + prediction := by
  exact ⟨observed - prediction, by omega⟩

theorem neutral (a b gain : Int) :
    (a + gain) - (b + gain) = a - b := by
  omega

theorem incompatible (a b gain left right per lo hi bottom top : Int)
    (observed : bottom ≤ left - right ∧ left - right ≤ top)
    (model : lo ≤ a - b ∧ a - b ≤ hi)
    (e : -per ≤ left - (a + gain) ∧ left - (a + gain) ≤ per)
    (f : -per ≤ right - (b + gain) ∧ right - (b + gain) ≤ per)
    (separated : top + (per + per) < lo ∨ hi + (per + per) < bottom) : False := by
  omega

theorem allExcluded {T : Type} (member : T → Prop) (pair : T → Prop)
    (necessary : ∀ t, member t → pair t)
    (ruledOut : ∀ t, ¬pair t) : ¬ ∃ t, member t := by
  rintro ⟨t, h⟩
  exact ruledOut t (necessary t h)

end CompassContrast269
#print axioms CompassContrast269.doubleFee
#print axioms CompassContrast269.strictFee
#print axioms CompassContrast269.oneSite
#print axioms CompassContrast269.neutral
#print axioms CompassContrast269.incompatible
#print axioms CompassContrast269.allExcluded
