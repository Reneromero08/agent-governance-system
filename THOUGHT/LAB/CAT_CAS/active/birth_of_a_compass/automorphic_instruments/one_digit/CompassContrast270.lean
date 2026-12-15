/- Integer consequences of verified margins, with common gain removed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassContrast270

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

theorem neutral (a b gain : Int) :
    (a + gain) - (b + gain) = a - b := by
  omega

theorem stableSide (a b gain left right per threshold : Int)
    (e : -per ≤ left - (a + gain) ∧ left - (a + gain) ≤ per)
    (f : -per ≤ right - (b + gain) ∧ right - (b + gain) ≤ per)
    (sep : a - b + (per + per) < threshold ∨ threshold + (per + per) < a - b) :
    (threshold < left - right ↔ threshold < a - b) ∧
    (left - right < threshold ↔ a - b < threshold) := by
  omega

theorem window (spectral offset distance : Nat)
    (covered : distance ≤ spectral + offset) (inside : spectral + offset < 100000000000) :
    distance < 100000000000 := by
  omega

theorem incompatible (allowance norm : Nat)
    (sep : allowance < norm + norm) (orthogonal : norm + norm ≤ allowance) : False := by
  omega

end CompassContrast270
#print axioms CompassContrast270.doubleFee
#print axioms CompassContrast270.strictFee
#print axioms CompassContrast270.neutral
#print axioms CompassContrast270.stableSide
#print axioms CompassContrast270.window
#print axioms CompassContrast270.incompatible
