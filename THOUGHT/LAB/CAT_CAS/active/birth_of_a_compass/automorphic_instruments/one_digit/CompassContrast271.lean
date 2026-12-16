/- What survives a quotient of two noisy log readings?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassContrast271

theorem doubleFee (per both : Nat) (eq : both = per + per)
    (left right : Nat) (h : left ≤ per) (k : right ≤ per) :
    left + right ≤ both := by
-- BEGIN_PROOF:doubleFee
  omega
-- END_PROOF:doubleFee

theorem pairFee (both width : Nat) (eq : width = both + both)
    (u v : Nat) (h : u ≤ both) (k : v ≤ both) : u+v ≤ width := by
-- BEGIN_PROOF:pairFee
  omega
-- END_PROOF:pairFee

theorem commonGain (a b g : Int) : (a+g)-(b+g)=a-b := by omega

-- Doubled log units allow exact half-tick offsets without division.
theorem commonObservation (a b z p : Int)
    (h : -(p+p) ≤ (a-b)-z ∧ (a-b)-z ≤ p+p) :
    ∃ g e f : Int, -(p+p) ≤ e ∧ e ≤ p+p ∧ -(p+p) ≤ f ∧ f ≤ p+p ∧
      (a+a)+g+e=z ∧ (b+b)+g+f= -z := by
  refine ⟨-a-b, z-(a-b), a-b-z, ?_⟩
  omega

theorem differentAnswer {X Y : Type} (answer : X → Y) (x : X)
    (u v : Y) (different : u ≠ v) : ¬(answer x = u ∧ answer x = v) := by
  intro h
  exact different (h.1.symm.trans h.2)

theorem separate (x a b per : Int) (gap : 4*per < b-a)
    (left : x ≤ a + 2*per) (right : b - 2*per ≤ x) : False := by
  omega

theorem forcedAnswer {X Y : Type} (answer : X → Y) (compatible : X → Prop)
    (agree : ∀ i j, compatible i → compatible j → answer i = answer j)
    (x : X) (hx : compatible x) :
    ∃ y, ∀ i, compatible i → answer i = y := by
  exact ⟨answer x, fun i hi => agree i x hi hx⟩

end CompassContrast271
#print axioms CompassContrast271.doubleFee
#print axioms CompassContrast271.pairFee
#print axioms CompassContrast271.commonGain
#print axioms CompassContrast271.commonObservation
#print axioms CompassContrast271.differentAnswer
#print axioms CompassContrast271.separate
#print axioms CompassContrast271.forcedAnswer
