/-
Why one pair can be sharp for both coordinates.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B corollary.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
LEAN_OVERRIDE: user_requested
-/
import Placement
set_option autoImplicit false
namespace Placement
variable {I : Type}

def intercept (s : I → Rat) (i j : I) (m : I → Rat) : Rat :=
  m i - s i * pair s i j m

def GuaranteesZ (sites : List I) (s w : I → Rat)
    (readout : (I → Rat) → Rat) (t : Rat) : Prop :=
  ∀ (m : I → Rat) (x z : Rat), Fits sites s w m x z →
    -t ≤ readout m - z ∧ readout m - z ≤ t

theorem simultaneous (sites : List I) (s w : I → Rat) (i j : I) (r : Rat)
    (hi : i ∈ sites) (hj : j ∈ sites) (gap : s i < s j) (positive : 0 ≤ s i)
    (active : w i + w j = r*(s j - s i))
    (bound : ∀ k ∈ sites, ∀ l ∈ sites, r*(s l - s k) ≤ w k + w l) :
    GuaranteesZ sites s w (intercept s i j) (w i + s i*r) ∧
      ∀ (readout : (I → Rat) → Rat) (t : Rat), GuaranteesZ sites s w readout t →
        w i + s i*r ≤ t := by
-- BEGIN_PROOF:simultaneous
  constructor
  · intro m x z valid
    obtain ⟨l, u⟩ := upper sites s w i j r hi hj gap (by grind) m x z valid
    obtain ⟨li, ui⟩ := valid i hi
    have hl := Rat.mul_le_mul_of_nonneg_left l positive
    have hu := Rat.mul_le_mul_of_nonneg_left u positive
    have err : intercept s i j m - z = (m i - (s i*x + z)) - s i*(pair s i j m - x) := by
      unfold intercept
      grind
    have neg : s i * (-r) = -(s i*r) := by grind
    grind
  · intro readout t ok
    obtain ⟨z, plus, minus⟩ := twins sites s w r (by intro h; simp [h] at hi) bound
    obtain ⟨li, ui⟩ := plus i hi
    obtain ⟨lj, uj⟩ := plus j hj
    have eq : r*(s j - s i) = s j*r - s i*r := by grind
    have tight : -z = w i + s i*r := by grind
    have hp := ok _ _ _ plus
    have hm := ok _ _ _ minus
    grind
-- END_PROOF:simultaneous
end Placement
#print axioms Placement.simultaneous
