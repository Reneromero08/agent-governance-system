/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, seek a change invisible to incumbent searches and measure the value of an informative order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a two-draw finite identity model of partial search
-/
import Std
set_option autoImplicit false
namespace Switch

-- With equal likelihood in each source, both outcomes preserve prior odds.
theorem blind (a b c d : Nat) :
    (a*c)*b = (b*c)*a ∧ (a*(d-c))*b = (b*(d-c))*a := by
-- BEGIN_PROOF:blind
  constructor <;> simp only [Nat.mul_comm, Nat.mul_left_comm]
-- END_PROOF:blind

-- Equal source priors and eight equiprobable targets per source.
-- Probe 29, repeat after a hit, use 12 after a miss.
theorem expected :
    8*(3+8) + (3*3+8*8) + (5*7+0*4) = 196 ∧
    8*(5+7) + (5*5+7*7) + (3*7+1*4) = 195 := by
-- BEGIN_PROOF:expected
  decide
-- END_PROOF:expected

-- Compare three independently enumerated score lines with stay rate a/b.
theorem crossing (a b : Nat) (h : a ≤ b) :
    (196*a+156*(b-a) > 195*a+185*(b-a) ↔ 30*a > 29*b) ∧
    (195*a+185*(b-a) > 194*a+190*(b-a) ↔ 6*a > 5*b) := by
-- BEGIN_PROOF:crossing
  omega
-- END_PROOF:crossing

#print axioms blind
#print axioms expected
#print axioms crossing
end Switch
