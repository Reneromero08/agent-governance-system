/-
FRAME: readout
OFF-FRAME: sign measurements with a bounded analog input
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error vernier_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a recursive experiment generator from rejected controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact normalized signals in software, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Vernier

-- Endpoint numerators of the issued integer comparison.
theorem endpoints (a b c d m n : Int) :
    (m*b+n*d)*c - (m*a+n*c)*d = m*(b*c-a*d) ∧
    (m*a+n*c)*b - (m*b+n*d)*a = n*(b*c-a*d) := by
-- BEGIN_PROOF:endpoints
  constructor <;> grind
-- END_PROOF:endpoints

-- Decompose any raw command using the two earlier signed comparisons.
theorem inverse (a b c d u v : Int) :
    (u*c-v*d)*b + (v*b-u*a)*d = (b*c-a*d)*u ∧
    (u*c-v*d)*a + (v*b-u*a)*c = (b*c-a*d)*v := by
-- BEGIN_PROOF:inverse
  constructor <;> grind
-- END_PROOF:inverse

-- Signed area is multiplied when changing bases.
theorem change (a b c d m n r s : Int) :
    (m*b+n*d)*(r*a+s*c) - (m*a+n*c)*(r*b+s*d) =
    (b*c-a*d)*(m*s-n*r) := by
-- BEGIN_PROOF:change
  grind
-- END_PROOF:change

-- On every determinant-one cone the two candidate rules agree.
theorem blind (a b c d m g : Int) (unit : b*c-a*d = 1) :
    (m*(b*c-a*d) ≤ g*(c+d)) ↔ (m ≤ g*(c+d)) := by
-- BEGIN_PROOF:blind
  rw [unit, Int.mul_one]
-- END_PROOF:blind

-- On the coarsening (1,3),(2,3), the command with m=2 fails.
theorem sparse :
    let a : Int := 1
    let b : Int := 3
    let c : Int := 2
    let d : Int := 3
    2 ≤ c+d ∧ ¬ (2*(b*c-a*d) ≤ c+d) := by
-- BEGIN_PROOF:sparse
  decide
-- END_PROOF:sparse
end Vernier
#print axioms Vernier.endpoints
#print axioms Vernier.inverse
#print axioms Vernier.change
#print axioms Vernier.blind
#print axioms Vernier.sparse
