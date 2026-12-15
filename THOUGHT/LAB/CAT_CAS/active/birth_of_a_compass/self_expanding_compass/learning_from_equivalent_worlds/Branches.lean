/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
-/
import Std
set_option autoImplicit false
namespace Branches67

-- d and p are predictions relative to the original anchor. y was read.
-- With the other anchor the reading is -y and the predictions -d and p-d.
def sub (u v : Int) := (u - v) % 4
def shifted (p y d : Int) := (p + y - d) % 4

theorem match_preserved (d y : Int) :
    sub 0 d = sub 0 y ↔ d % 4 = y % 4 := by
-- BEGIN_PROOF:match
  unfold sub
  omega
-- END_PROOF:match

theorem clean (p d y : Int) (h : d % 4 = y % 4) :
    sub p d = sub p y := by
-- BEGIN_PROOF:clean
  unfold sub
  omega
-- END_PROOF:clean

-- The two spent explanations exchange roles under a common translation.
theorem spent (p d y : Int) :
    (sub p d, shifted (sub p d) (sub 0 y) (sub 0 d)) =
    (sub (shifted p y d) y, sub p y) := by
-- BEGIN_PROOF:spent
  unfold sub shifted
  apply Prod.ext <;> simp only <;> omega
-- END_PROOF:spent

-- For a fixed future reply, x counts simultaneous clean matches.
-- Both margins include these rows. Remove them once from each margin.
theorem demand (m x s₁ s₂ r : Nat) (ha : x ≤ s₁) (hb : x ≤ s₂) :
    m + 3 * r * x + ((s₁ - x) + (s₂ - x)) =
    m + 3 * r * x + (s₁ + s₂ - 2 * x) := by
-- BEGIN_PROOF:demand
  omega
-- END_PROOF:demand

#print axioms match_preserved
#print axioms clean
#print axioms spent
#print axioms demand
end Branches67
