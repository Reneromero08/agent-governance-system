/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B frontier.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
-/
import Std
set_option autoImplicit false
namespace Capacity

-- Count mutually exclusive successes by first-hit purchase. A batch
-- with j unspent purchases has six rotations and j confirmation slots.
def wins (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | j+1 => wins f j + f j

def capacity : Nat → Nat
  | 0 => 0
  | j+1 => capacity j + min 6 j

theorem envelope (f : Nat → Nat) (n : Nat)
    (rotations : ∀ j, f j ≤ 6) (confirmations : ∀ j, f j ≤ j) :
    wins f n ≤ capacity n := by
-- BEGIN_PROOF:envelope
  induction n with
  | zero => exact Nat.le_refl 0
  | succ j ih =>
    have h := rotations j
    have g := confirmations j
    rw [wins, capacity]
    omega
-- END_PROOF:envelope

theorem twenty (f : Nat → Nat) (rotations : ∀ j, f j ≤ 6)
    (confirmations : ∀ j, f j ≤ j) : wins f 20 ≤ 99 := by
-- BEGIN_PROOF:twenty
  exact envelope f 20 rotations confirmations
-- END_PROOF:twenty

#print axioms envelope
#print axioms twenty
end Capacity
