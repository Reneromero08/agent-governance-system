/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B shared_port.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
-/
import Std
set_option autoImplicit false
namespace SharedPort

-- Each comparison reports whether the signs of the swapped ports agree.
theorem cancel (a b c : Bool) :
    ((a == c) == (b == c)) = (a == b) := by
-- BEGIN_PROOF:cancel
  cases a <;> cases b <;> cases c <;> rfl
-- END_PROOF:cancel

-- If the sender ignores the first comparison even though the final
-- comparison is identical, a single decoder cannot be correct on both.
theorem forget {M : Type} (send : Bool → M) (read : M → Bool → Bool)
    (same : send true = send false) :
    ¬ (read (send true) true = true ∧ read (send false) true = false) := by
-- BEGIN_PROOF:forget
  intro h
  have left := h.1
  rw [same] at left
  exact Bool.noConfusion (left.symm.trans h.2)
-- END_PROOF:forget

-- Bounds are established separately over all 158 D16 histories.
theorem six (m : Nat) (lo : 36 ≤ m) (hi : m ≤ 49) :
    2^5 < m ∧ m ≤ 2^6 := by
-- BEGIN_PROOF:six
  exact ⟨Nat.lt_of_lt_of_le (by decide : 2^5 < 36) lo,
         Nat.le_trans hi (by decide : 49 ≤ 2^6)⟩
-- END_PROOF:six

#print axioms cancel
#print axioms forget
#print axioms six
end SharedPort
