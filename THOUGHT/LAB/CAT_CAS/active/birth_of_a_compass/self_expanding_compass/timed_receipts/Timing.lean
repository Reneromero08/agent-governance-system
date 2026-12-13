/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
-/
import Std
set_option autoImplicit false
namespace Timing

theorem oneSpecial {S D C : Type} (remaining : S → D) (observe : S → Bool)
    (need : S → C) (a b c : S)
    (h : remaining a = remaining b) (k : remaining b = remaining c)
    (ab : need a ≠ need b) (bc : need b ≠ need c) (ac : need a ≠ need c)
    (reader : D → Bool → C) :
    ¬ (∀ x, reader (remaining x) (observe x) = need x) := by
-- BEGIN_PROOF:oneSpecial
  intro all
  have different : ∀ x y, remaining x = remaining y → need x ≠ need y →
      observe x ≠ observe y := by
    intro x y same ne bit
    apply ne
    rw [← all x, ← all y, same, bit]
  have f := different a b h ab
  have g := different b c k bc
  have l := different a c (h.trans k) ac
  cases u : observe a <;> cases v : observe b <;> cases w : observe c <;>
    simp [u,v,w] at f g l
-- END_PROOF:oneSpecial

theorem purchases (p q r s : Nat) (same : p+q = r+s) (bit : Nat → Bool)
    (dist : bit p ≠ bit r) : q ≠ s := by
-- BEGIN_PROOF:purchases
  intro eq
  apply dist
  exact congrArg bit (Nat.add_right_cancel (same.trans (congrArg (Nat.add r) eq.symm)))
-- END_PROOF:purchases

#print axioms oneSpecial
#print axioms purchases
end Timing
