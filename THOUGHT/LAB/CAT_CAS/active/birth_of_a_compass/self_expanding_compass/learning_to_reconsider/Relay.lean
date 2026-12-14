/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
-/
import Std
set_option autoImplicit false

namespace Relay

-- A clean subprogram has the same action as one link on its endpoints.
abbrev Three := Bool × Bool × Bool

def left (t : Three) : Three := (t.1, xor t.1 t.2.1, t.2.2)
def right (t : Three) : Three := (t.1, t.2.1, xor t.2.1 t.2.2)
def jump (t : Three) : Three := (t.1, t.2.1, xor t.1 t.2.2)

theorem forward (x r y : Bool) :
    right (left (right (left (x,r,y)))) = jump (x,r,y) := by
-- BEGIN_PROOF:forward
  cases x <;> cases r <;> cases y <;> decide
-- END_PROOF:forward

theorem backward (x r y : Bool) :
    left (right (left (right (x,r,y)))) = jump (x,r,y) := by
-- BEGIN_PROOF:backward
  cases x <;> cases r <;> cases y <;> decide
-- END_PROOF:backward

theorem reset (x r y : Bool) : jump (jump (x,r,y)) = (x,r,y) := by
-- BEGIN_PROOF:reset
  cases x <;> cases r <;> cases y <;> decide
-- END_PROOF:reset

theorem alias (x y : Bool) : xor x y ≠ xor (!x) y := by
-- BEGIN_PROOF:alias
  cases x <;> cases y <;> decide
-- END_PROOF:alias

-- An observer choosing later queries from earlier replies still cannot
-- separate a pair if every available query gives the same answer.
def history {A : Type} (ask : List Bool → A → Bool) (a : A) : Nat → List Bool
  | 0 => []
  | n+1 => let h := history ask a n
           ask h a :: h

theorem sealedPair {A : Type} (ask : List Bool → A → Bool) (a b : A)
    (eq : ∀ h, ask h a = ask h b) (n : Nat) :
    history ask a n = history ask b n := by
-- BEGIN_PROOF:sealedPair
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [history, ih, eq]
-- END_PROOF:sealedPair

#print axioms forward
#print axioms backward
#print axioms reset
#print axioms alias
#print axioms sealedPair
end Relay
