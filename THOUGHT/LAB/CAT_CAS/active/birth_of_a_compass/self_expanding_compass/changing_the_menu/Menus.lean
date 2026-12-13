/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace Rewire

def winner (swap anchor : Bool) := xor swap anchor
def infer (observed anchor : Bool) := xor observed anchor

theorem decode (s a : Bool) : infer (winner s a) a = s := by
-- BEGIN_PROOF:decode
  cases s <;> cases a <;> rfl
-- END_PROOF:decode

theorem inverted (s a : Bool) : infer (winner s a) (!a) = !s := by
-- BEGIN_PROOF:inverted
  cases s <;> cases a <;> rfl
-- END_PROOF:inverted

theorem duplicate {X : Type} (f : X → Bool) (x y : X) :
    f x = f y ↔ (f x, f x) = (f y, f y) := by
-- BEGIN_PROOF:duplicate
  constructor
  · intro e
    rw [e]
  · exact fun e => congrArg Prod.fst e
-- END_PROOF:duplicate

def select (x y z : Bool) := if x then z else y

theorem branch (x y : Bool) : select x x y = (x && y) := by
-- BEGIN_PROOF:branch
  cases x <;> rfl
-- END_PROOF:branch

def affine (a b c x y : Bool) := xor (xor (a && x) (b && y)) c

theorem strict (a b c : Bool) : ¬ (∀ x y, affine a b c x y = select x x y) := by
-- BEGIN_PROOF:strict
  intro h
  have p := h false false
  have q := h false true
  have r := h true false
  have t := h true true
  cases a <;> cases b <;> cases c <;> contradiction
-- END_PROOF:strict

#print axioms decode
#print axioms inverted
#print axioms duplicate
#print axioms branch
#print axioms strict
end Rewire
