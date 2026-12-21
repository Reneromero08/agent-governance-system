/-
FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Harbor

-- A feasible common continuation leading to opposed strict actions.
theorem separate {C : Type} (x y : C) (run : C → C) (buy : C → Bool)
    (l : buy (run x) = true) (r : buy (run y) = false) : x ≠ y := by
-- BEGIN_PROOF:separate
  intro e
  rw [e, r] at l
  contradiction
-- END_PROOF:separate

-- A saturated family of anchors restricts any new history to the
-- anchor indices outside its list of witnessed conflicts.
theorem exclude {C : Type} (anchor : Fin 9 → C)
    (full : ∀ x, ∃ i, anchor i = x) (allowed : Fin 9 → Prop) (x : C)
    (ban : ∀ i, ¬allowed i → anchor i ≠ x) :
    ∃ i, allowed i ∧ anchor i = x := by
-- BEGIN_PROOF:exclude
  obtain ⟨i, h⟩ := full x
  exact ⟨i, Classical.byContradiction fun bad => ban i bad h, h⟩
-- END_PROOF:exclude

def loop {C : Type} (one : C → C) (x : C) : Nat → C
  | 0 => x
  | n+1 => one (one (loop one x n))

-- The same memory after 2 and 32 must be sent into the two anchor codes.
-- The two routes then read 1,2,2 and 1,1 respectively.
theorem split {C : Type} (one two : C → C) (buy : C → Bool)
    (a b x y : C) (same : x = y) (entry : one x = a ∨ one x = b)
    (ab : one a = b) (ba : one b = a)
    (aa : two (two a) = a) (bb : two (two b) = b)
    (left : buy a = true) (right : buy b = false) (n : Nat) :
    buy (loop one (two (two (one x))) n) ≠ buy (loop one (one (one y)) n) := by
-- BEGIN_PROOF:split
  have cycle : ∀ k, loop one a k = a ∧ loop one b k = b := by
    intro k
    induction k with
    | zero => exact ⟨rfl,rfl⟩
    | succ k ih => simp [loop, ih.1, ih.2, ab, ba]
  subst y
  rcases entry with h | h
  · rw [h, aa, ab, (cycle n).1, (cycle n).2, left, right]
    decide
  · rw [h, bb, ba, (cycle n).1, (cycle n).2, left, right]
    decide
-- END_PROOF:split

-- Appending two unit sums allows three choices for a new singleton
-- and one for an empty bank. Either endpoint order multiplies by three.
theorem mass (p q : Nat) : p * 3 * 1 = 3 * p ∧ q * 1 * 3 = 3 * q := by
-- BEGIN_PROOF:mass
  omega
-- END_PROOF:mass

end Harbor
#print axioms Harbor.separate
#print axioms Harbor.exclude
#print axioms Harbor.split
#print axioms Harbor.mass
