/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
-/
import Std
set_option autoImplicit false
namespace HorizonRule

theorem threshold (t b : Nat) (nonempty : 0 < t+b) :
    8*t / (t+b) ≤ 3 ↔ t < b := by
-- BEGIN_PROOF:threshold
  have h : 8*t / (t+b) < 4 ↔ 8*t < 4*(t+b) := Nat.div_lt_iff_lt_mul nonempty
  omega
-- END_PROOF:threshold

-- When one truth is mandatory for every possible reply, an extra
-- strategy choice buys the union only if it always picks a winner.
def pick (t b : Nat) (l r : Prop) : Prop := if t < b then l else r

theorem gap (t b : Nat) (l r : Prop) :
    ((l ∨ r) ∧ ¬ pick t b l r) ↔
    (t < b ∧ r ∧ ¬ l) ∨ (b ≤ t ∧ l ∧ ¬ r) := by
-- BEGIN_PROOF:gap
  unfold pick
  split <;> grind
-- END_PROOF:gap

-- Different worlds may be mistaken for one another. A genuine
-- guarantee requires success under both possible next observations.
theorem both {W : Type} (target left right works : W → Prop)
    (cover : ∀ w, target w → left w ∨ right w) :
    (∀ w, target w → works w) ↔
    (∀ w, target w → left w → works w) ∧ (∀ w, target w → right w → works w) := by
-- BEGIN_PROOF:both
  constructor
  · intro h
    exact ⟨fun w ht _ => h w ht, fun w ht _ => h w ht⟩
  · rintro ⟨a,b⟩ w h
    exact (cover w h).elim (a w h) (b w h)
-- END_PROOF:both

-- Twice the legal suffix count avoids division by two.
def mass (a b c k : Nat) : Nat := a*(k*k+k+2)+2*b*(k+1)+2*c

theorem suffix (a x b y c z k : Nat) :
    mass (a+x) (b+y) (c+z) (k+1) =
      mass a (b+x) (c+y) k + mass x (y+a) (z+b) k := by
-- BEGIN_PROOF:suffix
  unfold mass
  grind
-- END_PROOF:suffix

#print axioms threshold
#print axioms gap
#print axioms both
#print axioms suffix
end HorizonRule
