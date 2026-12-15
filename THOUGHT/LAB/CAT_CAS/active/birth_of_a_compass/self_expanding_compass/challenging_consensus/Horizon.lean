/-
FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Horizon50

def law (f : Nat → Int) (d : Nat) (p : Int) : Prop :=
  ∀ t : Nat, f (t+d) = p * f t

theorem propagate (f : Nat → Int) (d : Nat) (p : Int)
    (h : law f d p) (t q : Nat) :
    f (t + q*d) = p^q * f t := by
-- BEGIN_PROOF:propagate
  induction q with
  | zero => simp
  | succ q ih =>
    rw [Nat.succ_mul, ← Nat.add_assoc, h, ih, Int.pow_succ, Int.mul_comm (p^q) p, Int.mul_assoc]
-- END_PROOF:propagate

theorem conflict (f : Nat → Int) (d : Nat) (p : Int)
    (t q : Nat) (x y : Int) (a : f t = x) (b : f (t+q*d) = y)
    (diff : y ≠ p^q * x) : ¬ law f d p := by
-- BEGIN_PROOF:conflict
  intro h
  apply diff
  rw [← b, ← a]
  exact propagate f d p h t q
-- END_PROOF:conflict

theorem doubled (f : Nat → Int) (d : Nat) (p : Int)
    (h : law f d p) (sgn : p = 1 ∨ p = -1) : law f (2*d) 1 := by
-- BEGIN_PROOF:doubled
  intro t
  rw [propagate f d p h t 2]
  cases sgn with
  | inl hp => simp [hp]
  | inr hp => simp [hp, Int.pow_succ]
-- END_PROOF:doubled

theorem consensus (f : Nat → Int) (d : Nat) (p : Int)
    (hd : 0 < d) (bound : d ≤ 56) (h : law f d p)
    (past : ∀ t, t < 112 → f t = 1) :
    ∀ t, f t = 1 := by
-- BEGIN_PROOF:consensus
  have phase := h 0
  rw [Nat.zero_add, past d (by omega), past 0 (by omega), Int.mul_one] at phase
  intro t
  induction t using Nat.strongRecOn with
  | ind t ih =>
    by_cases low : t < d
    · exact past t (by omega)
    · have step := h (t-d)
      rw [Nat.sub_add_cancel (by omega), ← phase, ih (t-d) (by omega), Int.mul_one] at step
      exact step
-- END_PROOF:consensus

def outsider (t : Nat) : Int := if t % 113 = 112 then -1 else 1

theorem escape : law outsider 113 1 ∧
    (∀ t, t < 112 → outsider t = 1) ∧ outsider 225 = -1 := by
-- BEGIN_PROOF:escape
  refine ⟨?_,?_,by decide⟩
  · intro t
    simp [outsider]
  · intro t ht
    simp [outsider, Nat.mod_eq_of_lt (show t < 113 by omega), show t ≠ 112 by omega]
-- END_PROOF:escape

end Horizon50
#print axioms Horizon50.propagate
#print axioms Horizon50.conflict
#print axioms Horizon50.doubled
#print axioms Horizon50.consensus
#print axioms Horizon50.escape
