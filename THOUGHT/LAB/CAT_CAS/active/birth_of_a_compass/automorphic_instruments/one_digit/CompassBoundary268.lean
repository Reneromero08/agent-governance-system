/- Bound the effect of a tail and distinguish an empty family from a decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassBoundary268

theorem charge (cost allowance : Nat) (eq : allowance = cost + 1)
    (rest tail : Nat) (r : rest ≤ cost) (t : tail ≤ 1) :
    rest + tail ≤ allowance := by
-- BEGIN_PROOF:charge
  omega
-- END_PROOF:charge

theorem floor (allowance required : Nat) (eq : required = allowance + 1)
    (credit : Nat) (g : required ≤ credit) : allowance < credit := by
-- BEGIN_PROOF:floor
  omega
-- END_PROOF:floor

theorem excludes (pos rest tail credit cost : Int)
    (p : credit ≤ pos) (r : -cost ≤ rest) (t : -1 ≤ tail)
    (h : cost + 1 < credit) : pos + rest + tail ≠ 0 := by
-- BEGIN_PROOF:excludes
  omega
-- END_PROOF:excludes

theorem forced {I A : Type} (options : I → A → Prop) (choice : I → A)
    (consistent : ∀ i, options i (choice i))
    (unique : ∀ i j, choice i = choice j → i = j)
    (i j : I) (a b : A) (ne : i ≠ j)
    (two : ∀ x, options i x → x = a ∨ x = b)
    (one : ∀ x, options j x → x = b) : choice i = a := by
-- BEGIN_PROOF:forced
  rcases two _ (consistent i) with h|h
  · exact h
  · exact False.elim (ne (unique i j (h.trans (one _ (consistent j)).symm)))
-- END_PROOF:forced

theorem empty {I A : Type} (options : I → A → Prop)
    (i j : I) (b : A) (ne : i ≠ j)
    (u : ∀ x, options i x → x = b)
    (v : ∀ x, options j x → x = b) :
    ¬ ∃ f : I → A, (∀ k, options k (f k)) ∧ (∀ k l, f k = f l → k = l) := by
-- BEGIN_PROOF:empty
  rintro ⟨f, legal, inj⟩
  exact ne (inj i j ((u _ (legal i)).trans (v _ (legal j)).symm))
-- END_PROOF:empty

end CompassBoundary268
#print axioms CompassBoundary268.charge
#print axioms CompassBoundary268.floor
#print axioms CompassBoundary268.excludes
#print axioms CompassBoundary268.forced
#print axioms CompassBoundary268.empty
