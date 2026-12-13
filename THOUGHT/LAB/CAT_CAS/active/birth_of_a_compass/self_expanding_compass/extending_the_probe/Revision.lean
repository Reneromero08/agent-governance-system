/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
-/
import Std
set_option autoImplicit false
namespace Revision

theorem ambiguity {S A : Type} (observe : S → A) (later : S → Nat)
    (x y : S) (h : observe x = observe y) (d : later x ≠ later y)
    (forecast : A → Nat) :
    ¬ (forecast (observe x) = later x ∧ forecast (observe y) = later y) := by
-- BEGIN_PROOF:ambiguity
  intro cert
  exact d (cert.1.symm.trans ((congrArg forecast h).trans cert.2))
-- END_PROOF:ambiguity

theorem carry {S A B : Type} (p : S → A) (q : A → S → B)
    (u : S) (a : A) (b : B) (left : p u = a) (right : q a u = b) :
    p u = a ∧ q (p u) u = b := by
-- BEGIN_PROOF:carry
  exact ⟨left, by rw [left,right]⟩
-- END_PROOF:carry

theorem veto (n candidate : Nat) (edit : Bool)
    (h : edit = true → 0 < n ∧ candidate = 0) (ok : n = 0) :
    edit = false := by
-- BEGIN_PROOF:veto
  cases edit
  · rfl
  · exact False.elim ((Nat.ne_of_gt (h rfl).1) ok)
-- END_PROOF:veto

theorem oneImpossible (n labels pairs : Nat) (a : n = 2*labels)
    (b : n = 3*pairs+1) (c : n ≥ 16) : pairs+1 < labels := by
-- BEGIN_PROOF:oneImpossible
  omega
-- END_PROOF:oneImpossible

#print axioms ambiguity
#print axioms carry
#print axioms veto
#print axioms oneImpossible
end Revision
