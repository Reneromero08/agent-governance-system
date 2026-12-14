/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
-/
import Std
set_option autoImplicit false
namespace Objects

theorem collision (a b c : Nat) (unit : c ≤ 1) (equal : a = b)
    (balanced : a + b = c) (closed : a ≠ 0 ∨ c ≠ 0) : False := by
-- BEGIN_PROOF:collision
  omega
-- END_PROOF:collision

theorem split : ∃ a b c : Nat, a ≤ 1 ∧ b ≤ 1 ∧ c ≤ 1 ∧ a + b = c ∧ c = 1 := by
-- BEGIN_PROOF:split
  exact ⟨1,0,1,by decide⟩
-- END_PROOF:split

theorem agreement {A : Type} (label : A → Bool) (i j : A)
    (alias : i = j) : label i = label j := by
-- BEGIN_PROOF:agreement
  exact congrArg label alias
-- END_PROOF:agreement

theorem masks {A B : Type} (old : A → Prop) (accept : B → Prop)
    (label : A → B) (r a : A) (same : label a = label r) :
    (old a ∧ accept (label r)) ↔ (old a ∧ accept (label a)) := by
-- BEGIN_PROOF:masks
  rw [same]
-- END_PROOF:masks

theorem optimal (value other forward backward outgoing : Nat)
    (saturated : value = outgoing) (balanced : other + backward = forward)
    (cap : forward ≤ outgoing) : other ≤ value := by
-- BEGIN_PROOF:optimal
  omega
-- END_PROOF:optimal

#print axioms collision
#print axioms split
#print axioms agreement
#print axioms masks
#print axioms optimal
end Objects
