/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
-/
import Std
set_option autoImplicit false
namespace QuotientStudy

theorem replace {A V : Type} (balance : A → V → Int) (shape : Int → V → Int)
    (value : A → Int) (s : V) (source : ∀ a, balance a s = value a)
    (a b : A) (reference : balance a = shape (value a)) :
    balance b = balance a ↔ balance b = shape (value b) ∧ value b = value a := by
-- BEGIN_PROOF:replace
  constructor
  · intro same
    have eq : value b = value a := by rw [← source b, same, source a]
    exact ⟨by rw [same, eq, reference], eq⟩
  · intro h
    rw [h.1, h.2, reference]
-- END_PROOF:replace

theorem distinguish {A B : Type} (test : A → B) (a b : A)
    (different : test a ≠ test b) (answer : B) :
    ¬ (test a = answer ∧ test b = answer) := by
-- BEGIN_PROOF:distinguish
  exact fun h => different (h.1.trans h.2.symm)
-- END_PROOF:distinguish

theorem common (m a b : Nat) :
    m ∣ Nat.gcd a b ↔ m ∣ a ∧ m ∣ b := by
-- BEGIN_PROOF:common
  exact Nat.dvd_gcd_iff
-- END_PROOF:common

theorem hidden {A X : Type} (observe : A → X) (effect : A → Bool)
    (a b : A) (same : observe a = observe b) (different : effect a ≠ effect b) :
    ¬∃ read : X → Bool, ∀ x, read (observe x) = effect x := by
-- BEGIN_PROOF:hidden
  rintro ⟨read,ok⟩
  apply different
  rw [← ok a, same, ok b]
-- END_PROOF:hidden

#print axioms replace
#print axioms distinguish
#print axioms common
#print axioms hidden
end QuotientStudy
