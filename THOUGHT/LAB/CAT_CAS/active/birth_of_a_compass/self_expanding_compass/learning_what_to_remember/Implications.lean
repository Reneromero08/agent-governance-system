/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
-/
import Std
set_option autoImplicit false
namespace Implications

-- Keep just the actions on which two paid histories disagree. The old
-- decoder then asks for a single answer on a constant signal.
def share {A : Type} (p q : A → Bool) : Prop :=
  ∀ x y, p x ≠ q x → p y ≠ q y → p x = p y

-- A pair of actions requires opposite choices exactly when sharing fails.
theorem veto {A : Type} (p q : A → Bool) :
    share p q ↔ ¬ ∃ x y, p x = true ∧ q x = false ∧ p y = false ∧ q y = true := by
-- BEGIN_PROOF:veto
  constructor
  · rintro ok ⟨x,y,hx,kx,hy,ky⟩
    have bad := ok x y (by simp [hx,kx]) (by simp [hy,ky])
    simp [hx,hy] at bad
  · intro no x y dx dy
    cases hx : p x <;> cases kx : q x <;> cases hy : p y <;> cases ky : q y <;>
      simp_all only [ne_eq, not_true_eq_false, Bool.false_eq_true, Bool.true_eq_false,
        not_false_eq_true] <;> first | rfl | exact False.elim (no ⟨x,y,hx,kx,hy,ky⟩) |
        exact False.elim (no ⟨y,x,hy,ky,hx,kx⟩)
-- END_PROOF:veto

-- If some history needs x over y and none needs y over x, a group
-- ranking by number of successes strictly prefers x.
theorem sumRank (positive negative tied : Nat)
    (witness : 0 < positive) (compatible : negative = 0) :
    negative + tied < positive + tied := by
-- BEGIN_PROOF:sumRank
  omega
-- END_PROOF:sumRank

variable {F S D : Type}
def sufficient (want : F → D) (a b : F → S) : Prop :=
  ∀ i j, a i = a j → b i = b j → want i = want j

theorem reverse (want : F → D) (a b : F → S) :
    sufficient want a b ↔ sufficient want b a := by
-- BEGIN_PROOF:reverse
  exact ⟨fun p i j x y => p i j y x, fun p i j x y => p i j y x⟩
-- END_PROOF:reverse

theorem extend (want : F → D) (a b : F → S)
    (ok : sufficient want a a) : sufficient want a b := by
-- BEGIN_PROOF:extend
  exact fun i j x _ => ok i j x x
-- END_PROOF:extend

theorem failedPair (want : F → D) (a b : F → S)
    (missing : ¬ sufficient want a b) :
    ¬ sufficient want a a ∧ ¬ sufficient want b b := by
-- BEGIN_PROOF:failedPair
  exact ⟨fun p => missing (extend want a b p),
    fun p => missing ((reverse want a b).mpr (extend want b a p))⟩
-- END_PROOF:failedPair

#print axioms veto
#print axioms sumRank
#print axioms reverse
#print axioms extend
#print axioms failedPair
end Implications
