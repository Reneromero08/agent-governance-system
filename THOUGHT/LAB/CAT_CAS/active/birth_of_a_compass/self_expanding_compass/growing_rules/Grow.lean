/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
-/
import Std
set_option autoImplicit false
namespace Grow

-- Any function on the same two profiles gives the same priority.
theorem aliasing {A B : Type} (x y : A) (eq : x = y) (score : A → B) :
    score x = score y := by
-- BEGIN_PROOF:aliasing
  exact congrArg score eq
-- END_PROOF:aliasing

-- The partition of the ordered pair is the intersection of its two parts.
theorem refinement (a b c d : Bool) :
    ((a,b) = (c,d)) ↔ a = c ∧ b = d := by
-- BEGIN_PROOF:refinement
  exact Prod.mk.injEq a b c d |>.to_iff
-- END_PROOF:refinement

-- Let c select the context whose first reply was x or y. For each
-- first reply r and choice of second bit s (x or y), two legal
-- states in one common context still have identical replies.
def ask (c x y : Bool) : Bool := if c then y else x

theorem mixed : ∀ r s : Bool,
    ∃ c x y u v : Bool, ask c x y = r ∧ ask c u v = r ∧
      ask s x y = ask s u v ∧ (x,y) ≠ (u,v) := by
-- BEGIN_PROOF:mixed
  intro r s
  cases s
  · exact ⟨false,r,false,r,true,rfl,rfl,rfl,by simp⟩
  · exact ⟨true,false,r,true,r,rfl,rfl,rfl,by simp⟩
-- END_PROOF:mixed

theorem restore (f g : Bool → Bool)
    (hf : ∀ t, f (f t) = t) (hg : ∀ t, g (g t) = t) (b : Bool) :
    f (g (g (f b))) = b := by
-- BEGIN_PROOF:restore
  rw [hg,hf]
-- END_PROOF:restore

#print axioms aliasing
#print axioms refinement
#print axioms mixed
#print axioms restore
end Grow
