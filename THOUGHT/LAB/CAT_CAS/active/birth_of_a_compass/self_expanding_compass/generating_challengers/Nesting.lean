/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Nesting53

def fits (r : Nat → Option Bool) (x : Nat → Bool) : Prop :=
  ∀ t b, r t = some b → x t = b

def repeats (d : Nat) (x : Nat → Bool) : Prop :=
  ∀ t u, t % d = u % d → x t = x u

theorem refine (d m : Nat) (x : Nat → Bool) (short : repeats d x) :
    repeats (d * m) x := by
-- BEGIN_PROOF:refine
  intro t u h
  apply short
  have hd : d ∣ d * m := by exact Nat.dvd_mul_right d m
  rw [← Nat.mod_mod_of_dvd t hd, ← Nat.mod_mod_of_dvd u hd, h]
-- END_PROOF:refine

theorem answer (r : Nat → Option Bool) (D t : Nat) (x y : Nat → Bool)
    (rx : repeats D x) (ry : repeats D y) (hx : fits r x) (hy : fits r y)
    (seen : ∃ u b, r u = some b ∧ t % D = u % D) :
    x t = y t := by
-- BEGIN_PROOF:answer
  obtain ⟨u,b,h,e⟩ := seen
  rw [rx t u e,ry t u e,hx u b h,hy u b h]
-- END_PROOF:answer

def flip (x : Nat → Bool) (D t u : Nat) : Bool :=
  if u % D = t % D then !(x u) else x u

theorem hidden (r : Nat → Option Bool) (D t : Nat) (x : Nat → Bool)
    (rx : repeats D x) (hx : fits r x)
    (hole : ∀ u b, r u = some b → u % D ≠ t % D) :
    repeats D (flip x D t) ∧ fits r (flip x D t) ∧ flip x D t t ≠ x t := by
-- BEGIN_PROOF:hidden
  refine ⟨?_,?_,?_⟩
  · intro v u h
    simp [flip,h,rx v u h]
  · intro u b h
    simp [flip,hole u b h,hx u b h]
  · simp [flip]
-- END_PROOF:hidden

theorem indispensable (r : Nat → Option Bool) (d m t : Nat) (x : Nat → Bool)
    (rx : repeats d x) (hx : fits r x) :
    (∀ y, repeats (d*m) y → fits r y → x t = y t) ↔
      (∃ u b, r u = some b ∧ t % (d*m) = u % (d*m)) := by
-- BEGIN_PROOF:indispensable
  have wide := refine d m x rx
  constructor
  · intro force
    apply Classical.byContradiction
    intro h
    have hole : ∀ u b, r u = some b → u % (d*m) ≠ t % (d*m) :=
      fun u b f e => h ⟨u,b,f,e.symm⟩
    obtain ⟨ry,hy,diff⟩ := hidden r (d*m) t x wide hx hole
    exact diff (force _ ry hy).symm
  · intro seen y ry hy
    exact answer r (d*m) t x y wide ry hx hy seen
-- END_PROOF:indispensable

#print axioms refine
#print axioms answer
#print axioms hidden
#print axioms indispensable
end Nesting53
