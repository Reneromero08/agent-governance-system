/-
FRAME: readout
OFF-FRAME: reconstruction diagnostic on synthetic sliding boards
CARRIER: catalytic_tape
REPRO: python3 -B audit_aperture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing active observation with reversible moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Aperture

variable {X : Type} (E : X → X → Prop) (root : X)

inductive Visit : X → Prop where
  | here : Visit root
  | next {u v : X} : Visit u → E u v → Visit v

-- On the reachable part of a token's graph, losing a constant is exact.
theorem invisible (f g : X → Int) :
    (∀ u v, Visit E root u → E u v → f v - f u = g v - g u) ↔
    (∀ v, Visit E root v → f v - g v = f root - g root) := by
-- BEGIN_PROOF:invisible
  constructor
  · intro same v path
    induction path with
    | here => rfl
    | next prior edge ih =>
      have step := same _ _ prior edge
      omega
  · intro flat u v prior edge
    have a := flat u prior
    have b := flat v (Visit.next prior edge)
    omega
-- END_PROOF:invisible

-- A uniform readout is equivalent to a uniform readout over supported labels.
-- W can be a constrained family, including a family given by matchings.
theorem split {W L : Type} (member : W → Prop) (label : W → L) (d : L → Int) :
    (∃ w z, member w ∧ member z ∧ d (label w) ≠ d (label z)) ↔
    (∃ a b, (∃ w, member w ∧ label w = a) ∧
            (∃ z, member z ∧ label z = b) ∧ d a ≠ d b) := by
-- BEGIN_PROOF:split
  constructor
  · rintro ⟨w,z,hw,hz,ne⟩
    exact ⟨_,_,⟨w,hw,rfl⟩,⟨z,hz,rfl⟩,ne⟩
  · rintro ⟨a,b,⟨w,hw,rfl⟩,⟨z,hz,rfl⟩,ne⟩
    exact ⟨w,z,hw,hz,ne⟩
-- END_PROOF:split

end Aperture
#print axioms Aperture.invisible
#print axioms Aperture.split
