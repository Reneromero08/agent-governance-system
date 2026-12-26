/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
-/
import Std
set_option autoImplicit false
namespace PhaseLaw
open Lean.Grind
variable {K : Type} [CommRing K]

theorem collinear (u v a b : K) :
    (u*a)*(v*b)=(u*b)*(v*a) := by
-- BEGIN_PROOF:collinear
  grind
-- END_PROOF:collinear

theorem rigidity (x y u v : K)
    (re : x=u*x+v*y) (im : y=v*x-u*y) :
    (1-u^2-v^2)*x=0 ∧ (1-u^2-v^2)*y=0 := by
-- BEGIN_PROOF:rigidity
  constructor <;> grind
-- END_PROOF:rigidity

theorem propagation {S : Type} (T : S → S → S) (f g : S → S) (o : S)
    (orbit : ∀ s, ∃ a, T a o = s)
    (hf : ∀ a s, f (T a s) = T a (f s))
    (hg : ∀ a s, g (T a s) = T a (g s))
    (base : f o = g o) :
    ∀ s, f s = g s := by
-- BEGIN_PROOF:propagation
  intro s
  obtain ⟨a, rfl⟩ := orbit s
  rw [hf, hg, base]
-- END_PROOF:propagation
end PhaseLaw
#print axioms PhaseLaw.collinear
#print axioms PhaseLaw.rigidity
#print axioms PhaseLaw.propagation
