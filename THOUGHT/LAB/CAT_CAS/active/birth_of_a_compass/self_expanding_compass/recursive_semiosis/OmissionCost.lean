/-
FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run86.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, anticipate the repair cost of merging failure patterns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
-/
import Std
set_option autoImplicit false
namespace Cost86

-- u,v: optimal joint repair masses for two branches, w: best shared mass.
-- A shared policy can always mimic either separate action.
theorem minority (u v w a b : Int) (left : u ≤ w) (right : v ≤ w)
    (cap : w ≤ u + v) (ua : u ≤ a) (vb : v ≤ b) :
    0 ≤ u + v - w ∧ u + v - w ≤ min a b := by
-- BEGIN_PROOF:minority
  omega
-- END_PROOF:minority

-- No restriction on the number of available actions.
theorem free {I : Type} (f g : I → Int) (x y z : I)
    (hx : ∀ i, f i ≤ f x) (hy : ∀ i, g i ≤ g y)
    (hz : ∀ i, f i + g i ≤ f z + g z) :
    f x + g y - (f z + g z) = 0 ↔
    ∃ i, f i = f x ∧ g i = g y := by
-- BEGIN_PROOF:free
  constructor
  · intro h
    have l := hx z
    have r := hy z
    exact ⟨z, by omega, by omega⟩
  · rintro ⟨i, hi, hj⟩
    have l := hx z
    have r := hy z
    have s := hz i
    omega
-- END_PROOF:free
#print axioms minority
#print axioms free
end Cost86
