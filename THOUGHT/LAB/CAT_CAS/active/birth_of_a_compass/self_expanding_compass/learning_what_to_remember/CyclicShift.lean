/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
-/
import Std
set_option autoImplicit false
namespace CyclicShift

-- If a doubled pair preserves an affine key modulo 2h, at least
-- one of the two proposed halves also preserves it.
theorem liftPair (h a u v z : Int) (old : 2*u + a*(2*v) = (2*h)*z) :
    (∃ j : Int, u + a*v = (2*h)*j) ∨
    (∃ j : Int, (u+h) + a*v = (2*h)*j) := by
-- BEGIN_PROOF:liftPair
  have hh : u + a*v = h*z := by grind
  by_cases even : z%2 = 0
  · left
    refine ⟨z/2, ?_⟩
    have half : z = 2*(z/2) := by omega
    have key := congrArg (fun k : Int => h*k) half
    grind
  · right
    refine ⟨(z+1)/2, ?_⟩
    have half : z+1 = 2*((z+1)/2) := by omega
    have key := congrArg (fun k : Int => h*k) half
    grind
-- END_PROOF:liftPair

-- Every multiple of a certified shift preserves the same key.
theorem orbit (h a u v x y z r : Int) (ok : u + a*v = (2*h)*z) :
    (x+r*u) + a*(y+r*v) = x+a*y + (2*h)*(r*z) := by
-- BEGIN_PROOF:orbit
  have eq := congrArg (fun d : Int => r*d) ok
  grind
-- END_PROOF:orbit

-- When the clock triples its state, retaining the same shift now
-- and after one step requires a multiple of the half modulus.
theorem broken (h a u v p q : Int)
    (now : u+a*v = (2*h)*p) (later : 3*u+a*v = (2*h)*q) :
    u = h*(q-p) := by
-- BEGIN_PROOF:broken
  grind
-- END_PROOF:broken

#print axioms liftPair
#print axioms orbit
#print axioms broken
end CyclicShift
