/- Moving one prime weight or one target coordinate to an extremal face.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh face216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace EulerFace

-- One real or imaginary coordinate of 10^10 |A-BT|^2 - |BT|^2.
def loss (a d : Rat) := 10000000000*(a-d)*(a-d) - d*d
def slope (a b c d m n : Rat) :=
  10000000000*((a-c)+(b-d))*(m-n) - (c+d)*n

theorem difference (x y a b c d m n : Rat)
    (first : b-a = (y-x)*m) (second : d-c = (y-x)*n) :
    loss b d - loss a c = (y-x)*slope a b c d m n := by
-- BEGIN_PROOF:difference
  unfold loss slope
  have h1 := congrArg (fun z : Rat => (b-d+a-c)*z) first
  have h2 := congrArg (fun z : Rat => (b-d+a-c)*z) second
  have h3 := congrArg (fun z : Rat => (c+d)*z) second
  grind
-- END_PROOF:difference

theorem endpoint (f : Rat → Rat) (a b x : Rat) (h : a ≤ x ∧ x ≤ b)
    (inc : ∀ y z, a ≤ y → y ≤ z → z ≤ b →
      ∃ s : Rat, 0 ≤ s ∧ f z - f y = (z-y)*s) : f a ≤ f x := by
-- BEGIN_PROOF:endpoint
  obtain ⟨s,hs,e⟩ := inc a x (by grind) h.1 h.2
  have z := Rat.mul_nonneg (show 0 ≤ x-a by grind) hs
  grind
-- END_PROOF:endpoint

theorem opposite (f : Rat → Rat) (a b x : Rat) (h : a ≤ x ∧ x ≤ b)
    (dec : ∀ y z, a ≤ y → y ≤ z → z ≤ b →
      ∃ s : Rat, s ≤ 0 ∧ f z - f y = (z-y)*s) : f b ≤ f x := by
-- BEGIN_PROOF:opposite
  obtain ⟨s,hs,e⟩ := dec x b h.1 h.2 (by grind)
  have z := Rat.mul_nonneg (show 0 ≤ b-x by grind) (show 0 ≤ -s by grind)
  grind
-- END_PROOF:opposite

end EulerFace
#print axioms EulerFace.difference
#print axioms EulerFace.endpoint
#print axioms EulerFace.opposite
