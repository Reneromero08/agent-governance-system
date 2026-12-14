/- Orientation with anonymous rows, interval noise and a finite message.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace AnonymousFrame
open Std Lean.Grind
set_option maxHeartbeats 1400000

variable {R : Type} [CommRing R]
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- Uncross two matched ranks without worsening their error cap.
theorem uncross (a b c d t : R) (ab : a <= b) (cd : c <= d)
    (h : d-a <= t) (g : b-c <= t) :
    a-c <= t ∧ c-a <= t ∧ b-d <= t ∧ d-b <= t := by
-- BEGIN_PROOF:uncross
  grind
-- END_PROOF:uncross

theorem midpoint (a b c d x y e : R) (u : 2*x = a+b) (v : 2*y = c+d)
    (l : a-c <= e) (r : b-d <= e) : x-y <= e := by
-- BEGIN_PROOF:midpoint
  grind
-- END_PROOF:midpoint

theorem reflect (a b x y : R) (h : 2*x = a+b) (g : 2*y = -b-a) : y = -x := by
-- BEGIN_PROOF:reflect
  grind
-- END_PROOF:reflect

-- b is already expressed in Alice's orientation. Both message cases.
theorem indexed (a b x u v : R) (h : a-x <= u) (g : x-b <= v)
    (sent : u+v < a) : 0 < b := by
-- BEGIN_PROOF:indexed
  grind
-- END_PROOF:indexed

theorem fallback (a b x u v : R) (h : x-a <= u) (g : b-x <= v)
    (silent : a <= u+v) (loud : 2*(u+v) < b ∨ b < -(2*(u+v))) : b < 0 := by
-- BEGIN_PROOF:fallback
  grind
-- END_PROOF:fallback

theorem promise (x b u v : R) (g : b-x <= v) (h : x-b <= v)
    (margin : 2*(u+v)+v < x ∨ x < -(2*(u+v)+v)) :
    2*(u+v) < b ∨ b < -(2*(u+v)) := by
-- BEGIN_PROOF:promise
  grind
-- END_PROOF:promise

-- If both signs fit sorted lists, each midpoint of the true list is small.
theorem twoFits (x y a c b t u v : R)
    (left : x-a <= u) (right : y-b <= v) (flipped : a+b <= t)
    (sum : t = u+v) (mid : 2*c = x+y) : c <= t := by
-- BEGIN_PROOF:twoFits
  grind
-- END_PROOF:twoFits

theorem isolated (a b c d t : R) (h : b-a <= t) (g : c-d <= t)
    (hb : 2*t < b-d) : c < a := by
-- BEGIN_PROOF:isolated
  grind
-- END_PROOF:isolated

theorem retry (x y a b u v : R) (h : x-a <= v) (g : b-y <= v)
    (gap : 2*(u+v+v) < x-y) : 2*(u+v) < a-b := by
-- BEGIN_PROOF:retry
  grind
-- END_PROOF:retry

theorem cube (a b u v c : R) (h : a+2*c <= b) (g : u <= c) (l : -c <= v) :
    a+u <= b+v := by
-- BEGIN_PROOF:cube
  grind
-- END_PROOF:cube

theorem coordinate (a b u x : R) (g : a+b = 0) (m : 2*x = (a+u)+(b+u)) : x = u := by
-- BEGIN_PROOF:coordinate
  grind
-- END_PROOF:coordinate

-- A common possible Bob transcript forces different messages.
theorem conflict {M V : Type} (read : M -> V -> Bool) (a b : M) (z : V)
    (ha : read a z = true) (hb : read b z = false) : a ≠ b := by
-- BEGIN_PROOF:conflict
  intro h
  subst b
  simp [ha] at hb
-- END_PROOF:conflict

theorem path (f : Nat -> Bool) (n : Nat) (h : ∀ i, i < 2*n -> f i ≠ f (i+1)) :
    f (2*n) = f 0 := by
-- BEGIN_PROOF:path
  induction n with
  | zero => rfl
  | succ n ih =>
    have old := ih (fun i hi => h i (by omega))
    have a := h (2*n) (by omega)
    have b := h (2*n+1) (by omega)
    rw [show 2*(n+1) = 2*n+1+1 by omega]
    have alternates : ∀ a b c : Bool, a ≠ b -> b ≠ c -> c = a := by
      intro r s t
      cases r <;> cases s <;> cases t <;> simp
    exact (alternates _ _ _ a b).trans old
-- END_PROOF:path

theorem oddCycle (f : Nat -> Bool) (h : ∀ i, i < 800 -> f i ≠ f (i+1))
    (closing : f 800 ≠ f 0) : False := by
-- BEGIN_PROOF:oddCycle
  exact closing (path f 400 h)
-- END_PROOF:oddCycle

-- Conditional only. The covering theorem and response bounds are external.
theorem lower {X V : Type} (m k : Nat) (enc : X -> Fin m) (read : Fin m -> V -> Bool)
    (shared : X -> X -> V -> Prop)
    (cover : m <= k -> ∃ x y z, enc x = enc y ∧ shared x y z)
    (ok : ∀ x y z, shared x y z -> read (enc x) z = true ∧ read (enc y) z = false) :
    k+1 <= m := by
-- BEGIN_PROOF:lower
  by_cases h : m <= k
  · obtain ⟨x,y,z,e,g⟩ := cover h
    exact False.elim (conflict read _ _ z (ok x y z g).1 (ok x y z g).2 e)
  · omega
-- END_PROOF:lower

end AnonymousFrame
#print axioms AnonymousFrame.uncross
#print axioms AnonymousFrame.midpoint
#print axioms AnonymousFrame.reflect
#print axioms AnonymousFrame.indexed
#print axioms AnonymousFrame.fallback
#print axioms AnonymousFrame.promise
#print axioms AnonymousFrame.twoFits
#print axioms AnonymousFrame.isolated
#print axioms AnonymousFrame.retry
#print axioms AnonymousFrame.cube
#print axioms AnonymousFrame.coordinate
#print axioms AnonymousFrame.conflict
#print axioms AnonymousFrame.path
#print axioms AnonymousFrame.oddCycle
#print axioms AnonymousFrame.lower
