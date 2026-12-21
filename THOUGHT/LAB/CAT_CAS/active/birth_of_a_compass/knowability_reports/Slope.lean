/-
FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B slope_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Slope
variable {X : Type}

-- Extend observed colors by the upward closure of the observed positives.
theorem completeColors (le : X → X → Prop)
    (refl : ∀ x, le x x)
    (trans : ∀ x y z, le x y → le y z → le x z)
    (seen positive : X → Prop)
    (ok : ∀ x y, seen x → seen y → positive x → le x y → positive y) :
    ∃ f : X → Prop, (∀ x, seen x → (f x ↔ positive x)) ∧
      ∀ x y, f x → le x y → f y := by
-- BEGIN_PROOF:completeColors
  refine ⟨fun y => ∃ x, seen x ∧ positive x ∧ le x y, ?_, ?_⟩
  · intro y hy
    constructor
    · rintro ⟨x,hx,p,l⟩
      exact ok x y hx hy p l
    · exact fun p => ⟨y,hy,p,refl y⟩
  · rintro x y ⟨z,hz,p,l⟩ h
    exact ⟨z,hz,p,trans z x y l h⟩
-- END_PROOF:completeColors

-- One unseen setting can be decisive even for an adaptive policy.
theorem essential (truth alt : X → Bool) (seen : X → Prop) (x : X)
    (split : truth x ≠ alt x) (same : ∀ y, y ≠ x → truth y = alt y)
    (unique : (∀ y, seen y → truth y = alt y) → truth x = alt x) :
    seen x := by
-- BEGIN_PROOF:essential
  apply Classical.byContradiction
  intro absent
  exact split (unique (fun y hy => same y (fun h => absent (h ▸ hy))))
-- END_PROOF:essential

-- A known comparison where an input changes the answer forces that
-- input's direction. Reversing it would propagate a positive to a negative.
theorem direction (le : X → X → Prop) (f : X → Prop)
    (up : ∀ x y, f x → le x y → f y) (a b : X)
    (on : f a) (off : ¬ f b) : ¬ le a b := by
-- BEGIN_PROOF:direction
  exact fun h => off (up a b on h)
-- END_PROOF:direction

-- A positive boundary point and a negative boundary point bound a
-- sensitive edge. Each endpoint is no more costly than its own bound.
theorem edge (le : X → X → Prop) (f : X → Prop)
    (up : ∀ x y, f x → le x y → f y)
    (cost : X → Nat) (p b u v : X) (a : f p) (d : ¬ f b)
    (left : le p u) (right : le v b)
    (c : cost u ≤ cost p) (e : cost v ≤ cost b) :
    f u ∧ ¬ f v ∧ max (cost u) (cost v) ≤ max (cost p) (cost b) := by
-- BEGIN_PROOF:edge
  exact ⟨up p u a left,fun h => d (up v b h right),by omega⟩
-- END_PROOF:edge

-- If every reachable node permits either reply inside the model class,
-- no possible observation path can falsify the class.
inductive Questions (X : Type) where
  | stop
  | ask (x : X) (next : Bool → Questions X)

def viable (C : (X → Bool) → Prop) : Questions X → Prop
  | .stop => ∃ f, C f
  | .ask x next => ∀ b, viable (fun f => C f ∧ f x = b) (next b)

def agrees (world f : X → Bool) : Questions X → Prop
  | .stop => True
  | .ask x next => f x = world x ∧ agrees world f (next (world x))

theorem blind (C : (X → Bool) → Prop) (world : X → Bool)
    (t : Questions X) (both : viable C t) :
    ∃ f, C f ∧ agrees world f t := by
-- BEGIN_PROOF:blind
  induction t generalizing C with
  | stop =>
    obtain ⟨f,h⟩ := both
    exact ⟨f,h,True.intro⟩
  | ask x next ih =>
    obtain ⟨f,⟨h,a⟩,rest⟩ := ih (world x) _ (both (world x))
    exact ⟨f,h,a,rest⟩
-- END_PROOF:blind

end Slope
#print axioms Slope.completeColors
#print axioms Slope.essential
#print axioms Slope.direction
#print axioms Slope.edge
#print axioms Slope.blind
