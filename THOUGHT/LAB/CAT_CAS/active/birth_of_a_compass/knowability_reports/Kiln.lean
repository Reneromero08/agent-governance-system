/-
FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Kiln
variable {V : Type}

abbrev Law (V : Type) := V → V → V

inductive Can (seed : V → Prop) (f : Law V) (ok : V → V → Prop) : V → Prop
  | stock (x) (h : seed x) : Can seed f ok x
  | build (x y) (h : ok x y) (l : Can seed f ok x) (r : Can seed f ok y) :
      Can seed f ok (f x y)

def safe (f : Law V) (rivals : Law V → Prop) (x y : V) :=
  ∀ g, rivals g → g x y = f x y

theorem monotone (seed : V → Prop) (f : Law V) (old new : Law V → Prop)
    (subset : ∀ g, new g → old g) (z : V) (h : Can seed f (safe f old) z) :
    Can seed f (safe f new) z := by
-- BEGIN_PROOF:monotone
  induction h with
  | stock x hx => exact .stock x hx
  | build x y ok _ _ l r =>
    exact .build x y (fun g hg => ok g (subset g hg)) l r
-- END_PROOF:monotone

abbrev Has (seed : V → Prop) (f : Law V) := Can seed f (fun _ _ => True)

def agrees (seed : V → Prop) (f g : Law V) :=
  ∀ x y, Has seed f x → Has seed f y → g x y = f x y

theorem forward (seed : V → Prop) (f g : Law V) (a : agrees seed f g)
    (z : V) (h : Has seed f z) : Has seed g z := by
-- BEGIN_PROOF:forward
  induction h with
  | stock x hx => exact .stock x hx
  | build x y _ left right l r =>
    rw [← a x y left right]
    exact .build x y trivial l r
-- END_PROOF:forward

theorem reverse (seed : V → Prop) (f g : Law V) (a : agrees seed f g)
    (z : V) (h : Has seed g z) : Has seed f z := by
-- BEGIN_PROOF:reverse
  induction h with
  | stock x hx => exact .stock x hx
  | build x y _ _ _ l r =>
    rw [a x y l r]
    exact .build x y trivial l r
-- END_PROOF:reverse

theorem silent (seed : V → Prop) (f g : Law V) (rivals : Law V → Prop)
    (member : rivals g) (z : V) (h : Can seed f (safe f rivals) z) :
    Has seed g z := by
-- BEGIN_PROOF:silent
  induction h with
  | stock x hx => exact .stock x hx
  | build x y ok _ _ l r =>
    rw [← ok g member]
    exact .build x y trivial l r
-- END_PROOF:silent

end Kiln
#print axioms Kiln.monotone
#print axioms Kiln.forward
#print axioms Kiln.reverse
#print axioms Kiln.silent
