/- Worst-case costs and indistinguishable worlds in a finite dictionary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace DualPrice
open Std Lean.Grind
variable {R : Type} [CommRing R]

theorem shift (x y c : R) : (x+c)-(y+c) = x-y := by
-- BEGIN_PROOF:shift
  grind
-- END_PROOF:shift

theorem cancel (x e : R) : (x+e)+(-e) = (x-e)+e := by
-- BEGIN_PROOF:cancel
  grind
-- END_PROOF:cancel

theorem product (a b u v : R) : (a*u+b*v)-(a*v+b*u) = (a-b)*(u-v) := by
-- BEGIN_PROOF:product
  grind
-- END_PROOF:product

theorem paired (a b u v : R) : (a*u+b*v)+(a*v+b*u) = (a+b)*(u+v) := by
-- BEGIN_PROOF:paired
  grind
-- END_PROOF:paired

theorem gain (real prior scale : R) : scale*(real+prior) = scale*real + scale*prior := by
-- BEGIN_PROOF:gain
  grind
-- END_PROOF:gain

theorem spread (m r : R) : (m+r)-(m-r) = 2*r := by
-- BEGIN_PROOF:spread
  grind
-- END_PROOF:spread

theorem angular (u v r d : R) : d*((u+r)+(v+r))-d*(u+v) = 2*d*r := by
-- BEGIN_PROOF:angular
  grind
-- END_PROOF:angular

section ordering
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem cost (e g r p : R) (h : -g <= e ∧ e <= g) (k : -p <= r ∧ r <= p) :
    -(g+p) <= e+r ∧ e+r <= g+p := by
-- BEGIN_PROOF:cost
  grind
-- END_PROOF:cost

theorem blind (m r y t : R) (h : t < r) : m+r-y > t ∨ y-(m-r) > t := by
-- BEGIN_PROOF:blind
  grind
-- END_PROOF:blind

theorem resolve (x l u t : R) (h : l <= x ∧ x <= u) (cheap : t < l) : t < x := by
-- BEGIN_PROOF:resolve
  grind
-- END_PROOF:resolve

theorem reuse (x e r t : R) (error : -r <= x-e ∧ x-e <= r) (ok : r <= t) :
    -t <= x-e ∧ x-e <= t := by
-- BEGIN_PROOF:reuse
  grind
-- END_PROOF:reuse

theorem total (terms : List (R × R))
    (h : ∀ z ∈ terms, -z.1 <= z.2 ∧ z.2 <= z.1) :
    -((terms.map Prod.fst).sum) <= (terms.map Prod.snd).sum ∧
      (terms.map Prod.snd).sum <= (terms.map Prod.fst).sum := by
-- BEGIN_PROOF:total
  induction terms with
  | nil => simp <;> grind
  | cons a xs ih =>
    have ha := h a (by simp)
    have rest := ih (fun z hz => h z (by simp [hz]))
    simp only [List.map_cons, List.sum_cons]
    grind
-- END_PROOF:total

end ordering

theorem fixed (x y : R) : -((-x)*(-y)) = -(x*y) := by
-- BEGIN_PROOF:fixed
  grind
-- END_PROOF:fixed

theorem split (x y u v : R) : x*y-u*v = (x-u)*y+u*(y-v) := by
-- BEGIN_PROOF:split
  grind
-- END_PROOF:split

theorem removal (g z y error response : R) :
    (g+response*z+error-response*y)-g = error+response*(z-y) := by
-- BEGIN_PROOF:removal
  grind
-- END_PROOF:removal

theorem same (x y z a b : R) (hit : x+a = z) (other : y+b = z) :
    (x+a)-(y+b) = 0 := by
-- BEGIN_PROOF:same
  grind
-- END_PROOF:same

end DualPrice
#print axioms DualPrice.shift
#print axioms DualPrice.cancel
#print axioms DualPrice.product
#print axioms DualPrice.paired
#print axioms DualPrice.gain
#print axioms DualPrice.spread
#print axioms DualPrice.angular
#print axioms DualPrice.cost
#print axioms DualPrice.blind
#print axioms DualPrice.resolve
#print axioms DualPrice.reuse
#print axioms DualPrice.total
#print axioms DualPrice.fixed
#print axioms DualPrice.split
#print axioms DualPrice.removal
#print axioms DualPrice.same
