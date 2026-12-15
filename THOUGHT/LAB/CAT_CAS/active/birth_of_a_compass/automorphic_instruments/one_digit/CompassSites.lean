/- Derive exact simultaneous tangent costs from signed basis certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh support262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassSites
open Std Lean.Grind
variable {R : Type} [CommRing R]

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
variable {I V K : Type}

theorem priced (p d : R) (h : 0 ≤ p) (a : -1 ≤ d) (b : d ≤ 1) :
    -p ≤ d*p ∧ d*p ≤ p := by
-- BEGIN_PROOF:priced
  have u := OrderedRing.mul_le_mul_of_nonneg_right a h
  have v := OrderedRing.mul_le_mul_of_nonneg_right b h
  grind
-- END_PROOF:priced

theorem estimator (rows : List I) (p d : I → R)
    (h : ∀ i, 0 ≤ p i ∧ -1 ≤ d i ∧ d i ≤ 1) :
    let error := rows.foldr (fun i a => d i * p i + a) 0
    let limit := rows.foldr (fun i a => p i + a) 0
    (-limit ≤ error ∧ error ≤ limit) := by
-- BEGIN_PROOF:estimator
  induction rows with
  | nil =>
    simp only [List.foldr]
    grind
  | cons i tail ih =>
    have row := priced (p i) (d i) (h i).1 (h i).2.1 (h i).2.2
    simp only [List.foldr] at *
    grind
-- END_PROOF:estimator

theorem feasible (a b margin : R) (h : -1+margin ≤ a)
    (j : a ≤ 1-margin) (u : -margin ≤ b) (v : b ≤ margin) :
    -1 ≤ a+b ∧ a+b ≤ 1 := by
-- BEGIN_PROOF:feasible
  grind
-- END_PROOF:feasible

theorem removal (a b t p : R) (u : 0 < p*t) (v : b=a+t*p) : a < b := by
-- BEGIN_PROOF:removal
  grind
-- END_PROOF:removal

theorem indistinguishable (z x r : R) (a : x-z ≤ r) (b : z-(-x) ≤ r) :
    x ≤ r := by
-- BEGIN_PROOF:indistinguishable
  grind
-- END_PROOF:indistinguishable

theorem required (seen : I → Prop) (world : V → Prop) (compatible : V → I → Prop)
    (target : K → V → R) (out limit : K → R) (row : I) (k : K)
    (correct : ∀ x, world x → (∀ i, seen i → compatible x i) →
       ∀ j, target j x - out j ≤ limit j ∧ out j - target j x ≤ limit j)
    (x y : V) (hx : world x) (hy : world y)
    (rest : ∀ i, i ≠ row → compatible x i ∧ compatible y i)
    (opposite : target k y = -(target k x)) (gap : limit k < target k x) :
    seen row := by
-- BEGIN_PROOF:required
  apply Classical.byContradiction
  intro missed
  have different : ∀ i, seen i → i ≠ row := by
    intro i used same
    exact missed (same ▸ used)
  have a := (correct x hx (fun i h => (rest i (different i h)).1) k).1
  have b := (correct y hy (fun i h => (rest i (different i h)).2) k).2
  rw [opposite] at b
  have le := indistinguishable _ _ _ a b
  grind
-- END_PROOF:required

end CompassSites
#print axioms CompassSites.priced
#print axioms CompassSites.estimator
#print axioms CompassSites.feasible
#print axioms CompassSites.removal
#print axioms CompassSites.indistinguishable
#print axioms CompassSites.required
