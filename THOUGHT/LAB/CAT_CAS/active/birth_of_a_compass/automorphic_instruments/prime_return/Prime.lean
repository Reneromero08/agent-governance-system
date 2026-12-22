/-
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
-/
import Std
set_option autoImplicit false
namespace ReturnLaw
open Lean.Grind
variable {K : Type} [CommRing K]

theorem discriminant (a b d norm : K)
    (h : a^2+d*b^2 = 4*norm) :
    (2*norm)^2 - (a^2-2*norm)^2 = d*(a*b)^2 := by
-- BEGIN_PROOF:discriminant
  grind
-- END_PROOF:discriminant

theorem twist (x y z w : K) (h : x*y=1) (g : z*w=1) :
    z*x*((x+y)-(z*x+w*y)) = (z-1)*(1-z*x^2) := by
-- BEGIN_PROOF:twist
  grind
-- END_PROOF:twist

def total : List K → K
  | [] => 0
  | x :: xs => x + total xs

theorem isolated (regular : K → Prop)
    (zero : regular 0)
    (add : ∀ x y, regular x → regular y → regular (x+y))
    (neg : ∀ x, regular x → regular (-x))
    (bad : K) (left right : List K) (h : ¬ regular bad)
    (l : ∀ x ∈ left, regular x) (r : ∀ x ∈ right, regular x) :
    total (left ++ bad :: right) ≠ 0 := by
-- BEGIN_PROOF:isolated
  have tail : regular (total right) := by
    induction right with
    | nil => exact zero
    | cons a s ih =>
      exact add a _ (r a (by simp)) (ih (fun x hx => r x (List.mem_cons_of_mem _ hx)))
  have separate : ¬ regular (total (left ++ bad :: right)) := by
    induction left with
    | nil =>
      intro hz
      apply h
      have v := add _ _ hz (neg _ tail)
      change regular ((bad + total right) + -total right) at v
      have eq : (bad + total right) + -total right = bad := by grind only
      rw [eq] at v
      exact v
    | cons a s ih =>
      intro hz
      apply ih (fun x hx => l x (List.mem_cons_of_mem _ hx))
      have v := add _ _ (neg a (l a (by simp))) hz
      let t := total (s ++ bad :: right)
      change regular (-a+(a+t)) at v
      have eq : -a+(a+t) = t := by grind only
      rw [eq] at v
      exact v
  intro eq
  exact separate (eq.symm ▸ zero)
-- END_PROOF:isolated
end ReturnLaw
#print axioms ReturnLaw.discriminant
#print axioms ReturnLaw.twist
#print axioms ReturnLaw.isolated
