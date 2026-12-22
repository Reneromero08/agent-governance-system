/-
FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error corners_check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: identify the missing joint contribution using the logarithm of the series
OFF-FRAME: normalized constant coefficient, exact proper divisor data and vanishing joint log terms
-/
import Std
set_option autoImplicit false
namespace Joint
open Lean.Grind
variable {K : Type} [Field K]

theorem determinant (l u v x y a b c d : K) :
    (l*(a+b*x+c*y+d*x*y))*(l*u*v*a) -
    (l*u*(a+c*y))*(l*v*(a+b*x)) =
    l*l*u*v*x*y*(a*d-b*c) := by
-- BEGIN_PROOF:determinant
  grind
-- END_PROOF:determinant

theorem crossing {I : Type} (real candidate : I → Bool)
    (r s : I) (different : real r ≠ real s)
    (p q : I) (other : candidate p ≠ candidate q) :
    ∃ i j, real i ≠ real j ∧ candidate i ≠ candidate j := by
-- BEGIN_PROOF:crossing
  by_cases h : candidate r = candidate s
  · obtain ⟨w,hw⟩ : ∃ w, candidate r ≠ candidate w := by
      by_cases e : candidate r = candidate p
      · exact ⟨q, e.symm ▸ other⟩
      · exact ⟨p, e⟩
    by_cases g : real r = real w
    · exact ⟨s,w,by grind,by grind⟩
    · exact ⟨r,w,g,hw⟩
  · exact ⟨r,s,different,h⟩
-- END_PROOF:crossing

theorem unique (A B : Nat → K) (hidden : Nat → Prop)
    (weight : Nat → K) (lower : Nat → (Nat → K) → K)
    (locality : ∀ n f g, (∀ k, k < n → f k = g k) → lower n f = lower n g)
    (visible : ∀ n, ¬hidden n → A n = B n)
    (active : ∀ n, hidden n → weight n ≠ 0)
    (left : ∀ n, hidden n → weight n * A n = lower n A)
    (right : ∀ n, hidden n → weight n * B n = lower n B) :
    ∀ n, A n = B n := by
-- BEGIN_PROOF:unique
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : hidden n
    · have step := locality n A B ih
      have ha := left n h
      have hb := right n h
      have nz := active n h
      grind
    · exact visible n h
-- END_PROOF:unique
end Joint
#print axioms Joint.determinant
#print axioms Joint.crossing
#print axioms Joint.unique
