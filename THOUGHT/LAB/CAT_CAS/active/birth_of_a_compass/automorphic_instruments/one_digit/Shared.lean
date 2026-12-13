/-
Support bounds on arbitrary finite lists of shared errors over the rationals.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ../shared206/certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Shared

abbrev Row := Rat × Rat × Rat

def box : List Row → Prop
  | [] => True
  | (_,_,z)::xs => (-1 ≤ z ∧ z ≤ 1) ∧ box xs

def first : List Row → Rat
  | [] => 0
  | (a,_,z)::xs => a*z+first xs

def second : List Row → Rat
  | [] => 0
  | (_,b,z)::xs => b*z+second xs

def support (t : Rat) : List Row → Rat
  | [] => 0
  | (a,b,_)::xs => max (a-t*(a-b)) (-(a-t*(a-b))) + support t xs

theorem one (h z : Rat) (inside : -1 ≤ z ∧ z ≤ 1) :
    -(max h (-h)) ≤ h*z ∧ h*z ≤ max h (-h) := by
-- BEGIN_PROOF:one
  by_cases hn : 0 ≤ h
  · have lo := Rat.mul_le_mul_of_nonneg_left inside.1 hn
    have hi := Rat.mul_le_mul_of_nonneg_left inside.2 hn
    grind
  · have n : 0 ≤ -h := by grind
    have lo := Rat.mul_le_mul_of_nonneg_left inside.1 n
    have hi := Rat.mul_le_mul_of_nonneg_left inside.2 n
    grind
-- END_PROOF:one

theorem supportBound (t : Rat) (xs : List Row) (ok : box xs) :
    -support t xs ≤ first xs-t*(first xs-second xs) ∧
    first xs-t*(first xs-second xs) ≤ support t xs := by
-- BEGIN_PROOF:supportBound
  induction xs with
  | nil => simp [first, second, support] <;> grind
  | cons r tail ih =>
    obtain ⟨a,b,z⟩ := r
    simp only [box] at ok
    have prev := ih ok.2
    have atom := one (a-t*(a-b)) z ok.1
    simp only [support, first, second]
    grind
-- END_PROOF:supportBound

/-- The readings at the two sites share the unknown u and the same list of noises. -/
theorem cut (xs : List Row) (x y u t : Rat)
    (hx : x=u+first xs) (hy : y=u+second xs) (ok : box xs) :
    t*(x-y)-support t xs ≤ x-u ∧ x-u ≤ t*(x-y)+support t xs := by
-- BEGIN_PROOF:cut
  have h := supportBound t xs ok
  rw [hx, hy]
  grind
-- END_PROOF:cut

theorem interval (xs : List Row) (x y u l r : Rat)
    (hx : x=u+first xs) (hy : y=u+second xs) (ok : box xs) :
    l*(x-y)-support l xs ≤ x-u ∧ x-u ≤ r*(x-y)+support r xs := by
-- BEGIN_PROOF:interval
  exact ⟨(cut xs x y u l hx hy ok).1, (cut xs x y u r hx hy ok).2⟩
-- END_PROOF:interval

/-- Attained endpoint worlds obstruct a tighter worst-case radius for any estimate. -/
theorem tight (x lo hi u v z : Rat) (a : x-u=lo) (b : x-v=hi) :
    hi-lo ≤ 2*(u-z) ∨ hi-lo ≤ 2*(z-v) := by
-- BEGIN_PROOF:tight
  grind
-- END_PROOF:tight

theorem pass (lo hi e cap : Rat) (ok : lo ≤ e ∧ e ≤ hi)
    (inside : -cap ≤ lo ∧ hi ≤ cap) : -cap ≤ e ∧ e ≤ cap := by
-- BEGIN_PROOF:pass
  grind
-- END_PROOF:pass

theorem miss (lo hi e cap : Rat) (ok : lo ≤ e ∧ e ≤ hi)
    (outside : hi < -cap ∨ cap < lo) : ¬ (-cap ≤ e ∧ e ≤ cap) := by
-- BEGIN_PROOF:miss
  grind
-- END_PROOF:miss

/-- Subtracting the interval midpoint achieves the lower bound. -/
theorem midpoint (x lo hi u z : Rat) (ok : lo ≤ x-u ∧ x-u ≤ hi)
    (estimate : 2*z=2*x-lo-hi) :
    2*(z-u) ≤ hi-lo ∧ 2*(u-z) ≤ hi-lo := by
-- BEGIN_PROOF:midpoint
  grind
-- END_PROOF:midpoint

/-- A larger nuisance response can help eliminate one shared source of error. -/
theorem cancellation (u v a b x y e f z : Rat)
    (hx : x=u+a*v+e) (hy : y=u+b*v+f)
    (solve : (a-b)*z = a*y-b*x) :
    (a-b)*(z-u) = a*f-b*e := by
-- BEGIN_PROOF:cancellation
  grind
-- END_PROOF:cancellation

end Shared
#print axioms Shared.one
#print axioms Shared.supportBound
#print axioms Shared.cut
#print axioms Shared.interval
#print axioms Shared.tight
#print axioms Shared.pass
#print axioms Shared.miss
#print axioms Shared.midpoint
#print axioms Shared.cancellation
