/-
Signal cancellation, projection and realized loss on a finite list of rational errors.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ../monitor202/certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Monitor

/-- Each row contributes one signal part and one nuisance part. -/
def response (x y : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | (s,n)::xs => x*s+y*n+response x y xs

theorem cancel (xs : List (Rat × Rat)) (h : response 1 0 xs = 0) :
    response 1 1 xs = response 0 1 xs := by
-- BEGIN_PROOF:cancel
  have split : response 1 1 xs = response 1 0 xs + response 0 1 xs := by
    clear h
    induction xs with
    | nil => simp [response] <;> grind
    | cons p xs ih =>
      obtain ⟨a,b⟩ := p
      simp only [response]
      grind
  rw [split, h, Rat.zero_add]
-- END_PROOF:cancel

/-- For a model, use one pair per noise coordinate. For data, use one per case. -/
def loss (t : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | (e,v)::xs => (e-t*v)*(e-t*v)+loss t xs

def cross : List (Rat × Rat) → Rat
  | [] => 0
  | (e,v)::xs => e*v+cross xs

def energy : List (Rat × Rat) → Rat
  | [] => 0
  | (_,v)::xs => v*v+energy xs

theorem scale (xs : List (Rat × Rat)) (t : Rat) :
    loss t xs = loss 0 xs - 2*t*cross xs + t*t*energy xs := by
-- BEGIN_PROOF:scale
  induction xs with
  | nil => simp [loss, cross, energy] <;> grind
  | cons p xs ih =>
    obtain ⟨e,v⟩ := p
    simp only [loss, cross, energy]
    grind
-- END_PROOF:scale

theorem projection (xs : List (Rat × Rat)) (orth : cross xs = energy xs) (t : Rat) :
    loss t xs = loss 1 xs + (t-1)*(t-1)*energy xs ∧
    loss 0 xs = loss 1 xs + energy xs ∧ loss (-1) xs = loss 0 xs + 3*energy xs := by
-- BEGIN_PROOF:projection
  have h := scale xs t
  have h1 := scale xs 1
  have h2 := scale xs (-1)
  grind
-- END_PROOF:projection

theorem threshold (xs : List (Rat × Rat)) :
    loss 1 xs < loss 0 xs ↔ energy xs < 2*cross xs := by
-- BEGIN_PROOF:threshold
  have h := scale xs 1
  grind
-- END_PROOF:threshold

theorem errors (x y d : Rat) :
    (x-y)-d = (x-d)-y ∧ (x-y)+d = (x+d)-y := by
-- BEGIN_PROOF:errors
  grind
-- END_PROOF:errors

theorem squares (a b c d : Rat) (h : b = a-d) (g : c = a+d) :
    b*b = a*a-2*a*d+d*d ∧ c*c = a*a+2*a*d+d*d ∧
    a*a-b*b = 2*a*d-d*d := by
-- BEGIN_PROOF:squares
  grind
-- END_PROOF:squares

end Monitor
#print axioms Monitor.cancel
#print axioms Monitor.scale
#print axioms Monitor.projection
#print axioms Monitor.threshold
#print axioms Monitor.errors
#print axioms Monitor.squares
