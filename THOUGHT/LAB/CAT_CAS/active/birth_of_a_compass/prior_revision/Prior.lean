/-
Paired sensors and exact learning arithmetic.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Prior.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Prior

def mix (w total base : Nat) := 31*128*w + total*base

-- The 96 translations have base weight one, the independent model 32.
theorem refresh_mass (t : Nat) :
    mix t t (96 + 32) = 32*128*t := by
-- BEGIN_PROOF:refresh_mass
  unfold mix
  omega
-- END_PROOF:refresh_mass

theorem refresh_share (w t b : Nat) (hw : w <= t) (hb : b <= 128) :
    mix w t b + mix (t - w) t (128 - b) = 32*128*t := by
  unfold mix
  rw [Nat.mul_sub_left_distrib t 128 b]
  have : t*b <= t*128 := Nat.mul_le_mul_left _ hb
  omega

-- Average multiplier for opposite signs is the fallback multiplier.
theorem likelihood (w : Nat) : 127*w + w = 2*(64*w) := by omega

-- The most disputed binary mean maximizes the current probability of
-- disagreement between two independent draws from that predictive law.
theorem gain (a b d : Int)
    (h : (2*a-d)*(2*a-d) <= (2*b-d)*(2*b-d)) :
    b*(d-b) <= a*(d-a) := by
  grind

variable {S : Type} (ask : Nat -> S -> Nat)
    (update : Nat -> S -> Nat -> S) (left right : Nat -> Nat -> Nat)

def run (ask : Nat -> S -> Nat) (update : Nat -> S -> Nat -> S) (answer : Nat -> Nat -> Nat) (s : S) : Nat -> S
  | 0 => s
  | i+1 =>
    let prev := run ask update answer s i
    update i prev (answer i (ask i prev))

theorem matched_step (i : Nat) (a b : S) (h : a = b)
    (obs : left i (ask i a) = right i (ask i a)) :
    update i a (left i (ask i a)) = update i b (right i (ask i b)) := by
-- BEGIN_PROOF:matched_step
  rw [obs, h]
-- END_PROOF:matched_step

-- Include the common public measurements in the step-indexed ask and update.
-- Equality is required only on the realized path of the left world.
theorem matched_history (s : S) (n : Nat)
    (obs : forall i, i < n ->
      left i (ask i (run ask update left s i)) =
      right i (ask i (run ask update left s i))) :
    run ask update left s n = run ask update right s n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [run]
    exact matched_step ask update left right n _ _
      (ih (fun i hi => obs i (by omega))) (obs n (by omega))

-- At any changed position, the average squared loss for a shared prediction
-- is at least one quarter. The denominator cancels after multiplying through.
theorem paired_error (a d : Int) :
    d*d <= 2*(a*a + (d-a)*(d-a)) := by
  have h : 0 <= (2*a-d)*(2*a-d) := by
    by_cases h : 0 <= 2*a-d
    case pos => exact Int.mul_nonneg h h
    case neg =>
      have hn : 0 <= -(2*a-d) := by omega
      have h2 := Int.mul_nonneg hn hn
      grind
  grind

theorem one_wrong (call label : Bool) :
    (if call == label then 0 else 1) + (if call == (!label) then 0 else 1) = 1 := by
  cases call <;> cases label <;> rfl

theorem uniform_hit (changed unchanged : Nat)
    (flips : changed = 4+4) (allSites : changed+unchanged = 16) :
    2*changed = changed+unchanged := by omega

end Prior

#print axioms Prior.refresh_mass
#print axioms Prior.refresh_share
#print axioms Prior.likelihood
#print axioms Prior.gain
#print axioms Prior.matched_step
#print axioms Prior.matched_history
#print axioms Prior.paired_error
#print axioms Prior.one_wrong
#print axioms Prior.uniform_hit
