/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
-/
import Std
set_option autoImplicit false
namespace SensorGrowth

def count : List Bool → Nat
  | [] => 0
  | h :: xs => h.toNat + count xs

def run (step : Nat → Bool → Nat) : List Bool → Nat → Nat
  | [], a => a
  | h :: xs, a => run step xs (step a h)

def toggle (a : Nat) (h : Bool) := if h then 1-a else a
def clipped (a : Nat) (h : Bool) := if h then min (a+1) 2 else a

theorem parity (xs : List Bool) (a : Nat) (ha : a < 2) :
    run toggle xs a = (a+count xs)%2 := by
-- BEGIN_PROOF:parity
  induction xs generalizing a with
  | nil => simp [run,count,Nat.mod_eq_of_lt ha]
  | cons h xs ih =>
    have u : toggle a h < 2 := by unfold toggle; split <;> omega
    rw [run,ih _ u,count]
    cases h <;> simp [toggle] <;> omega
-- END_PROOF:parity

theorem cap (xs : List Bool) (a : Nat) (ha : a ≤ 2) :
    run clipped xs a = min (a+count xs) 2 := by
-- BEGIN_PROOF:cap
  induction xs generalizing a with
  | nil => simp [run,count,Nat.min_eq_left ha]
  | cons h xs ih =>
    have u : clipped a h ≤ 2 := by unfold clipped; split <;> omega
    rw [run,ih _ u,count]
    cases h <;> simp [clipped] <;> omega
-- END_PROOF:cap

theorem exactOne (xs : List Bool) : run clipped xs 0 = 1 ↔ count xs = 1 := by
-- BEGIN_PROOF:exactOne
  rw [cap xs 0 (by decide)]
  omega
-- END_PROOF:exactOne

-- Start after one miss so all four words have positive length.
-- Zero, one, two and three hits give these outputs.
theorem third (next : Bool → Bool) (accept : Bool → Bool) (a : Bool)
    (h0 : accept a = false) (h1 : accept (next a) = true)
    (h2 : accept (next (next a)) = false) :
    accept (next (next (next a))) = true := by
-- BEGIN_PROOF:third
  have different : a ≠ next a := fun e => by
    rw [←e] at h1
    simp [h0] at h1
  have apart : next (next a) ≠ next a := fun e => by
    rw [e] at h2
    simp [h1] at h2
  have eq : next (next a) = a := by
    revert apart
    generalize next (next a) = b
    revert different
    generalize next a = c
    cases a <;> cases b <;> cases c <;> decide
  rw [eq,h1]
-- END_PROOF:third

#print axioms parity
#print axioms cap
#print axioms exactOne
#print axioms third
end SensorGrowth
