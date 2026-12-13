/-
Eight eligible rows, one bit per row in each column. A row must agree
three more times. Each outcome halves the space of fair sign strings.
The continuation may choose a different site for every observed bit.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 15000000
set_option maxRecDepth 8192
namespace Limit

def first : List Nat := [136,234,218,137,116,4,134,55,192,100,93,201,115,59,191,55]
def red : List Nat := [138,100,18,135,230,137,128,155,61,114,117,191,126,64,201,125]
def blue : List Nat := [183,67,4,63,168,192,201,158,54,52,115,191,217,72,64,239]
def last : List Nat := [226,165,23,28,64,234,155,141,36,59,254,83,88,84,173,227]

def branch (f : Nat → Nat) (alive col : Nat) : Nat :=
  f (alive &&& col) + f (alive &&& (255 ^^^ col))

def choose (f : Nat → Nat) (cols : List Nat) (alive : Nat) : Nat :=
  cols.foldl (fun best col => Nat.max best (branch f alive col)) 0

def terminal (alive : Nat) := if alive = 0 then 0 else 1

def values (middle : List Nat) : List Nat :=
  first.map (branch (choose (choose terminal last) middle) 255)

def redScores : List Nat := [6,7,7,7,7,5,7,7,6,7,7,8,7,7,5,7]
def blueScores : List Nat := [6,7,7,7,8,5,7,7,6,7,7,7,7,7,5,7]

theorem red_eval : values red = redScores := by decide +kernel
theorem blue_eval : values blue = blueScores := by decide +kernel

def score (cols : List Nat) (j : Fin 16) := cols[j.val]?.getD 0

theorem opposite :
    ∀ j : Fin 16, (score (values red) j = 8 ↔ j.val = 11) ∧
                  (score (values blue) j = 8 ↔ j.val = 4) := by
  rw [red_eval, blue_eval]
  decide

theorem shared :
    ∀ j : Fin 16, score (values red) j + score (values blue) j ≤ 15 := by
  rw [red_eval, blue_eval]
  decide

theorem sharp : score (values red) 4 + score (values blue) 4 = 15 ∧
    score (values red) 11 + score (values blue) 4 = 16 := by
  rw [red_eval, blue_eval]
  decide

theorem randomized (choices : List (Fin 16)) :
    (choices.map (fun j => score (values red) j + score (values blue) j)).sum ≤
      choices.length * 15 := by
  induction choices with
  | nil => decide
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    have h := shared j
    omega

end Limit

#print axioms Limit.red_eval
#print axioms Limit.blue_eval
#print axioms Limit.opposite
#print axioms Limit.shared
#print axioms Limit.sharp
#print axioms Limit.randomized
