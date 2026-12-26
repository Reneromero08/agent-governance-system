/-
Evaluate the complete answer trees. The three first actions are
also available on the last panel. One middle column is available.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192
namespace Families

abbrev Matrix := List (List Nat)
def first : List Nat := [15,51,85]
def together : List Nat := [23,43,60,90,102,105]
def overlap : List Nat := [30,45,54,57,86,89]
def exclusive : List Nat := [53,29,27,60,90,102]

def branch (f : Nat → Nat) (mask col : Nat) :=
  f (mask &&& col) + f (mask &&& (255 ^^^ col))

def terminal (mask : Nat) := if mask = 0 then 0 else 1

def last (mask : Nat) :=
  first.foldl (fun v c => Nat.max v (branch terminal mask c)) 0

def table (worlds : List Nat) : Matrix :=
  worlds.map (fun m => first.map (branch (fun g => branch last g m) 255))

def same : Matrix := [[6,6,6],[6,6,6],[8,8,8],[8,8,8],[8,8,8],[8,8,8]]
def pairs : Matrix := [[6,8,8],[6,8,8],[8,6,8],[8,6,8],[8,8,6],[8,8,6]]
def single : Matrix := [[8,6,6],[6,8,6],[6,6,8],[8,8,8],[8,8,8],[8,8,8]]

theorem together_eval : table together = same := by decide +kernel
theorem overlap_eval : table overlap = pairs := by decide +kernel
theorem exclusive_eval : table exclusive = single := by decide +kernel

def atSite (row : List Nat) (i : Nat) := row[i]?.getD 0
def histogram (t : Matrix) (i : Nat) : Nat × Nat :=
  let v := t.map (fun row => atSite row i)
  (v.count 6, v.count 8)

theorem identical :
    ∀ i : Fin 3, histogram (table together) i.val = (2,4) ∧
      histogram (table overlap) i.val = (2,4) ∧
      histogram (table exclusive) i.val = (2,4) := by
  rw [together_eval, overlap_eval, exclusive_eval]
  decide

def top (row actions : List Nat) :=
  actions.foldl (fun x i => Nat.max x (atSite row i)) 0

def total (t : Matrix) (actions : List Nat) :=
  (t.map (fun row => top row actions)).sum

-- Every nonempty subset of three actions, grouped by size.
def allScores (t : Matrix) : List Nat :=
  [[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2]].map (total t)

theorem all_equal : allScores (table together) = [44,44,44,44,44,44,44] := by
  rw [together_eval]
  decide

theorem bit_suffices : allScores (table overlap) = [44,44,44,48,48,48,48] := by
  rw [overlap_eval]
  decide

theorem third_action : allScores (table exclusive) = [44,44,44,46,46,46,48] := by
  rw [exclusive_eval]
  decide

def wins (row : List Nat) (i : Nat) := atSite row i == top row [0,1,2]

theorem local_agreement :
    (table overlap).all (fun r => (table overlap).all (fun s =>
      [0,1,2].any (fun i => wins r i && wins s i))) = true := by
  rw [overlap_eval]
  decide

theorem no_common :
    [0,1,2].any (fun i => (table overlap).all (fun r => wins r i)) = false := by
  rw [overlap_eval]
  decide

theorem every_bit :
    ∀ a b : Fin 3, total (table exclusive) [a.val,b.val] ≤ 46 := by
  rw [exclusive_eval]
  decide

def evenCols : List Nat := [23,30,54,86]
def oddCols : List Nat := [60,53,29,27]
def evenRows : Matrix := [[6,6,6],[6,8,8],[8,6,8],[8,8,6]]
def oddRows : Matrix := [[8,8,8],[8,6,6],[6,8,6],[6,6,8]]

theorem balanced_eval :
    table evenCols = evenRows ∧ table oddCols = oddRows := by decide +kernel

def frequencies (rows : Matrix) (i j : Nat) :=
  [6,8].map fun x => [6,8].map fun y =>
    (rows.filter fun row => atSite row i == x && atSite row j == y).length

theorem pair_laws :
    ∀ i j : Fin 3, i ≠ j →
      frequencies (table evenCols) i.val j.val = [[1,1],[1,1]] ∧
      frequencies (table oddCols) i.val j.val = [[1,1],[1,1]] := by
  rw [balanced_eval.1, balanced_eval.2]
  decide

theorem third_price :
    allScores (table evenCols) = [28,28,28,30,30,30,30] ∧
    allScores (table oddCols) = [28,28,28,30,30,30,32] := by
  rw [balanced_eval.1, balanced_eval.2]
  decide

end Families

#print axioms Families.together_eval
#print axioms Families.overlap_eval
#print axioms Families.exclusive_eval
#print axioms Families.identical
#print axioms Families.all_equal
#print axioms Families.bit_suffices
#print axioms Families.third_action
#print axioms Families.local_agreement
#print axioms Families.no_common
#print axioms Families.every_bit
#print axioms Families.balanced_eval
#print axioms Families.pair_laws
#print axioms Families.third_price
