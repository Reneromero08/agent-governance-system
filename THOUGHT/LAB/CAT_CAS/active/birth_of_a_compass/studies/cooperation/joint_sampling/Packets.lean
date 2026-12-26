/-
The denominator of the likelihood on each menu is common to both
populations. We include an empty menu to represent a stopped observer.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 12000000
set_option maxRecDepth 8192
namespace Packets

def even : List Nat := [0,3,5,6]
def odd : List Nat := [1,2,4,7]

def one (row menu reply i : Nat) : Nat :=
  if !menu.testBit i then (if reply.testBit i then 0 else 1)
  else if row.testBit i then (if reply.testBit i then 0 else 256)
  else if reply.testBit i then 175 else 81

def likelihood (population : List Nat) (menu reply : Nat) : Nat :=
  (population.map fun r => one r menu reply 0 * one r menu reply 1 * one r menu reply 2).sum

theorem noise : 3^4 = 81 ∧ 4^4 - 3^4 = 175 := by decide

theorem partial_law :
    ∀ m : Fin 7, ∀ r : Fin 8, likelihood even m.val r.val = likelihood odd m.val r.val :=
  by decide +kernel

theorem all_three : likelihood even 7 7 = 175^3 ∧ likelihood odd 7 7 = 0 := by decide +kernel

abbrev Reply := Fin 8
abbrev Rule := List Reply → Fin 7

def trace (p : List Nat) (ask : Rule) (h : List Reply) : List Reply → Nat
  | [] => 1
  | r :: rs => likelihood p (ask h).val r.val * trace p ask (r :: h) rs

theorem adaptive (ask : Rule) (past future : List Reply) :
    trace even ask past future = trace odd ask past future := by
  induction future generalizing past with
  | nil => rfl
  | cons r rs ih =>
    rw [trace, trace, partial_law, ih]

-- A fresh hidden panel, with one attempt at each of B and C.
-- Each supplied pair lists the two bit masks of losing reply paths.
def eBC : List (Nat × Nat) := [(36,36),(0,6),(6,0),(0,0)]
def oBC : List (Nat × Nat) := [(6,96),(0,36),(36,0),(0,0)]

def joint (p : List (Nat × Nat)) (delta : Nat) : Nat :=
  (p.map fun row => ((List.range 8).filter fun u =>
    row.1.testBit u && row.2.testBit (u ^^^ delta)).length).sum

def independent (p : List (Nat × Nat)) :=
  ((List.range 8).map (joint p)).sum

theorem equal_independent : independent eBC = 4 ∧ independent oBC = 4 := by decide +kernel
theorem same_seed : joint eBC 0 = 2 ∧ joint oBC 0 = 0 := by decide +kernel
theorem flip_last : joint eBC 4 = 0 ∧ joint oBC 4 = 2 := by decide +kernel

end Packets

#print axioms Packets.noise
#print axioms Packets.partial_law
#print axioms Packets.all_three
#print axioms Packets.adaptive
#print axioms Packets.equal_independent
#print axioms Packets.same_seed
#print axioms Packets.flip_last
