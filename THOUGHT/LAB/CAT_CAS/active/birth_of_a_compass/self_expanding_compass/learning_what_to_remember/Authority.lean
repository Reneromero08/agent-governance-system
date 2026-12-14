/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
-/
import Std
set_option autoImplicit false
namespace Authority

-- Fitted trigger, followed by the two fitted choices. Zero runs the
-- original policy. Two requests the inherited conditional generator.
def change (has : Bool) (cost k : Nat) : Bool := !has || decide (2^k < cost)
def action (has : Bool) (cost k : Nat) : Nat :=
  if change has cost k then (if has then 0 else 2) else 0

theorem locked (cost k : Nat) (fits : cost ≤ 2^k) :
    change true cost k = false := by
-- BEGIN_PROOF:locked
  simp [change,Nat.not_lt_of_ge fits]
-- END_PROOF:locked

theorem keep (cost k : Nat) : action true cost k = 0 := by
-- BEGIN_PROOF:keep
  simp [action]
-- END_PROOF:keep

theorem release (cost k : Nat) : action false cost k = 2 := by
-- BEGIN_PROOF:release
  simp [action,change]
-- END_PROOF:release

-- State includes the surviving family, exclusions and horizon.
-- Fix a real target and a possible stream of replies. Advancing
-- consumes a matched reading or one of the remaining inversions.
variable {S : Type}

def run (policy : S → Nat) (advance : S → Nat → Bool → S) :
    S → List Bool → List Nat × S
  | s, [] => ([],s)
  | s, z::zs =>
    let q := policy s
    let rest := run policy advance (advance s q z) zs
    (q::rest.1,rest.2)

inductive Possible (has : S → Bool) (policy : S → Nat)
    (advance : S → Nat → Bool → S) : S → List Bool → Prop
  | stop (s : S) : Possible has policy advance s []
  | read {s : S} {z : Bool} {zs : List Bool} : has s = true →
      Possible has policy advance (advance s (policy s) z) zs →
      Possible has policy advance s (z::zs)

def revised (has : S → Bool) (cost budget base other : S → Nat) (s : S) : Nat :=
  if action (has s) (cost s) (budget s) = 0 then base s else other s

theorem trace (has : S → Bool) (cost budget base other : S → Nat)
    (advance : S → Nat → Bool → S) (s : S) (zs : List Bool)
    (target : Possible has base advance s zs) :
    run (revised has cost budget base other) advance s zs =
    run base advance s zs := by
-- BEGIN_PROOF:trace
  induction target with
  | stop => simp [run]
  | @read s z zs small ok ih =>
    have step : revised has cost budget base other s = base s := by
      simp [revised,small,keep]
    simp only [run,step,ih]
-- END_PROOF:trace

#print axioms locked
#print axioms keep
#print axioms release
#print axioms trace
end Authority
