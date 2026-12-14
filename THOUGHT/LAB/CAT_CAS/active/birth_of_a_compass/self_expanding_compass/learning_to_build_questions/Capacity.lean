/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
-/
import Std
set_option autoImplicit false
namespace Combine

def pairs (n : Nat) := n * (n - 1) / 2

-- A miss means empty or both elements outside the pool.
def miss (size k : Nat) := 1 + pairs (size - k)

theorem six : (List.range 7).all (fun k =>
    decide (8 < miss 6 k ∨ 8 < 16 - miss 6 k)) = true := by
-- BEGIN_PROOF:six
  decide
-- END_PROOF:six

-- The descendant with the larger reply class cannot have a
-- unique terminal history for every row when there are 3 bits left.
theorem impossible (k : Nat) (bound : k ≤ 6)
    (no : miss 6 k ≤ 2^3) (yes : 16 - miss 6 k ≤ 2^3) : False := by
-- BEGIN_PROOF:impossible
  have hk : k ∈ List.range 7 := List.mem_range.mpr (by omega)
  have h : 8 < miss 6 k ∨ 8 < 16 - miss 6 k := of_decide_eq_true (List.all_eq_true.mp six k hk)
  omega
-- END_PROOF:impossible

-- A negative first singleton on seven taps leaves precisely a
-- six-tap instance. Testing the excluded tap again is a null test.
theorem sevenAtoms (k : Nat) (bound : k ≤ 6)
    (no : miss 6 k ≤ 2^3) (yes : miss 7 1 - miss 6 k ≤ 2^3) : False := by
-- BEGIN_PROOF:sevenAtoms
  exact impossible k bound no yes
-- END_PROOF:sevenAtoms

def bit (word tap : Nat) := word / 2^tap % 2 == 1
def observed (buttons pair : Nat) := (List.range 7).any
  (fun i => bit buttons i && bit pair i)

inductive Plan where
  | stop (row : Nat)
  | buy (word : Nat) (left right : Plan)

def follows : Plan → Nat → Nat × Nat
  | .stop row, _ => (row, 0)
  | .buy w l r, h =>
    let p := if observed w h then follows r h else follows l h
    (p.1, p.2+1)

def census := 0 :: (List.range 7).flatMap fun i =>
  ((List.range 7).filter (fun j => i < j)).map (fun j => 2^i+2^j)

open Plan
def policy :=
  buy 3
    (buy 4
      (buy 8 (buy 16 (buy 32 (stop 0) (stop 21)) (buy 32 (stop 20) (stop 19)))
             (buy 16 (buy 32 (stop 18) (stop 17)) (stop 16)))
      (buy 24 (buy 32 (stop 15) (stop 14)) (buy 8 (stop 13) (stop 12))))
    (buy 1
      (buy 12 (buy 16 (buy 32 (stop 11) (stop 10)) (stop 9)) (buy 4 (stop 8) (stop 7)))
      (buy 14 (buy 16 (buy 32 (stop 6) (stop 5)) (stop 4))
              (buy 2 (buy 4 (stop 3) (stop 2)) (stop 1))))

theorem remedy : census.length = 22 ∧
    (census.zipIdx.all (fun x =>
      let p := follows policy x.1
      decide (p.1 = x.2 ∧ p.2 ≤ 5))) = true ∧
    (census.map (fun x => (follows policy x).2)).sum = 100 := by
-- BEGIN_PROOF:remedy
  decide
-- END_PROOF:remedy

#print axioms six
#print axioms impossible
#print axioms sevenAtoms
#print axioms remedy
end Combine
