/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
-/
import Std
set_option autoImplicit false
namespace UnionRule

-- Strategy 0 is the parent, 1 the wider search, 2 the alternate generator.
-- Inputs are guarantee bits. Only two bits need to be inspected online.
def chosen (a b c : Bool) : Bool :=
  if a then a else if c then c else b

theorem union (a b c : Bool) : chosen a b c = (a || b || c) := by
-- BEGIN_PROOF:union
  cases a <;> cases c <;> simp [chosen]
-- END_PROOF:union

-- Work k v w represents a partial inspection with k remaining probes,
-- v units of target reply volume, and w internal proposal calls.
-- Unvisited siblings and early exits may be modelled as stops.
inductive Work : Nat → Nat → Nat → Prop
  | stop (k v : Nat) : Work k v 0
  | query {k u v a b : Nat} : 1 ≤ u+v → Work k u a → Work k v b →
      Work (k+1) (u+v) (1+a+b)

theorem limit {k v w : Nat} (tree : Work k v w) : w ≤ k*v := by
-- BEGIN_PROOF:limit
  induction tree with
  | stop => exact Nat.zero_le _
  | query pos _ _ left right =>
    rw [Nat.succ_mul,Nat.mul_add]
    omega
-- END_PROOF:limit

theorem both {k v a b : Nat} (left : Work k v a) (right : Work k v b) :
    a+b ≤ 2*(k*v) := by
-- BEGIN_PROOF:both
  have h := limit left
  have g := limit right
  omega
-- END_PROOF:both

#print axioms union
#print axioms limit
#print axioms both
end UnionRule
