/-
FRAME: readout
OFF-FRAME: complete prediction from anonymous machine checkpoints
CARRIER: catalytic_tape
REPRO: python3 -B rivet_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving the cost of certifying a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software services with a supplied checkpoint comparator
-/
import Std
set_option autoImplicit false
namespace Rivet

-- Classes, production rows (including constants), positive observations.
-- Determinism merges output classes only while deleting a duplicate row.
inductive Build : Nat → Nat → Nat → Prop
  | empty : Build 0 0 0
  | term {v e p} : Build v e p → Build (v+1) (e+1) p
  | agree {v e p} : Build (v+1) e p → Build v e (p+1)
  | repeated {v e p} : Build v e p → Build v e (p+1)
  | force {v e p} : Build (v+1) (e+1) p → Build v e p
  | drop {v e p} : Build v (e+1) p → Build v e p

theorem count {v e p : Nat} (receipt : Build v e p) : e ≤ v + p := by
-- BEGIN_PROOF:count
  induction receipt <;> omega
-- END_PROOF:count

-- Choose one positive-arity operation; the others contribute a
-- nondecreasing number of rows as the number of states increases.
theorem growth (n v d : Nat) (reachable : 1 ≤ n) (more : n ≤ v) :
    v + n^(d+1) ≤ n + v^(d+1) := by
-- BEGIN_PROOF:growth
  induction d with
  | zero => simp; omega
  | succ d ih =>
    have pos : 1 ≤ n^(d+1) := Nat.one_le_pow (d+1) n reachable
    have mono : n^(d+1) ≤ v^(d+1) := by omega
    have a := Nat.mul_le_mul_left v mono
    have b := Nat.mul_le_mul_left (v-n) pos
    have split : v * n^(d+1) = n * n^(d+1) + (v-n) * n^(d+1) := by
      rw [← Nat.add_mul, Nat.add_sub_of_le more]
    rw [Nat.pow_succ n (d+1), Nat.pow_succ v (d+1),
        Nat.mul_comm _ n, Nat.mul_comm _ v]
    simp at b
    omega
-- END_PROOF:growth

theorem floor (n v p d other small : Nat)
    (receipt : Build v (v^(d+1) + other) p)
    (positive : 1 ≤ n) (cover : n ≤ v) (rest : small ≤ other) :
    n^(d+1) + small ≤ n + p := by
-- BEGIN_PROOF:floor
  have := count receipt
  have := growth n v d positive cover
  omega
-- END_PROOF:floor

-- In the absence of an external state bound, an unfilled operation
-- can be directed into an extra state with either terminal bit.
variable {S A : Type}
def extend (law : A → Option S) (op : A) := law op

theorem escape (law : A → Option S) (lamp : S → Bool) (x : A)
    (absent : law x = none) :
    ∃ a b : Option S → Bool, (∀ s, a (some s) = lamp s ∧ b (some s) = lamp s) ∧
       a (extend law x) ≠ b (extend law x) := by
-- BEGIN_PROOF:escape
  refine ⟨fun s => (s.map lamp).getD false, fun s => (s.map lamp).getD true, ?_, ?_⟩
  · intro s; exact ⟨rfl,rfl⟩
  · simp [extend,absent]
-- END_PROOF:escape

-- One context step preserves an observed separation.
theorem propagate (f : S → S) (q : S → Bool) (x y : S)
    (w : q (f x) ≠ q (f y)) : (q ∘ f) x ≠ (q ∘ f) y := by
-- BEGIN_PROOF:propagate
  exact w
-- END_PROOF:propagate

end Rivet
#print axioms Rivet.count
#print axioms Rivet.growth
#print axioms Rivet.floor
#print axioms Rivet.escape
#print axioms Rivet.propagate
