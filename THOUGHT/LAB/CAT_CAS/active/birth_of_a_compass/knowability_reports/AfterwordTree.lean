/-
FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
-/
import Std
set_option autoImplicit false
namespace AfterwordTree

inductive Policy (Q : Type) where
  | done (out : Bool)
  | ask (q : Q) (yes no : Policy Q)

variable {Q : Type}

def run (bit : Q → Bool) : Policy Q → Bool
  | .done b => b
  | .ask q l r => if bit q then run bit l else run bit r

def depth : Policy Q → Nat
  | .done _ => 0
  | .ask _ l r => (max (depth l) (depth r)).succ

def nodes : Policy Q → List Q
  | .done _ => []
  | .ask q l r => q :: (nodes l ++ nodes r)

theorem capacity (t : Policy Q) : (nodes t).length + 1 ≤ 2 ^ depth t := by
-- BEGIN_PROOF:capacity
  induction t with
  | done => simp [depth, nodes]
  | ask q l r hl hr =>
    have a := Nat.le_trans hl (Nat.pow_le_pow_right (by decide) (Nat.le_max_left (depth l) (depth r)))
    have b := Nat.le_trans hr (Nat.pow_le_pow_right (by decide) (Nat.le_max_right (depth l) (depth r)))
    simp only [depth, nodes, List.length_cons, List.length_append, Nat.pow_succ]
    omega
-- END_PROOF:capacity

theorem agree (x y : Q → Bool) (t : Policy Q)
    (same : ∀ q ∈ nodes t, x q = y q) : run x t = run y t := by
-- BEGIN_PROOF:agree
  induction t with
  | done => rfl
  | ask q l r hl hr =>
    have a := hl (fun u h => same u (by simp [nodes,h]))
    have b := hr (fun u h => same u (by simp [nodes,h]))
    have c := same q (by simp [nodes])
    simp only [run, a, b, c]
-- END_PROOF:agree

-- Inside each class there is a pair requiring different outputs.
-- A question able to separate that pair has a unique class owner.
theorem search {C : Type} (classes : List C) (unique : classes.Nodup)
    (owner : Q → C) (t : Policy Q) (x y : C → Q → Bool)
    (required : ∀ c ∈ classes, run (x c) t ≠ run (y c) t)
    (privateQ : ∀ c ∈ classes, ∀ q, x c q ≠ y c q → owner q = c) :
    classes.length + 1 ≤ 2 ^ depth t := by
-- BEGIN_PROOF:search
  have sub : classes ⊆ (nodes t).map owner := by
    intro c hc
    apply Classical.byContradiction
    intro missing
    apply required c hc
    apply agree
    intro q mem
    apply Classical.byContradiction
    intro diff
    exact missing (List.mem_map.mpr ⟨q, mem, privateQ c hc q diff⟩)
  have h := unique.length_le_of_subset sub
  rw [List.length_map] at h
  exact Nat.le_trans (Nat.succ_le_succ h) (capacity t)
-- END_PROOF:search

end AfterwordTree
#print axioms AfterwordTree.capacity
#print axioms AfterwordTree.agree
#print axioms AfterwordTree.search
