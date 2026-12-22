/-
FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B alloy_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
-/
import Std
set_option autoImplicit false

namespace Alloy
abbrev Meter := Nat → Nat → Nat → Bool
abbrev Cuts := Nat → Prop

def blind (s : Cuts) (a b : Meter) : Prop :=
  ∀ i j k, i < j → j < k → s i → s j → s k → a i j k = b i j k

def consume (s : Cuts) (j : Nat) : Cuts := fun i => s i ∧ i ≠ j

inductive Plan where
  | endWith (guess : Nat)
  | fuse (i j k : Nat) (yes no : Plan)

-- Allow every surviving triple, even if extra intervening cuts remain.
-- This is a strict relaxation of physical access.
def fits (s : Cuts) : Plan → Prop
  | .endWith _ => True
  | .fuse i j k yes no =>
    i < j ∧ j < k ∧ s i ∧ s j ∧ s k ∧
    fits (consume s j) yes ∧ fits (consume s j) no

def run (a : Meter) : Plan → Nat
  | .endWith guess => guess
  | .fuse i j k yes no => if a i j k then run a yes else run a no

theorem persists (s : Cuts) (a b : Meter) (h : blind s a b) (drop : Nat) :
    blind (consume s drop) a b := by
-- BEGIN_PROOF:persists
  intro i j k ij jk si sj sk
  exact h i j k ij jk si.1 sj.1 sk.1
-- END_PROOF:persists

theorem obstruction (s : Cuts) (a b : Meter) (h : blind s a b)
    (p : Plan) (ok : fits s p) : run a p = run b p := by
-- BEGIN_PROOF:obstruction
  induction p generalizing s with
  | endWith guess => rfl
  | fuse i j k yes no hy hn =>
    simp only [fits] at ok
    obtain ⟨ij,jk,si,sj,sk,y,n⟩ := ok
    have rest := persists s a b h j
    simp only [run, h i j k ij jk si sj sk, hy _ rest y, hn _ rest n]
-- END_PROOF:obstruction

#print axioms persists
#print axioms obstruction
end Alloy
