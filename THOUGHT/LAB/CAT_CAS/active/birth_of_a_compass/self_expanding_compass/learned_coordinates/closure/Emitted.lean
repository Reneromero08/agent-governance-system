/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
-/
import Std
set_option autoImplicit false
namespace Closure

-- The certifier replaces just this natural number with the checkpoint output.
def program : Nat := 26214
def op (a b c d : Bool) : Bool :=
  program.testBit (a.toNat + 2*b.toNat + 4*c.toNat + 8*d.toNat)

-- A local law sufficient for arbitrary parity checks, including an empty row.
-- The last two inputs are unrestricted context at each position.
set_option maxHeartbeats 1000000 in
theorem law :
    op false false false false = false ∧
    ∀ a b c d r s : Bool,
      Bool.xor (op a b c d) (op r s false false) =
      op (Bool.xor a r) (Bool.xor b s) false false := by
-- BEGIN_PROOF:law
  decide
-- END_PROOF:law

abbrev Word := Nat → Bool
def parity (x : Word) : List Nat → Bool
  | [] => false
  | i :: rest => Bool.xor (x i) (parity x rest)

def applyRule (x y c d : Word) : Word := fun i => op (x i) (y i) (c i) (d i)

theorem fold (x y c d : Word) (row : List Nat) :
    parity (applyRule x y c d) row = op (parity x row) (parity y row) false false := by
-- BEGIN_PROOF:fold
  induction row with
  | nil => exact law.1.symm
  | cons j rest ih =>
    rw [parity, ih, parity, parity]
    exact law.2 _ _ _ _ _ _
-- END_PROOF:fold

def Cancels (checks : List (List Nat)) (x : Word) : Prop :=
  ∀ row ∈ checks, parity x row = false

theorem preserves (checks : List (List Nat)) (x y c d : Word)
    (hx : Cancels checks x) (hy : Cancels checks y) :
    Cancels checks (applyRule x y c d) := by
-- BEGIN_PROOF:preserves
  intro row h
  rw [fold, hx row h, hy row h]
  exact law.1
-- END_PROOF:preserves

-- 'solutions' denotes all nonempty stable words. Its length is supplied
-- by the nullity oracle. This proof does not certify that implementation.
theorem complete {α : Type} [DecidableEq α] (found solutions : List α) (dim : Nat)
    (valid : found ⊆ solutions) (distinct : found.Nodup)
    (count : found.length + 1 = 2 ^ dim) (rank : solutions.length + 1 = 2 ^ dim)
    (x : α) : x ∈ found ↔ x ∈ solutions := by
-- BEGIN_PROOF:complete
  refine ⟨fun h => valid h, ?_⟩
  intro hx
  by_cases miss : x ∈ found
  · exact miss
  exfalso
  have nd : (x :: found).Nodup := List.nodup_cons.mpr ⟨miss, distinct⟩
  have sub : x :: found ⊆ solutions := by
    intro z hz
    rcases List.mem_cons.mp hz with h | h
    · exact h.symm ▸ hx
    · exact valid h
  have le := nd.length_le_of_subset sub
  rw [List.length_cons] at le
  omega
-- END_PROOF:complete

def Minimal {α : Type} (less : α → α → Prop) (xs : List α) (x : α) : Prop :=
  x ∈ xs ∧ ∀ y ∈ xs, ¬ less y x

theorem minimal {α : Type} [DecidableEq α] (less : α → α → Prop) (found solutions : List α) (dim : Nat)
    (valid : found ⊆ solutions) (distinct : found.Nodup)
    (count : found.length + 1 = 2 ^ dim) (rank : solutions.length + 1 = 2 ^ dim)
    (x : α) : Minimal less found x ↔ Minimal less solutions x := by
-- BEGIN_PROOF:minimal
  have eq := complete found solutions dim valid distinct count rank
  simp only [Minimal, eq]
-- END_PROOF:minimal

#print axioms Closure.law
#print axioms Closure.fold
#print axioms Closure.preserves
#print axioms Closure.complete
#print axioms Closure.minimal
end Closure
