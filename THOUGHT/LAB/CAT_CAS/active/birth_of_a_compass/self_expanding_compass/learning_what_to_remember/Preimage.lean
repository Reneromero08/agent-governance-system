/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
-/
import Std
set_option autoImplicit false
namespace Preimage

-- Each path is one question, with the learned terminal relation
-- precomputed at leaves. The implementation shares equal subtrees.
inductive Tree where
  | leaf (wanted : Bool)
  | node (left right : Tree)

def count : Tree → Nat
  | .leaf b => if b then 1 else 0
  | .node l r => count l + count r

def rank : Tree → List Bool → Option Nat
  | .leaf true, [] => some 0
  | .node l _, false::path => rank l path
  | .node l r, true::path => (rank r path).map (fun j => count l + j)
  | _, _ => none

def select : Tree → Nat → List Bool
  | .leaf _, _ => []
  | .node l r, i => if i < count l then false::select l i
                    else true::select r (i-count l)

theorem splitCount (l r a b : Nat) (ha : a ≤ l) (hb : b ≤ r) :
    (l+r)-(a+b) = (l-a)+(r-b) := by
-- BEGIN_PROOF:splitCount
  omega
-- END_PROOF:splitCount

theorem unrank (t : Tree) (i : Nat) (h : i < count t) :
    rank t (select t i) = some i := by
-- BEGIN_PROOF:unrank
  induction t generalizing i with
  | leaf b =>
    cases b
    · simp [count] at h
    · have : i = 0 := by simp [count] at h; omega
      simp [select,rank,this]
  | node l r left right =>
    simp only [count] at h
    rw [select]
    split
    · exact left i (by omega)
    · simp only [rank,right (i - count l) (by omega),Option.map_some]
      congr 1
      omega
-- END_PROOF:unrank

theorem distinct (t : Tree) (i j : Nat) (a : i < count t) (b : j < count t)
    (eq : select t i = select t j) : i = j := by
-- BEGIN_PROOF:distinct
  have h := unrank t i a
  rw [eq,unrank t j b] at h
  exact Option.some.inj h.symm
-- END_PROOF:distinct

theorem noQuestion (t : Tree) (empty : count t = 0) (path : List Bool) :
    rank t path = none := by
-- BEGIN_PROOF:noQuestion
  induction t generalizing path with
  | leaf b =>
    cases b
    · cases path <;> simp [rank]
    · simp [count] at empty
  | node l r left right =>
    simp only [count] at empty
    cases path with
    | nil => simp [rank]
    | cons b path =>
      cases b <;> simp [rank,left (by omega),right (by omega)]
-- END_PROOF:noQuestion

-- Every future mismatch to the rival is a disagreement or an
-- inversion. D and E bound those counts on this actual device.
theorem persists (m d e D E r : Nat) (union : m ≤ d+e)
    (different : d ≤ D) (flips : e ≤ E) (slack : D+E ≤ r) : m ≤ r := by
-- BEGIN_PROOF:persists
  omega
-- END_PROOF:persists

#print axioms splitCount
#print axioms unrank
#print axioms distinct
#print axioms noQuestion
#print axioms persists
end Preimage
