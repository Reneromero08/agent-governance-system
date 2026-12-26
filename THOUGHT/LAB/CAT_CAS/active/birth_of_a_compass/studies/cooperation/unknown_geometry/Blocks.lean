import Hierarchy
/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blocks.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training

A block of 24 families has two possible wirings with the same local
frequencies. Even a noiseless oracle returning any one wiring bit
needs to inspect every block to determine the exact minimum stock.
-/
set_option autoImplicit false
namespace Relay
open Hierarchy Tree

abbrev Card := List Nat

def ahead : Card → Card → Bool
  | [], _ => true
  | _::_, [] => false
  | i::is, j::js => if i == j then ahead is js else decide (i < j)

def place {α : Type} (le : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y::ys => if le x y then x::y::ys else y :: place le x ys

def extend (n : Nat) (w : Card) : Card := place (fun a b => decide (a ≤ b)) (2*n) w

def cards : Tree → List Card
  | tip => [[1,1]]
  | fork a b => ((cards a).map (extend (size b)) ++
                 (cards b).map (extend (size a))).foldr (place ahead) []

def two := fork tip tip
def three := fork two tip
def four := fork two two

-- Five six-family trees. The block root joins two 12-family branches.
def aa := fork (fork three two) tip
def bb := fork (fork three tip) two
def cc := fork (fork four tip) tip
def dd := fork four two
def ee := fork three three

def block : Bool → Tree
  | false => fork (fork aa aa) (fork bb bb)
  | true => fork (fork cc cc) (fork dd ee)

set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
theorem indistinguishable : cards (block true) = cards (block false) := by
  rfl

theorem blockSize (x : Bool) : size (block x) = 24 := by cases x <;> rfl

theorem blockTwins (x : Bool) : twins (block x) = 8 + x.toNat := by cases x <;> rfl

theorem blockCards (x y : Bool) : cards (block x) = cards (block y) := by
  cases x <;> cases y
  · rfl
  · exact indistinguishable.symm
  · exact indistinguishable
  · rfl

abbrev Wiring := Nat → Bool

-- k indexes the last block. There are k+1 blocks.
def layout : Nat → Wiring → Tree
  | 0, x => block (x 0)
  | k+1, x => fork (layout k x) (block (x (k+1)))

def weight : Nat → Wiring → Nat
  | 0, x => (x 0).toNat
  | k+1, x => weight k x + (x (k+1)).toNat

theorem sites (k : Nat) (x : Wiring) : size (layout k x) = (k+1)*24 := by
  induction k with
  | zero => exact blockSize _
  | succ k ih => rw [layout, size, ih, blockSize]; omega

theorem sameCards (k : Nat) (x y : Wiring) : cards (layout k x) = cards (layout k y) := by
  induction k with
  | zero => exact blockCards _ _
  | succ k ih =>
    rw [layout, layout, cards, cards, blockSize, blockSize, sites, sites, ih,
        blockCards (x (k+1)) (y (k+1))]

theorem noCross (t : Tree) (v : Bool) : pair t (block v) = 0 := by
  cases t <;> cases v <;> rfl

theorem twinsTotal (k : Nat) (x : Wiring) : twins (layout k x) = (k+1)*8 + weight k x := by
  induction k with
  | zero => exact blockTwins _
  | succ k ih =>
    rw [layout, twins, noCross, ih, blockTwins, weight]
    omega

def fee (k f : Nat) (x : Wiring) := (k+1) * (24 * (2*f+1) + 8) + weight k x

theorem actualPrice (k f : Nat) (x : Wiring) : price (layout k x) f = fee k f x := by
  rw [price, sites, twinsTotal, fee, Nat.mul_add (k+1) (24 * (2*f+1)) 8,
      Nat.mul_assoc (k+1) 24 (2*f+1), Nat.add_assoc]

theorem stockLaw (k f : Nat) (x : Wiring) :
    (∃ c : Stock (layout k x), Can (fun _ => f+1) c ∧ bill _ c = fee k f x) ∧
    (∀ c : Stock (layout k x), Can (fun _ => f+1) c → fee k f x ≤ bill _ c) := by
  rw [← actualPrice]
  exact minimumStock (layout k x) f

def blank : Wiring := fun _ => false
def single (i : Nat) : Wiring := fun j => decide (j = i)

theorem zeroWeight (k : Nat) : weight k blank = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => rw [weight, ih]; rfl

theorem positive (k i : Nat) (hi : i ≤ k) : 0 < weight k (single i) := by
  induction k with
  | zero =>
    have : i = 0 := by omega
    subst i
    decide
  | succ k ih =>
    rw [weight]
    by_cases eq : k+1 = i
    · simp [single, eq]
    · have := ih (by omega)
      omega

inductive Plan
  | report (number : Nat)
  | inspect (index : Nat) (low high : Plan)

def answer : Plan → Wiring → Nat
  | .report value, _ => value
  | .inspect i a b, x => if x i then answer b x else answer a x

def visits : Plan → Wiring → List Nat
  | .report _, _ => []
  | .inspect i a b, x => i :: (if x i then visits b x else visits a x)

theorem locality (p : Plan) (x y : Wiring)
    (agree : ∀ i ∈ visits p x, x i = y i) : answer p x = answer p y := by
  induction p with
  | report => rfl
  | inspect i a b ha hb =>
    have key := agree i (by simp [visits])
    cases h : x i
    · simp [answer, ← key, h]
      apply ha
      intro j hj
      apply agree
      simp [visits, h, hj]
    · simp [answer, ← key, h]
      apply hb
      intro j hj
      apply agree
      simp [visits, h, hj]

theorem eachBlock {k f : Nat} (p : Plan) (correct : ∀ x, answer p x = fee k f x)
    (i : Nat) (hi : i ≤ k) : i ∈ visits p blank := by
  apply Classical.byContradiction
  intro missing
  have eq : answer p blank = answer p (single i) := by
    apply locality
    intro j hj
    have h : j ≠ i := by intro e; subst j; exact missing hj
    simp [blank, single, h]
  rw [correct, correct, fee, fee, zeroWeight] at eq
  have h := positive k i hi
  omega

theorem lowerBound {k f : Nat} (p : Plan) (correct : ∀ x, answer p x = fee k f x) :
    k+1 ≤ (visits p blank).length := by
  have sub : List.range (k+1) ⊆ visits p blank := by
    intro j hj
    exact eachBlock p correct j (by simp only [List.mem_range] at hj; omega)
  simpa using List.nodup_range.length_le_of_subset sub

def scan : Nat → Nat → Plan
  | 0, base => .inspect 0 (.report base) (.report (base+1))
  | k+1, base => .inspect (k+1) (scan k base) (scan k (base+1))

theorem sumScan (k base : Nat) (x : Wiring) : answer (scan k base) x = base + weight k x := by
  induction k generalizing base with
  | zero => cases h : x 0 <;> simp [scan, answer, weight, h]
  | succ k ih =>
    rw [scan, answer, weight, ih, ih]
    cases h : x (k+1) <;> simp <;> omega

theorem timeScan (k base : Nat) (x : Wiring) : (visits (scan k base) x).length = k+1 := by
  induction k generalizing base with
  | zero => cases h : x 0 <;> simp [scan, visits, h]
  | succ k ih =>
    rw [scan, visits]
    cases h : x (k+1) <;> simp [ih]

theorem sharp (k f : Nat) :
    ∃ p, (∀ x, answer p x = fee k f x) ∧ (∀ x, (visits p x).length = k+1) := by
  exact ⟨scan k ((k+1) * (24 * (2*f+1) + 8)), sumScan _ _, timeScan _ _⟩

#print axioms indistinguishable
#print axioms blockSize
#print axioms blockTwins
#print axioms blockCards
#print axioms sites
#print axioms sameCards
#print axioms noCross
#print axioms twinsTotal
#print axioms actualPrice
#print axioms stockLaw
#print axioms zeroWeight
#print axioms positive
#print axioms locality
#print axioms eachBlock
#print axioms lowerBound
#print axioms sumScan
#print axioms timeScan
#print axioms sharp

end Relay
