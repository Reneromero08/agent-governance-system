/-
Compute all 70 balanced panels using the first available final
question whenever only a singleton survives. With at least two
survivors some final question always separates two of them.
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
set_option maxHeartbeats 40000000
set_option maxRecDepth 8192
namespace Local

def axes : List Nat := [15,51,85]
def words := List.range 8

def balanced : List Nat :=
  (List.range 256).filter fun a => (words.filter a.testBit).length == 4

def keep (col : Nat) (b : Bool) : Nat := if b then col else (255 ^^^ col)
def splits (mask col : Nat) : Bool :=
  (mask &&& col) != 0 && (mask &&& (255 ^^^ col)) != 0

def loses (middle action word : Nat) : Bool :=
  let live := keep action (word.testBit 0) &&& keep middle (word.testBit 1)
  !(axes.any (splits live)) && (live &&& keep 15 (word.testBit 2)) == 0

def loss (middle action : Nat) : List Nat := words.filter (loses middle action)
def same (d : Nat) : List Nat → Bool
  | [] => true
  | [i,j] => (i ^^^ j) == d
  | _ => false

def regular (m : Nat) : Bool :=
  [3,7].any fun d => axes.all fun a => same d (loss m a)

def exception (m : Nat) : Bool :=
  let sizes := axes.map fun a => (loss m a).length
  sizes.count 0 == 2 && sizes.count 4 == 1

theorem population : balanced.length = 70 := by decide +kernel
theorem shared :
    balanced.all (fun m => regular m || exception m) = true := by decide +kernel
theorem exceptional : (balanced.filter exception).length = 6 := by decide +kernel

-- Under one common invertible binary linear wiring all the pairs
-- with the same difference retain a common difference. Origins may vary.
theorem translated {X : Type} (add : X → X → X) (cancel : ∀ u v t,
    add (add u t) (add v t) = add u v)
    (f : X → X) (linear : ∀ a b, f (add a b) = add (f a) (f b))
    (a b c d s t : X) (h : add a b = add c d) :
    add (add (f a) s) (add (f b) s) = add (add (f c) t) (add (f d) t) := by
  rw [cancel, cancel, ← linear, ← linear, h]

def front (i : Nat) : Bool := i < 4

theorem first_hit :
    ∀ a b c d : Fin 8, (a.val ^^^ b.val) = (c.val ^^^ d.val) →
      front a.val ≠ front b.val → front c.val ≠ front d.val := by decide +kernel

def separates (mask d : Nat) : Bool :=
  words.all fun i => mask.testBit i != mask.testBit (i ^^^ d)

def fours : List Nat := [15,51,85,105,153,165,195]

theorem sizes : fours.all (fun a => (words.filter a.testBit).length == 4) = true := by
  decide +kernel

theorem two_directions : ∀ a b : Fin 8, a.val ≠ 0 → b.val ≠ 0 →
    fours.any (fun m => separates m a.val && separates m b.val) = true := by decide +kernel

-- A packet meant for direction 3 can miss both endpoints after rewiring.
theorem broken : separates 51 3 = true ∧ (51 : Nat).testBit 2 = false ∧
    (51 : Nat).testBit 6 = false ∧ (2 : Nat) ^^^ 6 = 4 := by decide +kernel

end Local
#print axioms Local.population
#print axioms Local.shared
#print axioms Local.exceptional
#print axioms Local.translated
#print axioms Local.first_hit
#print axioms Local.sizes
#print axioms Local.two_directions
#print axioms Local.broken
