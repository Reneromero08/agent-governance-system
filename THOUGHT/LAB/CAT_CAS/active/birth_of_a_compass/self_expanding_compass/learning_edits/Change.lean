/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
-/
import Std
set_option autoImplicit false
namespace Change

-- Each cell has the same total, but its difference is informative.
theorem contrast (a : Int) :
    (4 + a) + (4 - a) = 8 ∧ (4 + a) - (4 - a) = 2*a := by
-- BEGIN_PROOF:contrast
  omega
-- END_PROOF:contrast

-- Marginal conservation over all cells of one row or column.
theorem marginal (xs : List Int) (balanced : xs.sum = 0) :
    (xs.map (fun x => 4+x)).sum = (xs.length : Int)*4 := by
-- BEGIN_PROOF:marginal
  suffices (xs.map (fun x => 4+x)).sum = (xs.length : Int)*4 + xs.sum by omega
  clear balanced
  induction xs with
  | nil => decide
  | cons x tail ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Int.natCast_add, Int.natCast_one]
    omega
-- END_PROOF:marginal

-- Flipping one table entry subtracts twice its signed contribution.
theorem update (rest term : Int) :
    (rest + term) - 2*term = rest - term := by
-- BEGIN_PROOF:update
  omega
-- END_PROOF:update

-- A gap beyond the maximum one-address displacement cannot close.
theorem localGap (a b c d : Int) (small : -8 ≤ c ∧ c ≤ 8)
    (other : -8 ≤ d ∧ d ≤ 8) (tie : a+c = b+d) :
    -16 ≤ a-b ∧ a-b ≤ 16 := by
-- BEGIN_PROOF:localGap
  omega
-- END_PROOF:localGap

def pulse (b m u t : Bool) :=
  let y := (b ^^ u) ^^ t
  ((y ^^ t) ^^ u, (m ^^ b) ^^ y)

theorem undo : ∀ b u t : Bool,
    let out := pulse b false u t
    out = (b, u ^^ t) ∧ pulse out.1 out.2 u t = (b, false) := by
-- BEGIN_PROOF:undo
  decide
-- END_PROOF:undo

theorem choice (labels : List Nat) (truth candidate : Nat) (read : Nat → Int)
    (noalias : ∀ x ∈ labels, ∀ y ∈ labels, read x = read y → x = y)
    (live : truth ∈ labels) (legal : candidate ∈ labels)
    (agree : read truth = read candidate) : truth = candidate := by
-- BEGIN_PROOF:choice
  exact noalias truth live candidate legal agree
-- END_PROOF:choice

#print axioms contrast
#print axioms marginal
#print axioms update
#print axioms localGap
#print axioms undo
#print axioms choice
end Change
