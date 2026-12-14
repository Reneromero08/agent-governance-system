/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_star.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a geometric obstruction and price the next observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched two-law binary games and four specific representative worlds
-/
import Std
set_option autoImplicit false
namespace StarBound

-- A center with r possible lies must be distinguished from m
-- mutually distinct truthful alternatives in k remaining questions.
-- A question can disagree with the center on at most one of them.
-- Ignore all constraints after removing the center. This can only
-- make the game easier. If a rival splits off and the center can
-- lie, the opposite child still has that rival and a live center.
inductive Fits : Nat → Nat → Nat → Prop
  | alone (r k : Nat) : Fits r 0 k
  | step {r m a k : Nat} : a ≤ m → m ≤ a+1 → Fits r a k →
      (0 < r → a < m → Fits (r-1) 1 k) → Fits r m (k+1)

theorem cost {r m k : Nat} (tree : Fits r m k) (live : 0 < m) : r+m ≤ k := by
-- BEGIN_PROOF:cost
  induction tree with
  | alone => omega
  | @step r m a k _ cap _ _ same changed =>
    by_cases pos : 0 < a
    · have x := same pos
      omega
    · by_cases err : 0 < r
      · have x := changed err (by omega) (by decide)
        omega
      · omega
-- END_PROOF:cost

-- x and y are the membership of the two coordinates in a question.
-- z aggregates membership of the remaining coordinates of the larger set.
def combine (overlap x y : Bool) := if overlap then x || y else x && y
def differs (a b : Bool) : Nat := if a == b then 0 else 1
def split (overlap x y z : Bool) : Nat :=
  let p := combine overlap x y
  differs p x + differs p y + differs p (combine overlap p z)

theorem isolation (overlap x y z : Bool) : split overlap x y z ≤ 1 := by
-- BEGIN_PROOF:isolation
  cases overlap <;> cases x <;> cases y <;> cases z <;> decide
-- END_PROOF:isolation

theorem impossible : ¬Fits 2 3 4 := by
-- BEGIN_PROOF:impossible
  intro tree
  have h := cost tree (by decide)
  omega
-- END_PROOF:impossible

-- With a fixed list of queries each of the three alternatives must
-- differ in at least three positions or the center can imitate it.
theorem fixedList (k x y z : Nat) (cap : x+y+z ≤ k)
    (a : 2 < x) (b : 2 < y) (c : 2 < z) : 9 ≤ k := by
-- BEGIN_PROOF:fixedList
  omega
-- END_PROOF:fixedList

#print axioms cost
#print axioms isolation
#print axioms impossible
#print axioms fixedList
end StarBound
