/-
Opposite-state measurements, relabeling, and Boolean degree obstructions.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Independent.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000

namespace Independent

abbrev Point := Prod Bool (Prod Bool (Prod Bool Bool))
abbrev Cut := Point -> Bool
def origin : Point := (false,false,false,false)
def opposite : Point -> Point := fun (a,b,c,d) => (!a,!b,!c,!d)
def swap : Point -> Point := fun (a,b,c,d) => (b,a,c,d)
def old : Point -> Prod Bool (Prod Bool (Prod Bool (Prod Bool (Prod Bool Bool)))) :=
  fun (a,b,c,d) => (a ^^ b,a ^^ c,a ^^ d,b ^^ c,b ^^ d,c ^^ d)
def valid (f : Cut) := forall x, f (opposite x) = !f x
def identifiesAll (f : Cut) := forall x y, old x = old y -> f x = f y -> x = y
def aligned (f g : Cut) := exists offset : Bool, forall x, f x = (g x ^^ offset)
def key (f : Cut) : Cut := fun x => f x ^^ f origin

theorem points {p : Point -> Prop}
    (h : forall a b c d : Bool, p (a,b,c,d)) : forall x, p x := by
  intro x
  exact h x.1 x.2.1 x.2.2.1 x.2.2.2

theorem fibers : forall x y, old x = old y <-> y = x \/ y = opposite x := by
  apply points
  intro a b c d
  apply points
  revert a b c d
  decide +kernel

theorem pairwise : forall x, Ne x (opposite x) /\ old x = old (opposite x) := by
  apply points
  decide +kernel

theorem identifies (f : Cut) : identifiesAll f <-> valid f := by
-- BEGIN_PROOF:identifies
  constructor
  . intro h x
    have ne : Ne (f x) (f (opposite x)) := by
      intro e
      exact (pairwise x).1 (h x _ (pairwise x).2 e)
    revert ne
    cases f x <;> cases f (opposite x) <;> decide
  . intro h x y eq same
    cases (fibers x y).mp eq with
    | inl e => exact e.symm
    | inr e =>
      rw [e, h] at same
      exact False.elim ((by decide : forall t : Bool, Ne t (!t)) (f x) same)
-- END_PROOF:identifies

theorem alignment (f g : Cut) : key f = key g <-> aligned f g := by
  constructor
  . intro h
    apply Exists.intro (f origin ^^ g origin)
    intro x
    have step := congrFun h x
    unfold key at step
    revert step
    cases f x <;> cases g x <;> cases f origin <;> cases g origin <;> decide
  . intro h
    cases h with | intro offset eq =>
    funext x
    simp only [key, eq]
    cases g x <;> cases g origin <;> cases offset <;> rfl

def first : Cut := fun x => x.1
def second : Cut := fun x => first (swap x)

theorem different : identifiesAll first /\ identifiesAll second /\ Not (aligned first second) := by
  rw [identifies, identifies, <- alignment]
  constructor
  . apply points
    decide +kernel
  constructor
  . apply points
    decide +kernel
  . intro equal
    have bad := congrFun equal (true,false,false,false)
    exact Bool.noConfusion bad

def pairTerm : Cut := fun (a,b,c,d) => (a ^^ b) && (c ^^ d)
def tripleTerm : Cut := fun (a,b,c,d) => (a ^^ b) && (a ^^ c) && (a ^^ d)
def twist (term : Cut) (x : Point) := if term x then opposite x else x
def target (term : Cut) (x : Point) := first (twist term x)

theorem reversible : forall x,
    twist pairTerm (twist pairTerm x) = x /\
    twist tripleTerm (twist tripleTerm x) = x /\ swap (swap x) = x := by
  apply points
  decide +kernel

theorem odd : valid (target pairTerm) /\ valid (target tripleTerm) := by
  constructor <;> apply points <;> decide +kernel

-- Restrict to fixed coordinate planes. Extra constant coefficients
-- below also allow a global reversal of the learned output.
theorem restrictions : forall u v w : Bool,
    target pairTerm (false,u,false,v) = (u && v) /\
    target tripleTerm (false,u,v,w) = (u && v && w) := by
  decide +kernel

def affine (a b c x y : Bool) := a ^^ (b && x) ^^ (c && y)
def quadratic (a b c d e f g x y z : Bool) :=
  affine a b c x y ^^ (d && z) ^^ (e && x && y) ^^ (f && x && z) ^^ (g && y && z)

theorem pair_barrier : forall a b c : Bool,
    Not (forall x y : Bool, affine a b c x y = target pairTerm (false,x,false,y)) := by
  decide +kernel

theorem triple_barrier : forall a b c d e f g : Bool, Not (forall x y z : Bool,
    quadratic a b c d e f g x y z = target tripleTerm (false,x,y,z)) := by
-- BEGIN_PROOF:triple_barrier
  decide +kernel
-- END_PROOF:triple_barrier

end Independent

#print axioms Independent.fibers
#print axioms Independent.pairwise
#print axioms Independent.identifies
#print axioms Independent.alignment
#print axioms Independent.different
#print axioms Independent.reversible
#print axioms Independent.odd
#print axioms Independent.restrictions
#print axioms Independent.pair_barrier
#print axioms Independent.triple_barrier
