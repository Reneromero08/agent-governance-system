/-
The limit holds for any history-based choice of sign-equivariant moves.
An added reversible action exposes one previously hidden bit.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Blind.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 2000000

namespace Blind

-- A set bit denotes a negative sign. Xor represents sign multiplication.
abbrev State := Prod Bool (Prod Bool (Prod Bool Bool))
abbrev Reading := Prod Bool (Prod Bool (Prod Bool (Prod Bool (Prod Bool Bool))))
def minus : State -> State := fun (a,b,c,d) => (!a,!b,!c,!d)
def obs : State -> Reading := fun (a,b,c,d) =>
  (a ^^ b,a ^^ c,a ^^ d,b ^^ c,b ^^ d,c ^^ d)
def gate : State -> State := fun (a,b,c,d) => (a ^^ b,b,c,d)
def joint (x : State) := (obs x, obs (gate x))

theorem states {p : State -> Prop} (h : forall a b c d : Bool, p (a,b,c,d)) :
    forall x, p x := by
  intro x
  exact h x.1 x.2.1 x.2.2.1 x.2.2.2

theorem allPairs {p : State -> State -> Prop}
    (h : forall a b c d e f g k : Bool, p (a,b,c,d) (e,f,g,k)) :
    forall x y, p x y := by
  intro x y
  exact h x.1 x.2.1 x.2.2.1 x.2.2.2 y.1 y.2.1 y.2.2.1 y.2.2.2

theorem antipodes : forall x y, obs x = obs y <-> y = x \/ y = minus x := by
  apply allPairs
  decide +kernel

theorem flipped : forall x, obs (minus x) = obs x /\ minus x != x := by
  apply states
  decide +kernel

structure Old where
  move : State -> State
  respects : forall x, move (minus x) = minus (move x)

-- Controllers choose after seeing each successive reading. Hidden switches
-- can reverse the sheet at any step. A choice of all false is the base world.
abbrev History := List Reading
abbrev Policy := History -> Old
abbrev Switch := History -> Bool

def step (t : Old) (s : Bool) (x : State) :=
  if s then minus (t.move x) else t.move x

theorem same_step (t : Old) (s u : Bool) (x y : State) (eq : obs x = obs y) :
    obs (step t s x) = obs (step t u y) := by
  have inv (p : Bool) (z : State) : obs (step t p z) = obs (t.move z) := by
    cases p
    . rfl
    . exact (flipped _).1
  rw [inv, inv]
  cases (antipodes x y).mp eq with
  | inl h => rw [h]
  | inr h => rw [h, t.respects, (flipped _).1]

def walk (p : Policy) (s : Switch) : Nat -> History -> State -> History
  | 0, h, x => obs x :: h
  | n+1, h, x =>
    let now := obs x :: h
    walk p s n now (step (p now) (s now) x)

theorem invisible (p : Policy) (s u : Switch) (n : Nat) (h : History)
    (x y : State) (eq : obs x = obs y) :
    walk p s n h x = walk p u n h y := by
-- BEGIN_PROOF:invisible
  induction n generalizing h x y with
  | zero => simp [walk,eq]
  | succ n ih =>
    simp only [walk, eq]
    exact ih _ _ _ (same_step _ _ _ _ _ eq)
-- END_PROOF:invisible

theorem no_decoder (p : Policy) (s : Switch) (n : Nat) :
    Not (exists f : History -> State, forall x, f (walk p s n [] x) = x) := by
  intro h
  cases h with | intro f hf =>
  let x : State := (false,false,false,false)
  have same := invisible p s s n [] (minus x) x (flipped x).1
  have absurd := congrArg f same
  rw [hf, hf] at absurd
  exact (by decide : minus (false,false,false,false) = (false,false,false,false) -> False) absurd

theorem reversible : forall x, gate (gate x) = x := by
  apply states
  decide +kernel

theorem exposed : forall x, (obs (gate x)).1 = x.1 := by
  apply states
  decide +kernel

def recover (old : Reading) (bit : Bool) : State :=
  (bit, bit ^^ old.1, bit ^^ old.2.1, bit ^^ old.2.2.1)

theorem one_bit : forall x, recover (obs x) (obs (gate x)).1 = x := by
-- BEGIN_PROOF:one_bit
  apply states
  decide +kernel
-- END_PROOF:one_bit

theorem separates (x y : State) (eq : joint x = joint y) : x = y := by
  have h := congrArg (fun z : Prod Reading Reading => recover z.1 z.2.1) eq
  simp only [joint,one_bit] at h
  exact h

-- A square joins the same four observable classes in both worlds.
-- Twist only the edge between 0000 and 1000 and its antipodal copy.
def zero : State := (false,false,false,false)
def first : State -> State := fun (a,b,c,d) => (!a,b,c,d)
def second : State -> State := fun (a,b,c,d) => (a,!b,c,d)
def twisted : State -> State := fun x =>
  if obs x == obs zero || obs x == obs (first zero) then minus (first x) else first x
def square (f : State -> State) := second (f (second (f zero)))

theorem twins : (forall x, twisted (twisted x) = x /\ obs (twisted x) = obs (first x)) /\
    square first = zero /\ square twisted = minus zero /\
    obs (square first) = obs (square twisted) /\ joint (square first) != joint (square twisted) := by
  constructor
  . apply states
    decide +kernel
  . decide +kernel

end Blind

#print axioms Blind.antipodes
#print axioms Blind.flipped
#print axioms Blind.same_step
#print axioms Blind.invisible
#print axioms Blind.no_decoder
#print axioms Blind.reversible
#print axioms Blind.exposed
#print axioms Blind.one_bit
#print axioms Blind.separates
#print axioms Blind.twins
