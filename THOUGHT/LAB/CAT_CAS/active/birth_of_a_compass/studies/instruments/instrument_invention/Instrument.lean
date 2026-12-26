/-
Adaptive symmetry obstruction and reversible synthesis for any finite relay.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Instrument.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 2000000

namespace Instrument

section Symmetry
variable {S O : Type}

-- S includes every borrowed cell. O may include a loan check invariant under j.
def trace (read : S -> O) (act : List O -> S -> S) : Nat -> List O -> S -> List O
  | 0, h, z => read z :: h
  | n+1, h, z =>
    let now := read z :: h
    trace read act n now (act now z)

theorem sealed (read : S -> O) (act : List O -> S -> S) (j : S -> S)
    (blind : forall z, read (j z) = read z)
    (commutes : forall h z, act h (j z) = j (act h z))
    (n : Nat) (h : List O) (z : S) :
    trace read act n h (j z) = trace read act n h z := by
-- BEGIN_PROOF:sealed
  induction n generalizing h z with
  | zero => simp only [trace, blind]
  | succ n ih =>
    simp only [trace, blind, commutes]
    exact ih _ _
-- END_PROOF:sealed

end Symmetry

-- Order the four signs as target, source and two spectators.
abbrev Signs := Prod Bool (Prod Bool (Prod Bool Bool))
abbrev Token := Prod Bool (Prod Bool (Prod Bool (Prod Bool (Prod Bool Bool))))
def obs : Signs -> Token := fun (t,s,u,v) =>
  (t ^^ s,t ^^ u,t ^^ v,s ^^ u,s ^^ v,u ^^ v)

-- Only the terminal button changes visible data, by the common borrowed bit.
-- With r=false this also covers the unchanged data of a tap or a relay link.
theorem single : forall t s u v r : Bool,
    obs ((!t) ^^ r,!s,!u,!v) = obs (t ^^ r,s,u,v) := by
  decide +kernel

-- The open tap breaks symmetry on the enlarged state. The sealed tap does not.
theorem latent : forall s u r : Bool,
    (r ^^ (!s)) != (r ^^ s) /\ (r ^^ ((!s) ^^ (!u))) = (r ^^ (s ^^ u)) := by
  decide +kernel

-- Three presses already give the target, but the loan still depends on s.
theorem three : forall s r t : Bool,
    ((t ^^ r) ^^ (r ^^ s)) = (t ^^ s) /\ ((r ^^ s) = r <-> s = false) := by
  decide +kernel

-- With no remaining borrower, toggle the target directly by the control bit.
-- At a nonempty chain, P is the program on the tail with head r as control.
-- Forward executes P, toggle r by s, P, toggle r by s.
-- Count down the circuit depth so the second subcall takes the actual
-- memory output of the first. Use a no-op if the public width is inconsistent.
def forward : Nat -> Bool -> List Bool -> Bool -> Prod (List Bool) Bool
  | 0, s, [], t => ([], t ^^ s)
  | n+1, s, r :: rs, t =>
    let a := forward n r rs t
    let b := forward n (r ^^ s) a.1 a.2
    (((r ^^ s) ^^ s) :: b.1, b.2)
  | _, _, rs, t => (rs,t)

def backward : Nat -> Bool -> List Bool -> Bool -> Prod (List Bool) Bool
  | 0, s, [], t => ([], t ^^ s)
  | n+1, s, r :: rs, t =>
    let a := backward n (r ^^ s) rs t
    let b := backward n ((r ^^ s) ^^ s) a.1 a.2
    (((r ^^ s) ^^ s) :: b.1, b.2)
  | _, _, rs, t => (rs,t)

def relay (s : Bool) (rs : List Bool) := forward rs.length s rs
def undo (s : Bool) (rs : List Bool) := backward rs.length s rs

theorem relay_clean (s : Bool) (rs : List Bool) (t : Bool) :
    relay s rs t = (rs,t ^^ s) := by
-- BEGIN_PROOF:relay_clean
  unfold relay
  induction rs generalizing s t with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.length_cons, forward, ih]
    cases s <;> cases r <;> cases t <;> rfl
-- END_PROOF:relay_clean

theorem reverse_clean (s : Bool) (rs : List Bool) (t : Bool) :
    undo s rs t = (rs,t ^^ s) := by
  unfold undo
  induction rs generalizing s t with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.length_cons, backward, ih]
    cases s <;> cases r <;> cases t <;> rfl

theorem restored (s : Bool) (rs : List Bool) (t : Bool) :
    undo s (relay s rs t).1 (relay s rs t).2 = (rs,t) := by
  rw [relay_clean, reverse_clean]
  cases s <;> cases t <;> rfl

def joint (x : Signs) (rs : List Bool) : Prod Token Bool :=
  (obs x, (relay x.2.1 rs x.1).2 ^^ x.2.1)

def decode : Prod Token Bool -> Signs := fun (old,t) =>
  (t, t ^^ old.1, t ^^ old.2.1, t ^^ old.2.2.1)

theorem one_bit (x : Signs) (rs : List Bool) : decode (joint x rs) = x := by
  cases x with | mk t w =>
  cases w with | mk s p =>
  cases p with | mk u v =>
  simp only [joint, relay_clean]
  cases t <;> cases s <;> cases u <;> cases v <;> rfl

theorem separates (x y : Signs) (rs ss : List Bool)
    (eq : joint x rs = joint y ss) : x = y := by
  have h := congrArg decode eq
  simp only [one_bit] at h
  exact h

-- Post hoc. Sweep through the tail and undo just its internal links.
-- Each pass leaves only the first borrower changed at its end.
def parity : List Bool -> Bool
  | [] => false
  | r :: rs => r ^^ parity rs

def sweep (c : Bool) : List Bool -> Bool -> Prod (List Bool) Bool
  | [], t => ([], t ^^ c)
  | r :: rs, t =>
    let a := sweep (r ^^ c) rs t
    (((r ^^ c) ^^ c) :: a.1, a.2)

theorem sweep_effect (c : Bool) (rs : List Bool) (t : Bool) :
    sweep c rs t = (rs,(t ^^ c) ^^ parity rs) := by
  induction rs generalizing c t with
  | nil => cases c <;> cases t <;> rfl
  | cons r rs ih =>
    simp only [sweep, ih, parity]
    cases parity rs <;> cases r <;> cases c <;> cases t <;> rfl

def shorter (s r : Bool) (rs : List Bool) (t : Bool) :=
  let a := sweep (r ^^ s) rs t
  let b := sweep ((r ^^ s) ^^ s) a.1 a.2
  (((r ^^ s) ^^ s) :: b.1, b.2)

theorem equivalent (s r : Bool) (rs : List Bool) (t : Bool) :
    shorter s r rs t = relay s (r :: rs) t := by
  simp only [shorter, sweep_effect, relay_clean]
  cases parity rs <;> cases r <;> cases s <;> cases t <;> rfl

end Instrument

#print axioms Instrument.sealed
#print axioms Instrument.single
#print axioms Instrument.latent
#print axioms Instrument.three
#print axioms Instrument.relay_clean
#print axioms Instrument.reverse_clean
#print axioms Instrument.restored
#print axioms Instrument.one_bit
#print axioms Instrument.separates
#print axioms Instrument.sweep_effect
#print axioms Instrument.equivalent
