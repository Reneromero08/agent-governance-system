/-
Identifiability of two binary forecasts under unknown groupwise reversals.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Calibration.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000

namespace Calibration

-- truth indexes the correct forecast. q and ref indicate reversals.
theorem correct : forall truth q ref : Bool,
    ((truth ^^ q) ^^ ref) = truth <-> q = ref := by
  decide +kernel

theorem same_signal : forall a b u v : Bool,
    (a ^^ u) = (b ^^ v) <-> (a = b <-> u = v) := by
  decide +kernel

variable {X G : Type}

-- Membership is known. The unknown reversal is constant within a group.
def read (group : X -> G) (f : X -> Bool) (c : G -> Bool) (x : X) :=
  f x ^^ c (group x)

def mixed (group : X -> G) (a b : X -> Bool) : Prop :=
  exists r q : X, group r = group q /\ a r = b r /\ Ne (a q) (b q)

def identifiable (group : X -> G) (a b : X -> Bool) : Prop :=
  forall c d : G -> Bool, exists x : X, Ne (read group a c x) (read group b d x)

-- With no mixed group, reversing exactly the disagreement groups makes
-- the second forecast match an honest first forecast on every query.
theorem mimic (group : X -> G) (a b : X -> Bool) (h : Not (mixed group a b)) :
    exists d : G -> Bool, forall x : X,
      read group a (fun _ => false) x = read group b d x := by
-- BEGIN_PROOF:mimic
  classical
  let differs := fun g => exists x : X, group x = g /\ Ne (a x) (b x)
  refine Exists.intro (fun g => decide (differs g)) ?_
  intro x
  apply (same_signal _ _ _ _).mpr
  by_cases e : a x = b x
  . have no : Not (differs (group x)) := by
      intro bad
      apply Exists.elim bad
      intro y hy
      exact h (Exists.intro x (Exists.intro y (And.intro hy.1.symm (And.intro e hy.2))))
    simp [e, no]
  . have yes : differs (group x) := Exists.intro x (And.intro rfl e)
    simp [e, yes]
-- END_PROOF:mimic

-- A reference and a disputed input in one group rule out all mimics.
theorem witness (group : X -> G) (a b : X -> Bool)
    (h : mixed group a b) : identifiable group a b := by
  apply Exists.elim h
  intro r hr
  apply Exists.elim hr
  intro q hq c d
  by_cases e : c (group r) = d (group r)
  . refine Exists.intro q ?_
    intro same
    rw [hq.1] at e
    exact hq.2.2 (((same_signal _ _ _ _).mp same).mpr e)
  . refine Exists.intro r ?_
    intro same
    exact e (((same_signal _ _ _ _).mp same).mp hq.2.1)

theorem criterion (group : X -> G) (a b : X -> Bool) :
    identifiable group a b <-> mixed group a b := by
-- BEGIN_PROOF:criterion
  constructor
  . intro ok
    apply Classical.byContradiction
    intro neg
    apply Exists.elim (mimic group a b neg)
    intro d same
    apply Exists.elim (ok (fun _ => false) d)
    intro x diff
    exact diff (same x)
  . exact witness group a b
-- END_PROOF:criterion

-- A policy can choose the next query from its entire internal state.
-- Couple any extra randomness in the state or step function.
def history {S : Type} (step : S -> Bool -> S) (ask : S -> X) (obs : X -> Bool) :
    Nat -> S -> S
  | 0, s => s
  | n+1, s => history step ask obs n (step s (obs (ask s)))

theorem same_history {S : Type} (step : S -> Bool -> S) (ask : S -> X)
    (a b : X -> Bool) (same : forall x, a x = b x) (n : Nat) (s : S) :
    history step ask a n s = history step ask b n s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => rw [history, history, same, ih]

theorem guard_limit : forall truth f d q : Bool, f = d ->
    (((truth ^^ q) ^^ d) = truth <-> f = q) := by
  decide +kernel

end Calibration

#print axioms Calibration.correct
#print axioms Calibration.same_signal
#print axioms Calibration.mimic
#print axioms Calibration.witness
#print axioms Calibration.criterion
#print axioms Calibration.same_history
#print axioms Calibration.guard_limit
