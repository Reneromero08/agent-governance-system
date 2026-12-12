/-
When is a single sign sufficient for every optimal intervention?
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Objectives.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000

namespace Objectives

-- A bit records whether the current sign agrees with its goal.
-- The sign of the sum determines stay versus reverse. A zero is a tie.
def signed (w : Nat) (b : Bool) : Int := if b then (w : Int) else -(w : Int)
def score (w x y z : Nat) (a b c d : Bool) : Int :=
  signed w a + signed x b + signed y c + signed z d
def strict (a : Bool) (v : Int) : Prop := if a then 0 < v else v < 0
instance (a : Bool) (v : Int) : Decidable (strict a v) := by
  unfold strict
  split <;> infer_instance

def majority (a b c : Bool) := (a && b) || (a && c) || (b && c)

theorem one : forall a b c d : Bool,
    strict (majority a b c) (score 92 70 46 20 a b c d) := by
-- BEGIN_PROOF:one
  decide +kernel
-- END_PROOF:one

def alwaysFirst (w x y z : Nat) :=
  forall a b c d : Bool, strict a (score w x y z a b c d)

theorem criterion (w x y z : Nat) : alwaysFirst w x y z <-> x + y + z < w := by
  constructor
  . intro h
    have s := h true false false false
    simp [strict, score, signed] at s
    omega
  . intro h a b c d
    cases a <;> cases b <;> cases c <;> cases d <;>
      simp [strict, score, signed] <;> omega

theorem grows (n : Nat) :
    70^(n+2) + 46^(n+2) + 20^(n+2) < 92^(n+2) := by
  induction n with
  | zero => decide +kernel
  | succ n ih =>
    rw [show n.succ + 2 = n + 2 + 1 from rfl]
    rw [Nat.pow_succ 70 (n+2), Nat.pow_succ 46 (n+2),
        Nat.pow_succ 20 (n+2), Nat.pow_succ 92 (n+2)]
    omega

theorem persistent (n : Nat) :
    alwaysFirst (92^(n+2)) (70^(n+2)) (46^(n+2)) (20^(n+2)) := by
-- BEGIN_PROOF:persistent
  exact (criterion _ _ _ _).mpr (grows n)
-- END_PROOF:persistent

theorem disabled : forall a b c d : Bool,
    strict b (score 0 (70^4) (46^4) (20^4) a b c d) := by
  decide +kernel

-- Two different parity readings coincide exactly on the even half.
theorem alias_cut : forall a b c d : Bool,
    (a = (b ^^ c ^^ d) <-> (a ^^ b ^^ c ^^ d) = false) /\
    ((!a) = (b ^^ c ^^ d) <-> (a ^^ b ^^ c ^^ d) = true) := by
  decide +kernel

def read (alt a b c d : Bool) := if alt then b ^^ c ^^ d else a

theorem anchor : forall alt a b c d : Bool, (a ^^ b ^^ c ^^ d) = true ->
    (read alt a b c d = a <-> alt = false) := by
  decide +kernel

-- Any two-entry decoder can be reindexed under a global bit reversal.
theorem transfer {X Y : Type} (p c : X -> Bool) (flip : Bool)
    (h : forall x, c x = (p x ^^ flip)) (decoder : Bool -> Y) :
    forall x, decoder (c x ^^ flip) = decoder (p x) := by
  intro x
  rw [h]
  cases p x <;> cases flip <;> rfl

-- Squared projections onto the four orthogonal signs sum to at most K.
-- If the first projection is short of K, the weighted gain is strictly
-- less than that attained by the first sign alone.
theorem passive_gap (a b c d K w x y z : Nat)
    (bound : a + b + c + d <= K) (short : a < K)
    (slow : x < w) (third : y <= x) (fourth : z <= x) :
    a*w + b*x + c*y + d*z < K*w := by
  have h1 := Nat.mul_le_mul_left c third
  have h2 := Nat.mul_le_mul_left d fourth
  have h3 := Nat.mul_le_mul_right x (show b + c + d <= K - a by omega)
  have h4 := Nat.mul_lt_mul_of_pos_left slow (show 0 < K - a by omega)
  have h5 : a*w + (K-a)*w = K*w := by
    rw [<- Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt short)]
  rw [Nat.add_mul, Nat.add_mul] at h3
  omega

end Objectives

#print axioms Objectives.one
#print axioms Objectives.criterion
#print axioms Objectives.grows
#print axioms Objectives.persistent
#print axioms Objectives.disabled
#print axioms Objectives.alias_cut
#print axioms Objectives.anchor
#print axioms Objectives.transfer
#print axioms Objectives.passive_gap
