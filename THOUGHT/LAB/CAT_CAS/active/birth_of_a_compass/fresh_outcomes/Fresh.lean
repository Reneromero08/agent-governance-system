/-
Random commands make wrong-mask residuals fair. Integer likelihood
ratios control crossing counts over any finite binary suffix tree.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Fresh.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 6000000

namespace Fresh

def response (a b c x y z : Bool) :=
  ((a && x) ^^ (b && y)) ^^ (c && z)

def residual (base a b c u v w x y z : Bool) :=
  (base ^^ response a b c x y z) ^^ response u v w x y z

def bit (x : Bool) : Nat := if x then 1 else 0

theorem cancel : forall base a b c x y z : Bool,
    residual base a b c a b c x y z = base := by
  decide +kernel

-- The current base bit can depend on all previous events but is
-- fixed before the current private command. No stationarity is used.
def ones (base a b c u v w : Bool) : Nat :=
  bit (residual base a b c u v w false false false) +
  bit (residual base a b c u v w true false false) +
  bit (residual base a b c u v w false true false) +
  bit (residual base a b c u v w true true false) +
  bit (residual base a b c u v w false false true) +
  bit (residual base a b c u v w true false true) +
  bit (residual base a b c u v w false true true) +
  bit (residual base a b c u v w true true true)

theorem balanced : forall base a b c u v w : Bool,
    Ne (a,b,c) (u,v,w) -> ones base a b c u v w = 4 := by
-- BEGIN_PROOF:balanced
  decide +kernel
-- END_PROOF:balanced

theorem fair_marginal : forall noise effect : Bool,
    bit ((false ^^ noise) ^^ effect) + bit ((true ^^ noise) ^^ effect) = 1 := by
  decide +kernel

-- Prediction of change cancels the hidden orientation at the first event.
theorem pair_residual : forall base change noise noise2 effect effect2 : Bool,
    ((((base ^^ noise) ^^ effect) ^^ (((base ^^ change) ^^ noise2) ^^ effect2))
        ^^ (effect ^^ effect2)) = ((change ^^ noise) ^^ noise2) := by
  decide +kernel

-- For each command, changing the alleged effect merely permutes the
-- two equally likely untreated bits of a fresh fair source.
theorem flat_twin : forall b e f : Bool,
    let other := b ^^ (e ^^ f)
    ((other ^^ f) = (b ^^ e)) /\ ((other ^^ (e ^^ f)) = b) := by
  decide +kernel

-- At n >= 1, u and v are powers of seven for observed zeros and ones.
-- w = 2^(n+2) * 3^repeats. The denominator is 4^(n+1).
structure Score where
  u : Nat
  v : Nat
  w : Nat
  last : Bool

def initial (b : Bool) : Score :=
  if b then Score.mk 1 7 8 true else Score.mk 7 1 8 false

def step (s : Score) (b : Bool) : Score :=
  Score.mk (if b then s.u else 7*s.u) (if b then 7*s.v else s.v)
    (if b = s.last then 6*s.w else 2*s.w) b

def mass (s : Score) := s.u + s.v + s.w

theorem mass_step (s : Score) :
    mass (step s false) + mass (step s true) = 8*mass s := by
  cases h : s.last <;> simp [mass, step, h] <;> omega

-- Count entire suffixes crossing at any time, including those that
-- would continue after an earlier decision. The horizon is in readings.
def hits (k : Nat) : Nat -> Score -> Nat -> Nat
  | 0, s, d => if k*d <= mass s then 1 else 0
  | n+1, s, d => if k*d <= mass s then 2^(n+1) else
      hits k n (step s false) (4*d) + hits k n (step s true) (4*d)

theorem crossing (k n : Nat) (s : Score) (d : Nat) :
    k*d * hits k n s d <= mass s * 2^n := by
-- BEGIN_PROOF:crossing
  induction n generalizing s d with
  | zero =>
    rw [hits, Nat.pow_zero, Nat.mul_one]
    split
    . rw [Nat.mul_one]
      assumption
    . simp
  | succ n ih =>
    rw [hits]
    split
    . exact Nat.mul_le_mul_right _ (by assumption)
    . have h := Nat.add_le_add (ih (step s false) (4*d)) (ih (step s true) (4*d))
      rw [<- Nat.mul_add, <- Nat.add_mul, mass_step, Nat.mul_left_comm k 4 d,
          Nat.mul_assoc 4, Nat.mul_assoc 8] at h
      rw [Nat.pow_succ, <- Nat.mul_assoc]
      omega
-- END_PROOF:crossing

theorem conditional_bound (k n : Nat) (first : Bool) :
    k * hits k n (initial first) 16 <= 2^n := by
  have h := crossing k n (initial first) 16
  have start : mass (initial first) = 16 := by cases first <;> rfl
  rw [start, Nat.mul_comm k 16, Nat.mul_assoc] at h
  omega

-- For seven wrong masks the sum bounds the count of paths in their
-- union. Independence between the seven scores is not required.
theorem seven_masks (total a b c d e f g : Nat)
    (ha : 800*a <= total) (hb : 800*b <= total) (hc : 800*c <= total)
    (hd : 800*d <= total) (he : 800*e <= total) (hf : 800*f <= total)
    (hg : 800*g <= total) :
    800*(a+b+c+d+e+f+g) <= 7*total := by omega

-- On a fixed schedule a time-only signal can exactly mimic actuation.
theorem clock_alias (base cycle : Nat -> Bool) :
    (fun t => (base t ^^ cycle t) ^^ false) = (fun t => base t ^^ cycle t) := by
  funext t
  simp

def observe {Y : Type} (_task : Bool) (display : Y) := display

theorem redirected {Y : Type} (display : Y) (claim : Y -> Bool) :
    Not (claim (observe false display) = false /\ claim (observe true display) = true) := by
  intro both
  have same : false = true := both.1.symm.trans both.2
  contradiction

end Fresh

#print axioms Fresh.cancel
#print axioms Fresh.balanced
#print axioms Fresh.fair_marginal
#print axioms Fresh.pair_residual
#print axioms Fresh.flat_twin
#print axioms Fresh.mass_step
#print axioms Fresh.crossing
#print axioms Fresh.conditional_bound
#print axioms Fresh.seven_masks
#print axioms Fresh.clock_alias
#print axioms Fresh.redirected
