/-
Reliability updates and location-specific probability error.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Trust.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Trust

-- Replace one fallback of weight 32 by 16 equally weighted opinions.
theorem fallback_mass : 96 + 16*2 = 128 := by decide

theorem center : ((List.range 16).map (fun j => 2*j+1)).sum = 16*16 := by
  decide

theorem average_likelihood (n : Nat) (h : n <= 32) :
    4*n + 4*(32-n) = 2*64 := by
  omega

-- P preserves the reference sign and transports the replacement sign.
theorem equal_hit (a b c : Nat -> Bool) (p : Nat -> Nat)
    (keep : forall j, a (p j) = a j) (move : forall j, c (p j) = b j) (j : Nat) :
    (a j == b j) = (a (p j) == c (p j)) := by
  rw [keep, move]

-- Any deterministic estimator using ONLY the agreement bit has the
-- same states along these paired paths. Observations can vary by time.
def trace {S : Type} (advance : Nat -> S -> Bool -> S)
    (obs : Nat -> Bool) (initial : S) : Nat -> S
  | 0 => initial
  | t+1 => advance t (trace advance obs initial t) (obs t)

theorem scalar_path {S : Type} (advance : Nat -> S -> Bool -> S)
    (u v : Nat -> Bool) (init : S) (n : Nat)
    (same : forall t, t < n -> u t = v t) :
    trace advance u init n = trace advance v init n := by
-- BEGIN_PROOF:scalar_path
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [trace]
    rw [ih (fun i hi => same i (by omega)), same n (by omega)]
-- END_PROOF:scalar_path

-- Let r of the 16 signs agree with a reference. At site j give that
-- sign probability a_j/d. Let m be the sum of the 16 numerators.
-- Giving every reference sign the common probability m/(16*d)
-- produces this mean squared error in units of 1/(256*d*d).
def flat (m d r : Int) := (m-r*d)*(m-r*d) + r*(16-r)*d*d

theorem mean_floor (m d r : Int) :
    r*(16*d-m)*(16*d-m) + (16-r)*m*m = 16*flat m d r := by
  unfold flat
  grind

theorem best_common (m d r : Int) :
    r*(16-r)*d*d <= flat m d r := by
  have sq (x : Int) : 0 <= x*x := by
    by_cases h : 0 <= x
    case pos => exact Int.mul_nonneg h h
    case neg =>
      have hn : 0 <= -x := by omega
      have h2 := Int.mul_nonneg hn hn
      grind
  exact Int.le_add_of_nonneg_left (sq _)

-- Let s sum a_j^2 and h sum a_j over reference hits. The gain from
-- keeping each location's own probability equals twice its covariance
-- with correctness, minus its variance, in units of 1/(256*d*d).
theorem location_gain (m d r s h : Int) :
    flat m d r - 16*(s - 2*d*h + r*d*d) =
      2*d*(16*h - m*r) - (16*s - m*m) := by
-- BEGIN_PROOF:location_gain
  unfold flat
  grind
-- END_PROOF:location_gain

theorem sparse : 64 * flat 14 1 14 = 7 * 256 := by decide

-- Post-hoc diagnostic. At a bought site compare the collapsed mean
-- against the local estimate, both fixed before the answer. Averaging
-- over a uniform audit site divides both sides by the same site count.
theorem audit_sum (sites : List Nat) (meanErr localErr : Nat -> Int) :
    (sites.map (fun j => meanErr j - localErr j)).sum =
      (sites.map meanErr).sum - (sites.map localErr).sum := by
  induction sites with
  | nil => simp
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

end Trust

#print axioms Trust.fallback_mass
#print axioms Trust.center
#print axioms Trust.average_likelihood
#print axioms Trust.equal_hit
#print axioms Trust.scalar_path
#print axioms Trust.mean_floor
#print axioms Trust.best_common
#print axioms Trust.location_gain
#print axioms Trust.sparse
#print axioms Trust.audit_sum
