/-
Uniform audit evidence and a discounted shrinkage decision.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Online.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1000000

namespace Online

-- Scores use a common integer scale. A uniform draw averages over sites.
theorem uniform_gain (sites : List Nat) (flat localLoss : Nat -> Int) :
    (sites.map (fun j => flat j - localLoss j)).sum =
      (sites.map flat).sum - (sites.map localLoss).sum := by
  induction sites with
  | nil => rfl
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

-- a is the error of the mean, b that of the map. Weight w/d.
-- Multiply both sides of the loss improvement by d squared.
theorem blend (a b w d : Int) :
    d*d*a*a - ((d-w)*a+w*b)*((d-w)*a+w*b) =
    w*d*(a*a-b*b)+w*(d-w)*(b-a)*(b-a) := by
-- BEGIN_PROOF:blend
  grind
-- END_PROOF:blend

-- After averaging and discounting, let g be the paid gain estimate,
-- v the map variance total and r the ridge coefficient. Adding a
-- weight-independent constant leaves the same objective.
def objective (x d num den : Int) := num*d*x - den*x*x

theorem reward (w d g v r : Int) :
    4*(w*d*g+w*(d-w)*v) - r*(2*w-d)*(2*w-d) =
    4*objective w d (g+v+r) (v+r) - r*d*d := by
  unfold objective
  grind

-- Exact loss in objective from using any other coefficient x/d
-- when w/d is the interior optimum, before fixed-point rounding.
theorem interior (w x d num den : Int) (opt : 2*den*w = num*d) :
    objective w d num den - objective x d num den = den*(x-w)*(x-w) := by
-- BEGIN_PROOF:interior
  unfold objective
  rw [<- opt]
  grind
-- END_PROOF:interior

theorem left_end (x d num den : Int) (hn : num*d <= 0) (hv : 0 <= den)
    (hx : 0 <= x) : objective x d num den <= objective 0 d num den := by
  have h1 := Int.mul_nonneg (show 0 <= -(num*d) by omega) hx
  have h2 := Int.mul_nonneg (Int.mul_nonneg hv hx) hx
  unfold objective
  grind

theorem right_end (x d num den : Int) (hn : 2*den*d <= num*d)
    (hv : 0 <= den) (hx : x <= d) :
    objective x d num den <= objective d d num den := by
  have a := Int.mul_nonneg hv (show 0 <= d-x by omega)
  have h := Int.mul_nonneg (show 0 <= d-x by omega)
    (show 0 <= num*d - den*(d+x) by grind)
  unfold objective
  grind

theorem sign_hint (g v r : Int) : v+r < g+v+r <-> 0 < g := by omega

-- No peeking. Observations at or after n cannot affect the state
-- used to forecast step n. The rule itself is shared across worlds.
def state {S E : Type} (step : S -> E -> S) (initial : S) (obs : Nat -> E) : Nat -> S
  | 0 => initial
  | t+1 => step (state step initial obs t) (obs t)

theorem causal {S E : Type} (step : S -> E -> S) (initial : S) (a b : Nat -> E)
    (n : Nat) (shared : forall t, t < n -> a t = b t) :
    state step initial a n = state step initial b n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [state]
    rw [ih (fun i hi => shared i (by omega)), shared n (by omega)]

theorem common_signal (a b c : Nat -> Bool) (p : Nat -> Nat)
    (keep : forall j, a (p j) = a j) (swap : forall j, c (p j) = b j) (j : Nat) :
    (a j == b j) = (a (p j) == c (p j)) := by
  rw [keep, swap]

end Online

#print axioms Online.uniform_gain
#print axioms Online.blend
#print axioms Online.reward
#print axioms Online.interior
#print axioms Online.left_end
#print axioms Online.right_end
#print axioms Online.sign_hint
#print axioms Online.causal
#print axioms Online.common_signal
