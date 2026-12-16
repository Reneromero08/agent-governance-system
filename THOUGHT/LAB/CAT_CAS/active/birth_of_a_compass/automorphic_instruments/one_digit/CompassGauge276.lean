/- Anonymous path gains and a one-fault calibration.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassGauge276
open Std Lean.Grind

theorem passive (x y a b s t : Int) :
    (x+s+(a-s))-(y+t+(b-t)) = (x+a)-(y+b) := by omega

theorem control (x a b : Int) : (x+a)-(x+b)=a-b := by omega

-- The hidden arm-specific rescaling must now be common.
theorem lift (a b s t : Int) (h : (a-s)-(b-t)=a-b) : s=t := by omega

theorem residual (x y a b g : Int) :
    ((x+a+g)-(y+b+g)) - ((x+a)-(x+b)) = x-y := by omega

theorem exchange (x b e f g : Int) (a : -g ≤ e) (c : e ≤ g)
    (d : -g ≤ f) (l : f ≤ g) :
    -2*g ≤ (x+b+e)-(-x+b+f)-2*x ∧ (x+b+e)-(-x+b+f)-2*x ≤ 2*g := by omega

theorem threshold (per cell : Nat) (eq : cell = per + per)
    (x y : Int) (a : -(per : Int) ≤ x) (b : x ≤ per)
    (c : -(per : Int) ≤ y) (d : y ≤ per) :
    -(cell : Int) ≤ x-y ∧ x-y ≤ cell := by
-- BEGIN_PROOF:threshold
  omega
-- END_PROOF:threshold

theorem nearby (cell gap : Nat) (eq : gap = cell + cell)
    (x y z : Int) (p : x-z ≤ (cell : Int)) (q : z-y ≤ (cell : Int)) :
    x-y ≤ (gap : Int) := by
-- BEGIN_PROOF:nearby
  omega
-- END_PROOF:nearby

-- d and D are the minima over all shifts and over shifts compatible
-- with the reference. These two lemmas prove the exact cost law.
variable {X : Type} (miss : X → Nat) (fits : X → Prop) [DecidablePred fits]

theorem floor (d D k : Nat) (free : ∀ x, d ≤ miss x)
    (restricted : ∀ x, fits x → D ≤ miss x) (x : X) :
    min D (d+k) ≤ miss x + (if fits x then 0 else k) := by
  have m := free x
  by_cases h : fits x
  · have r := restricted x h
    rw [ite_eq_left h]
    omega
  · rw [ite_eq_right h]
    omega

theorem ceiling (d D k : Nat) (a b : X)
    (free : miss a=d) (limited : miss b=D) (ok : fits b) :
    ∃ x, miss x + (if fits x then 0 else k) ≤ min D (d+k) := by
  by_cases h : D ≤ d+k
  · refine ⟨b, ?_⟩
    rw [ite_eq_left ok]
    omega
  · refine ⟨a, ?_⟩
    split <;> omega

-- x,y are science gains. a,b are calibration gains. z is shared.
theorem drift (x y a b z r e : Int) (m : x-a ≤ r) (n : b-y ≤ r)
    (p : a-z ≤ e) (q : z-b ≤ e) : x-y ≤ 2*e+2*r := by omega

theorem collision {T : Type} (a b : Nat → T) (i j : Nat)
    (h : ∀ n, n ≠ i → n ≠ j → a n = b n) :
    ∃ f : Nat → T, (∀ n, n ≠ i → f n = a n) ∧ (∀ n, n ≠ j → f n = b n) := by
  refine ⟨fun n => if n = i then b n else a n, ?_, ?_⟩
  · intro n ne
    simp [ne]
  · intro n ne
    by_cases e : n = i
    · simp [e]
    · simp [e,h n e ne]

theorem oneLie (x p q : Int) :
    ∃ b d : Int, x+b=p ∧ -x+b+d=q := by
  exact ⟨p-x,q+2*x-p,by omega,by omega⟩

theorem uncompute (x y : Int) : x+y-y=x := by omega
end CompassGauge276
#print axioms CompassGauge276.passive
#print axioms CompassGauge276.control
#print axioms CompassGauge276.lift
#print axioms CompassGauge276.residual
#print axioms CompassGauge276.exchange
#print axioms CompassGauge276.threshold
#print axioms CompassGauge276.nearby
#print axioms CompassGauge276.floor
#print axioms CompassGauge276.ceiling
#print axioms CompassGauge276.drift
#print axioms CompassGauge276.collision
#print axioms CompassGauge276.oneLie
#print axioms CompassGauge276.uncompute
