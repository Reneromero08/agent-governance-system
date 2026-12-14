/- Arithmetic behind the one-phase gate and a common log-magnitude readout.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_filter224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound a single hidden coordinate before purchasing readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite projection and scalar bounds
OFF-FRAME: leakage and worst-case error for a prescribed filter
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace FilterLaw
open Std Lean.Grind
set_option maxHeartbeats 1000000
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- u is the louder of the two prime powers. Once u >= 1/6000,
-- the next omitted prime has amplitude v >= u/4 for the stated panel.
theorem noBudget (u v c b t : R)
    (hc : 0 ≤ c) (hb : 0 ≤ b) (ht : 100000*t=1)
    (cap : 50*c ≤ 3*u) (cost : 2*v ≤ b)
    (next : 1 ≤ 6000*u -> u ≤ 4*v) :
    c*(1-b) < t+b := by
-- BEGIN_PROOF:noBudget
  have := OrderedRing.mul_nonneg hc hb
  by_cases h : 1 ≤ 6000*u
  · have j := next h
    grind
  · grind
-- END_PROOF:noBudget

-- A finite weighted average of errors stays bounded even when signs
-- are adversarial. Use the absolute value of each real term as x.
theorem mixture (w x : List R) (e : R)
    (hw : w.length = x.length)
    (h : ∀ i, (hi : i < w.length) ->
        0 ≤ w[i] ∧ x[i]'(by grind) ≤ e) :
    (List.zipWith (fun a b => a*b) w x).sum ≤ w.sum * e := by
-- BEGIN_PROOF:mixture
  induction w generalizing x with
  | nil =>
    simp only [List.zipWith_nil_left,List.sum_nil]
    grind
  | cons a w ih =>
    cases x with
    | nil => simp at hw
    | cons b x =>
      have t := h 0 (by simp)
      simp only [List.getElem_cons_zero] at t
      have k := OrderedRing.mul_le_mul_of_nonneg_left t.2 t.1
      have same : w.length = x.length := by simpa using hw
      have d := ih x same (by
        intro i hi
        have j := h (i+1) (by simpa using hi)
        rw [List.getElem_cons_succ,List.getElem_cons_succ] at j
        exact j)
      simp only [List.zipWith_cons_cons,List.sum_cons]
      grind
-- END_PROOF:mixture

-- The desired coefficient contributes with gain one before rescaling.
-- Four upper bounds account for noise, nearby terms, remote terms, aliases.
theorem combine (estimate target a b c d scale upper budget : R)
    (hu : scale ≤ upper) (hn : 0 ≤ a+b+c+d)
    (h1 : estimate-target ≤ scale*(a+b+c+d))
    (h2 : target-estimate ≤ scale*(a+b+c+d))
    (bound : upper*(a+b+c+d) ≤ budget) :
    target-budget ≤ estimate ∧ estimate ≤ target+budget := by
-- BEGIN_PROOF:combine
  have := OrderedRing.mul_le_mul_of_nonneg_right hu hn
  grind
-- END_PROOF:combine

end FilterLaw
#print axioms FilterLaw.noBudget
#print axioms FilterLaw.mixture
#print axioms FilterLaw.combine
