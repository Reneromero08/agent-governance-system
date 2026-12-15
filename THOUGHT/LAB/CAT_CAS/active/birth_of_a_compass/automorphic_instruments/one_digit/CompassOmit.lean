/- Separate necessity on one transcript from necessity across transcripts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh limit266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassOmit
variable {I T W : Type}

-- I indexes allowed measurements. T is a complete reply tape and W a world.
-- Subsets of I can be represented by subtypes. The list may repeat a visit.
def Fits (a : T → I → W → Prop) (t : T) (s : List I) (x : W) : Prop :=
  ∀ i ∈ s, a t i x

def Safe (a : T → I → W → Prop) (nearby : W → W → Prop)
    (t : T) (s : List I) : Prop :=
  ∀ x y, Fits a t s x → Fits a t s y → nearby x y

def Essential (a : T → I → W → Prop) (nearby : W → W → Prop) (t : T) (i : I) : Prop :=
  ∃ x y, (¬ nearby x y) ∧ ∀ j, j ≠ i → a t j x ∧ a t j y

variable {a : T → I → W → Prop} {nearby : W → W → Prop}

theorem hit {t : T} {i : I} {s : List I}
    (needed : Essential a nearby t i) (answer : Safe a nearby t s) : i ∈ s := by
-- BEGIN_PROOF:hit
  obtain ⟨x, y, far, good⟩ := needed
  apply Classical.byContradiction
  intro missed
  have both : ∀ j ∈ s, a t j x ∧ a t j y := by
    intro j hj
    apply good j
    intro e
    exact missed (e ▸ hj)
  exact far (answer x y (fun j hj => (both j hj).1) (fun j hj => (both j hj).2))
-- END_PROOF:hit

theorem adaptive (read : T → List I) (t : T) (F : List I)
    (distinct : F.Nodup) (answer : Safe a nearby t (read t))
    (one : ∀ i ∈ F, Essential a nearby t i) : F.length ≤ (read t).length := by
-- BEGIN_PROOF:adaptive
  exact distinct.length_le_of_subset (fun {_} hi => hit (one _ hi) answer)
-- END_PROOF:adaptive

theorem fixed (s F : List I) (distinct : F.Nodup)
    (answer : ∀ t, Safe a nearby t s)
    (many : ∀ i ∈ F, ∃ t, Essential a nearby t i) : F.length ≤ s.length := by
-- BEGIN_PROOF:fixed
  apply distinct.length_le_of_subset
  intro i hi
  obtain ⟨t, key⟩ := many i hi
  exact hit key (answer t)
-- END_PROOF:fixed

end CompassOmit
#print axioms CompassOmit.hit
#print axioms CompassOmit.adaptive
#print axioms CompassOmit.fixed
