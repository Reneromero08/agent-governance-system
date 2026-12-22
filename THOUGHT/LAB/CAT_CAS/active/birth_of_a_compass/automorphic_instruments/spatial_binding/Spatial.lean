/-
FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: choose a shared spatial measurement to challenge crossed gas records
OFF-FRAME: supplied copy model, local Hecke rule and coherent spatial projection
-/
import Std
set_option autoImplicit false

namespace Spatial

-- A gas fit fixes one of the two single-copy coordinates at each end.
theorem separate (d h : Int) (a : -2 ≤ d) (b : d ≤ 2) :
    d + 3*h = 0 ↔ d = 0 ∧ h = 0 := by
-- BEGIN_PROOF:separate
  omega
-- END_PROOF:separate

variable {I : Type} (rev : I → I) (seen : I → Prop) (odd : Bool)
def obeys (f : I → Int) : Prop :=
  ∀ i, f (rev i) = if odd then -(f i) else f i

def covers : Prop :=
  ∀ i, seen i ∨ seen (rev i) ∨ (odd = true ∧ rev i = i)

-- Work on differences in the coordinates after triangular inversion.
theorem criterion (flip : ∀ i, rev (rev i) = i) :
    covers rev seen odd ↔
    ∀ f, obeys rev odd f → (∀ i, seen i → f i = 0) → ∀ i, f i = 0 := by
-- BEGIN_PROOF:criterion
  classical
  constructor
  · intro cov f law zero i
    have t := law i
    rcases cov i with s | s | ⟨neg,fixed⟩
    · exact zero i s
    · rw [zero _ s] at t
      cases odd <;> simp at t <;> omega
    · rw [fixed,neg] at t
      simp at t
      omega
  · intro test i
    by_cases a : seen i
    · exact Or.inl a
    by_cases b : seen (rev i)
    · exact Or.inr (Or.inl b)
    by_cases c : odd = true ∧ rev i = i
    · exact Or.inr (Or.inr c)
    let f : I → Int := fun j =>
      (if j = i then 1 else 0) + (if rev j = i then (if odd then -1 else 1) else 0)
    have law : obeys rev odd f := by
      intro j
      unfold f
      rw [flip j]
      cases odd <;> by_cases h : j = i <;> by_cases g : rev j = i <;> simp [h,g] <;> split <;> omega
    have zero : ∀ j, seen j → f j = 0 := by
      intro j s
      have h : j ≠ i := by
        intro e
        exact a (e ▸ s)
      have g : rev j ≠ i := by
        intro e
        apply b
        rw [← e, flip j]
        exact s
      simp [f,h,g]
    have t := test f law zero i
    by_cases g : rev i = i
    · have u : odd ≠ true := fun e => c ⟨e,g⟩
      simp [f,g,u] at t
    · simp [f,g] at t
-- END_PROOF:criterion

end Spatial
#print axioms Spatial.separate
#print axioms Spatial.criterion
