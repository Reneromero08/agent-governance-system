/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace Remember

-- If each conflict cut counts a subset of a finite total, the two
-- tests cannot disagree. This certifies a behavioral equivalence.
theorem terminal (t m : Nat) (h : m ≤ t) : (m = t ↔ ¬ (t > m)) := by
-- BEGIN_PROOF:terminal
  constructor
  · intro g
    rw [g]
    exact Nat.lt_irrefl _
  · intro g
    exact Nat.le_antisymm h (Nat.le_of_not_lt g)
-- END_PROOF:terminal

theorem bounded (t m : Nat) (h : ∃ r, t = m + r) : m ≤ t := by
-- BEGIN_PROOF:bounded
  obtain ⟨r,hr⟩ := h
  rw [hr]
  exact Nat.le_add_right _ _
-- END_PROOF:bounded

-- A deterministic composition cannot differentiate two states
-- already identical on all input readings.
theorem product {S X Y : Type} (f g : S → X) (combine : X → X → Y)
    {s t : S} (a : f s = f t) (b : g s = g t) :
    combine (f s) (g s) = combine (f t) (g t) := by
-- BEGIN_PROOF:product
  rw [a,b]
-- END_PROOF:product

theorem needed {P X : Type} (valid : P → X → Prop) (p : P) (x : X)
    (past : List X) (fails : ¬ valid p x) :
    ¬ (∀ a ∈ x :: past, valid p a) := by
-- BEGIN_PROOF:needed
  exact fun h => fails (h x List.mem_cons_self)
-- END_PROOF:needed

#print axioms terminal
#print axioms bounded
#print axioms product
#print axioms needed
end Remember
