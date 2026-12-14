/- Check one common gas witness against a separate accuracy interval.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh check_heights.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish a passing product from an identified weight
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite interval comparisons for a fitted Euler product
OFF-FRAME: estimates individual Hecke weights given numerical reference bounds
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace AccuracyWitness

variable {I : Type}

def inside (a b x : Rat) := a ≤ x ∧ x ≤ b

def interval (S : Rat → Prop) := ∀ u v x, S u → S v →
    ((u ≤ x ∧ x ≤ v) ∨ (v ≤ x ∧ x ≤ u)) → S x

def snap (a b w : Rat) := if w < a then a else if b < w then b else w

theorem nearest (a b w : Rat) (ordered : a ≤ b) :
    inside a b (snap a b w) ∧ ∀ y, inside a b y →
    ((w ≤ snap a b w ∧ snap a b w ≤ y) ∨ (y ≤ snap a b w ∧ snap a b w ≤ w)) := by
-- BEGIN_PROOF:nearest
  unfold inside snap
  split
  · grind
  · split <;> grind
-- END_PROOF:nearest

-- Each site may initially offer a different accurate weight. A common
-- passing weight w, possibly inaccurate, turns these into a single choice.
theorem common (S : I → Rat → Prop) (a b w : Rat) (ordered : a ≤ b)
    (shape : ∀ i, interval (S i)) (pass : ∀ i, S i w)
    (localFit : ∀ i, ∃ y, inside a b y ∧ S i y) :
    inside a b (snap a b w) ∧ ∀ i, S i (snap a b w) := by
-- BEGIN_PROOF:common
  have h := nearest a b w ordered
  refine ⟨h.1, ?_⟩
  intro i
  obtain ⟨y, hy, fy⟩ := localFit i
  exact shape i w y _ (pass i) fy (h.2 y hy)
-- END_PROOF:common

theorem single (S : I → Rat → Prop) (a b w : Rat) (ordered : a ≤ b)
    (shape : ∀ i, interval (S i)) (pass : ∀ i, S i w)
    (bad : ¬ ∃ x, inside a b x ∧ ∀ i, S i x) :
    ∃ i, ¬ ∃ y, inside a b y ∧ S i y := by
-- BEGIN_PROOF:single
  apply Classical.byContradiction
  intro h
  apply bad
  refine ⟨snap a b w, common S a b w ordered shape pass ?_⟩
  intro i
  exact Classical.byContradiction fun hi => h ⟨i, hi⟩
-- END_PROOF:single

-- A larger set of constraints still admits a common witness on any subset.
theorem restrict (S : I → Rat → Prop) (w : Rat) (pass : ∀ i, S i w) (i j : I) :
    ∃ x, S i x ∧ S j x := by
-- BEGIN_PROOF:restrict
  exact ⟨w, pass i, pass j⟩
-- END_PROOF:restrict

end AccuracyWitness
#print axioms AccuracyWitness.nearest
#print axioms AccuracyWitness.common
#print axioms AccuracyWitness.single
#print axioms AccuracyWitness.restrict
