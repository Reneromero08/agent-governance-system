/-
Obstructions to m replies, their universal width bound, and a strict three-reply example.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_alphabet196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Alphabet

/-- A walk of n strict incompatibilities ending at a reading. -/
def Walk {V : Type} (R : V → V → Prop) : Nat → V → Prop
  | 0, _ => True
  | n+1, v => ∃ u, Walk R n u ∧ R u v

theorem boundedMax (P : Nat → Prop) (h : P 0) (n : Nat) :
    ∃ j, j ≤ n ∧ P j ∧ ∀ k, k ≤ n → P k → k ≤ j := by
-- BEGIN_PROOF:boundedMax
  induction n with
  | zero => exact ⟨0,by omega,h,by intros; omega⟩
  | succ n ih =>
    by_cases hit : P (n+1)
    · exact ⟨n+1,by omega,hit,by intros; omega⟩
    obtain ⟨j,hj,pj,largest⟩ := ih
    refine ⟨j,by omega,pj,?_⟩
    intro k hk pk
    have ne : k ≠ n+1 := by intro eq; rw [eq] at pk; exact hit pk
    exact largest k (by omega) pk
-- END_PROOF:boundedMax

/-- Existence of an ordered message assignment. Sensor readings can be infinite in number. -/
theorem ranks {V : Type} (R : V → V → Prop) (m : Nat) :
    (∃ f : V → Nat, (∀ v, f v < m) ∧ (∀ u v, R u v → f u < f v)) ↔
      (∀ v, ¬ Walk R m v) := by
-- BEGIN_PROOF:ranks
  constructor
  · rintro ⟨f,cap,step⟩
    have grows (n : Nat) (v : V) (path : Walk R n v) : n ≤ f v := by
      induction n generalizing v with
      | zero => omega
      | succ n ih =>
        obtain ⟨u,h,edge⟩ := path
        have := ih u h
        have := step u v edge
        omega
    intro v path
    have := grows m v path
    have := cap v
    omega
  · intro stop
    have existsMax (v : V) := boundedMax (fun k => Walk R k v) (by trivial) m
    let f := fun v => Classical.choose (existsMax v)
    have spec (v : V) : f v ≤ m ∧ Walk R (f v) v ∧
        ∀ k, k ≤ m → Walk R k v → k ≤ f v := Classical.choose_spec (existsMax v)
    have cap (v : V) : f v < m := by
      obtain ⟨le,p,_⟩ := spec v
      have ne : f v ≠ m := by intro eq; rw [eq] at p; exact stop v p
      omega
    refine ⟨f,cap,?_⟩
    intro u v edge
    exact (spec v).2.2 (f u+1) (cap u) ⟨u,(spec u).2.1,edge⟩
-- END_PROOF:ranks

def edge {V : Type} (lo hi : V → Rat) (d : Rat) (u v : V) := lo u+d < hi v

/-- All targets at readings in a common rank fit into one interval of width d. -/
theorem cell {V : Type} (lo hi : V → Rat) (d : Rat) (f : V → Nat)
    (step : ∀ u v, edge lo hi d u v → f u < f v)
    (u v : V) (same : f u = f v) : hi v ≤ lo u+d := by
-- BEGIN_PROOF:cell
  apply Classical.byContradiction
  intro bad
  have := step u v (by unfold edge; grind)
  omega
-- END_PROOF:cell

/-- Each additional incompatible reading beyond the first advances
the lower endpoint by more than d-g. -/
theorem spread {V : Type} (lo hi : V → Rat) (d g l u : Rat)
    (bounds : ∀ v, l ≤ lo v ∧ hi v ≤ u ∧ hi v - lo v ≤ g)
    (n : Nat) (v : V) (path : Walk (edge lo hi d) (n+1) v) :
    (n:Rat)*(d-g)+d < u-l := by
-- BEGIN_PROOF:spread
  have growth (k : Nat) (t : V) (p : Walk (edge lo hi d) k t) :
      l+(k:Rat)*(d-g) ≤ lo t := by
    induction k generalizing t with
    | zero => simpa [Rat.add_zero] using (bounds t).1
    | succ k ih =>
      obtain ⟨z,prev,h⟩ := p
      have earlier := ih z prev
      have span := (bounds t).2.2
      unfold edge at h
      rw [Rat.natCast_add, show (↑(1:Nat):Rat) = 1 from rfl]
      grind
  obtain ⟨z,prev,h⟩ := path
  have earlier := growth n z prev
  have top := (bounds v).2.1
  unfold edge at h
  grind
-- END_PROOF:spread

def low (v : Rat) := if v ≤ 0 then -5+v else -5+3*v
def high (v : Rat) := if v ≤ 0 then 5+3*v else 5+v
def answer (v : Rat) := if v ≤ -1 then -4 else if v ≥ 1 then 4 else 0

theorem diamond (v : Rat) (range : -5 ≤ v ∧ v ≤ 5) :
    -10 ≤ low v ∧ high v ≤ 10 ∧ high v-low v ≤ 10 ∧
    answer v-6 ≤ low v ∧ high v ≤ answer v+6 := by
-- BEGIN_PROOF:diamond
  unfold low high answer
  split <;> split <;> try split
  all_goals grind
-- END_PROOF:diamond

theorem strict (d : Rat) (less : d < 12) :
    Walk (edge low high d) 3 5 := by
-- BEGIN_PROOF:strict
  have e (a b : Rat) (h : high b-low a = 12) : edge low high d a b := by
    unfold edge
    grind
  exact ⟨1,⟨-1,⟨-5,by trivial,e _ _ (by decide +kernel)⟩,e _ _ (by decide +kernel)⟩,e _ _ (by decide +kernel)⟩
-- END_PROOF:strict

end Alphabet
#print axioms Alphabet.ranks
#print axioms Alphabet.cell
#print axioms Alphabet.spread
#print axioms Alphabet.diamond
#print axioms Alphabet.strict
