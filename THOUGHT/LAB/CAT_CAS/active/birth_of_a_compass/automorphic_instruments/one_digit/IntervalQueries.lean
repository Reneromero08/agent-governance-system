/- Two sites can certify failure, while a common pass can require every reading.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh theory218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace IntervalQueries
set_option maxHeartbeats 2000000

-- Intersect each site's restrictions with the common design domain
-- before encoding the result. Allow the resulting interval to be empty.
def feasible (n : Nat) (l u : Nat → Rat) :=
  ∃ x : Rat, ∀ i, i < n → l i < x ∧ x < u i

theorem maximum (n : Nat) (f : Nat → Rat) (pos : 0 < n) :
    ∃ j, j < n ∧ ∀ i, i < n → f i ≤ f j := by
-- BEGIN_PROOF:maximum
  induction n with
  | zero => omega
  | succ n ih =>
    by_cases h : n = 0
    · refine ⟨0, by omega, ?_⟩
      intro i hi
      have eq : i = 0 := by omega
      grind
    · obtain ⟨j, hj, best⟩ := ih (by omega)
      by_cases last : f n ≤ f j
      · refine ⟨j, by omega, ?_⟩
        intro i hi
        by_cases eq : i = n
        · exact eq.symm ▸ last
        · exact best i (by omega)
      · refine ⟨n, by omega, ?_⟩
        intro i hi
        by_cases eq : i = n
        · grind
        · have a := best i (by omega)
          grind
-- END_PROOF:maximum

-- The two indices may coincide. Equal endpoints already exclude a strict pass.
theorem obstruction (n : Nat) (l u : Nat → Rat) (pos : 0 < n) :
    ¬feasible n l u ↔ ∃ i j, i < n ∧ j < n ∧ u j ≤ l i := by
-- BEGIN_PROOF:obstruction
  constructor
  · intro bad
    obtain ⟨i, hi, a⟩ := maximum n l pos
    obtain ⟨j, hj, b⟩ := maximum n (fun k => -u k) pos
    refine ⟨i, j, hi, hj, ?_⟩
    apply Classical.byContradiction
    intro separated
    apply bad
    refine ⟨(l i + u j)/2, ?_⟩
    intro k hk
    have left := a k hk
    have right := b k hk
    grind
  · rintro ⟨i,j,hi,hj,clash⟩ ⟨x,ok⟩
    have left := (ok i hi).1
    have right := (ok j hj).2
    grind
-- END_PROOF:obstruction

-- If an alternative preserves the offending lower and upper endpoints,
-- no settings at the other sites can give it a common pass.
theorem twoSuffice (n : Nat) (l u : Nat → Rat) (pos : 0 < n)
    (bad : ¬feasible n l u) :
    ∃ i j, i < n ∧ j < n ∧ ∀ a b : Nat → Rat,
      a i = l i → b j = u j → ¬feasible n a b := by
-- BEGIN_PROOF:twoSuffice
  obtain ⟨i,j,hi,hj,clash⟩ := (obstruction n l u pos).mp bad
  refine ⟨i, j, hi, hj, ?_⟩
  intro a b e f
  apply (obstruction n a b pos).mpr
  exact ⟨i, j, hi, hj, by grind⟩
-- END_PROOF:twoSuffice

-- World p changes only coordinate p to (0,1). World n leaves
-- all n coordinates at (-1,0). Every individual interval is nonempty.
def lo (p i : Nat) : Rat := if i = p then 0 else -1
def hi (p i : Nat) : Rat := if i = p then 1 else 0

theorem allNeeded (n : Nat) (many : 2 ≤ n) :
    feasible n (lo n) (hi n) ∧
    (∀ p i, lo p i < hi p i) ∧
    (∀ p, p < n → ¬feasible n (lo p) (hi p) ∧
      ∀ i, i < n → i ≠ p → lo p i = lo n i ∧ hi p i = hi n i) := by
-- BEGIN_PROOF:allNeeded
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨-1/2, ?_⟩
    intro i h
    unfold lo hi
    grind
  · intro p i
    unfold lo hi
    grind
  · intro p hp
    constructor
    · apply (obstruction n (lo p) (hi p) (by omega)).mpr
      by_cases h : p = 0
      · refine ⟨p,1,hp,by omega,?_⟩
        unfold lo hi
        grind
      · refine ⟨p,0,hp,by omega,?_⟩
        unfold lo hi
        grind
    · intro i h ne
      unfold lo hi
      grind
-- END_PROOF:allNeeded

end IntervalQueries
#print axioms IntervalQueries.maximum
#print axioms IntervalQueries.obstruction
#print axioms IntervalQueries.twoSuffice
#print axioms IntervalQueries.allNeeded
