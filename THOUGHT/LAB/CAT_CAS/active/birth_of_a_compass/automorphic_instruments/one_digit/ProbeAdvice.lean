/- Which messages suffice for a single observation?
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh advice210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace ProbeAdvice
variable {I J K M N : Type}

def Good (e : I → J → K → Prop) (i : I) (s : K → Prop) : Prop :=
  ∃ j, ∀ k, s k → e i j k

def Works (e : I → J → K → Prop) (f : K → M) : Prop :=
  ∀ i m, Good e i (fun k => f k = m)

-- A message must split every subset lacking a common observation.
theorem split (e : I → J → K → Prop) (f : K → M) :
    Works e f ↔ ∀ i s, ¬ Good e i s → ∀ m, ¬ (∀ k, s k → f k = m) := by
-- BEGIN_PROOF:split
  constructor
  · intro h i s bad m same
    obtain ⟨j, win⟩ := h i m
    exact bad ⟨j, fun k hk => win k (same k hk)⟩
  · intro h i m
    apply Classical.byContradiction
    intro bad
    exact h i _ bad m (fun _ a => a)
-- END_PROOF:split

theorem refine (e : I → J → K → Prop) (f : K → M) (g : K → N)
    (decode : N → M) (h : ∀ k, decode (g k) = f k) (ok : Works e f) : Works e g := by
-- BEGIN_PROOF:refine
  intro i n
  obtain ⟨j, win⟩ := ok i (decode n)
  exact ⟨j, fun k hk => win k ((h k).symm.trans (congrArg decode hk))⟩
-- END_PROOF:refine

theorem uncertainty (hard easy : I → J → K → Prop) (f : K → M)
    (inc : ∀ i j k, hard i j k → easy i j k) (h : Works hard f) : Works easy f := by
-- BEGIN_PROOF:uncertainty
  intro i m
  obtain ⟨j, win⟩ := h i m
  exact ⟨j, fun k hk => inc i j k (win k hk)⟩
-- END_PROOF:uncertainty

inductive Site where
  | real1 | real2 | t1 | t5 | t20 | t50 | t100
inductive Size where
  | n11 | n25 | n27 | n28
open Site Size

-- Site 5 at 28 factors is the only comparison that changes.
def rule (padded : Bool) (_ : Unit) (j : Site) (k : Size) : Prop :=
  match k with
  | n11 => True
  | n25 => j = t5 ∨ j = t20
  | n27 => j = t20 ∨ j = t50 ∨ j = t100
  | n28 => j = t1 ∨ (j = t5 ∧ padded = false) ∨ j = t50 ∨ j = t100

theorem obstruction (p : Bool) (s : Size → Prop) :
    Good (rule p) () s ↔ ¬ (s n25 ∧ s n28 ∧ (p = true ∨ s n27)) := by
-- BEGIN_PROOF:obstruction
  constructor
  · rintro ⟨j, ok⟩ ⟨x,y,z⟩
    have a := ok n25 x
    have b := ok n28 y
    have c := ok n27
    cases j <;> simp [rule] at a b c <;> grind
  · intro h
    by_cases x : s n25
    · by_cases y : s n28
      · have z : p = false := by cases p <;> grind
        have w : ¬ s n27 := by grind
        refine ⟨t5, ?_⟩
        intro k
        cases k <;> simp [rule, z, w]
      · refine ⟨t20, ?_⟩
        intro k
        cases k <;> simp [rule, y]
    · refine ⟨t50, ?_⟩
      intro k
      cases k <;> simp [rule, x]
-- END_PROOF:obstruction

theorem criterion (p : Bool) (f : Size → M) :
    Works (rule p) f ↔ ¬ (f n25 = f n28 ∧ (p = true ∨ f n27 = f n28)) := by
-- BEGIN_PROOF:criterion
  constructor
  · intro h bad
    exact (obstruction p _).mp (h () (f n28)) ⟨bad.1, rfl, bad.2⟩
  · intro h i m
    cases i
    apply (obstruction p _).mpr
    rintro ⟨x,y,z⟩
    exact h ⟨x.trans y.symm, z.imp_right (fun q => q.trans y.symm)⟩
-- END_PROOF:criterion

end ProbeAdvice
#print axioms ProbeAdvice.split
#print axioms ProbeAdvice.refine
#print axioms ProbeAdvice.uncertainty
#print axioms ProbeAdvice.obstruction
#print axioms ProbeAdvice.criterion
