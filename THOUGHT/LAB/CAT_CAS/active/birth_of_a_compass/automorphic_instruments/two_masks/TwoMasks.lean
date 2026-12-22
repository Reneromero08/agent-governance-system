/-
FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
-/
import Std
set_option autoImplicit false

namespace TwoMasks
variable {X Y Q R T : Type}

-- A source has two independent coordinates (x,y). The left mask
-- forgets x and the right mask forgets y. Each query can be arbitrary.
def answer (left : Q → Y → R) (right : Q → X → R)
    (a b : X × Y) (query : Sum Q Q) : R :=
  match query with
  | .inl q => left q a.2
  | .inr q => right q b.1

def transcript (left : Q → Y → R) (right : Q → X → R)
    (choose : List R → Sum Q Q) (a b : X × Y) : Nat → List R
  | 0 => []
  | n+1 =>
    let past := transcript left right choose a b n
    answer left right a b (choose past) :: past

theorem splice (left : Q → Y → R) (right : Q → X → R)
    (choose : List R → Sum Q Q) (a b : X × Y) (n : Nat) :
    transcript left right choose a b n =
    transcript left right choose (b.1,a.2) (b.1,a.2) n := by
-- BEGIN_PROOF:splice
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [transcript, ih]
    cases choose (transcript left right choose (b.1,a.2) (b.1,a.2) n) <;> rfl
-- END_PROOF:splice

theorem noAlarm (left : Q → Y → R) (right : Q → X → R)
    (choose : List R → Sum Q Q) (accept : List R → Prop) (n : Nat)
    (valid : ∀ w, accept (transcript left right choose w w n)) (a b : X × Y) :
    accept (transcript left right choose a b n) := by
-- BEGIN_PROOF:noAlarm
  rw [splice]
  exact valid _
-- END_PROOF:noAlarm

-- A trusted extra read at the left source must distinguish x at fixed y.
def checks (tag : X → Y → T) : Prop :=
  ∃ judge : Y → X → T → Prop, ∀ x y z, judge y z (tag x y) ↔ x = z

theorem tagLaw (tag : X → Y → T) :
    checks tag ↔ ∀ y x z, tag x y = tag z y → x = z := by
-- BEGIN_PROOF:tagLaw
  constructor
  · rintro ⟨judge,h⟩ y x z e
    apply (h x y z).mp
    rw [e]
    exact (h z y z).mpr rfl
  · intro h
    refine ⟨fun y z t => t = tag z y, ?_⟩
    intro x y z
    exact ⟨h y x z, fun e => congrArg (fun v => tag v y) e⟩
-- END_PROOF:tagLaw

theorem noBit (tag : Fin 3 → Fin 3 → Bool) : ¬ checks tag := by
-- BEGIN_PROOF:noBit
  intro h
  have inj := (tagLaw tag).mp h 0
  have a : tag 0 0 ≠ tag 1 0 := fun e => (by decide : (0:Fin 3) ≠ 1) (inj 0 1 e)
  have b : tag 1 0 ≠ tag 2 0 := fun e => (by decide : (1:Fin 3) ≠ 2) (inj 1 2 e)
  have c : tag 0 0 ≠ tag 2 0 := fun e => (by decide : (0:Fin 3) ≠ 2) (inj 0 2 e)
  cases h0 : tag 0 0 <;> cases h1 : tag 1 0 <;> cases h2 : tag 2 0 <;>
    simp_all
-- END_PROOF:noBit

theorem trit : checks (fun (x _ : Fin 3) => x) := by
-- BEGIN_PROOF:trit
  exact (tagLaw _).mpr (fun _ _ _ e => e)
-- END_PROOF:trit

end TwoMasks
#print axioms TwoMasks.splice
#print axioms TwoMasks.noAlarm
#print axioms TwoMasks.tagLaw
#print axioms TwoMasks.noBit
#print axioms TwoMasks.trit
