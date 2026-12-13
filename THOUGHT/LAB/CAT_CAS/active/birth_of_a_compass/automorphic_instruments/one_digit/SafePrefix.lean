/- A shorter certified prefix cannot add a failed coefficient requirement.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prefer214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SafePrefix
variable {World : Type}

def Valid (good : World → Nat → Prop) (w : World) (n : Nat) : Prop :=
  ∀ j, j ≤ n → good w j

def Joint (gas good : World → Nat → Prop) (w : World) (n : Nat) : Prop :=
  gas w n ∧ Valid good w n

theorem shrink (good : World → Nat → Prop) (w : World) (m n : Nat)
    (order : m ≤ n) (ok : Valid good w n) : Valid good w m := by
-- BEGIN_PROOF:shrink
  intro j hj
  exact ok j (Nat.le_trans hj order)
-- END_PROOF:shrink

-- The earlier point must be certified in every allowed world, or keep the proposal.
theorem preserve (gas good : World → Nat → Prop) (allowed : World → Prop)
    (m n : Nat) (order : m ≤ n)
    (choice : m = n ∨ ∀ w, allowed w → gas w m) (w : World) (hw : allowed w) :
    (gas w n → gas w m) ∧ (Joint gas good w n → Joint gas good w m) := by
-- BEGIN_PROOF:preserve
  have step : gas w n → gas w m := by
    intro orig
    cases choice with
    | inl eq => exact eq.symm ▸ orig
    | inr certified => exact certified w hw
  exact ⟨step, fun orig => ⟨step orig.1, shrink good w m n order orig.2⟩⟩
-- END_PROOF:preserve

-- A certificate for the shortest safe prefix dominates every longer prefix
-- for the joint binary score, even if the longer one has lower gas error.
theorem earliest (gas good : World → Nat → Prop) (allowed : World → Prop)
    (safe : Nat → Prop) (m : Nat) (valid : ∀ w, allowed w → gas w m)
    (least : ∀ n, safe n → m ≤ n) (w : World) (hw : allowed w)
    (existsValid : ∃ n, safe n ∧ Joint gas good w n) : Joint gas good w m := by
-- BEGIN_PROOF:earliest
  obtain ⟨n, hn, _, ok⟩ := existsValid
  exact ⟨valid w hw, shrink good w m n (least n hn) ok⟩
-- END_PROOF:earliest

end SafePrefix
#print axioms SafePrefix.shrink
#print axioms SafePrefix.preserve
#print axioms SafePrefix.earliest
