/- When one reading is necessary and sufficient for exclusion.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pivot216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace PivotCell
variable {World Index : Type}

def Admits (ok : World → Prop) (matchesAt : World → Index → Prop) (sel : Index → Prop) :=
  ∃ w, ok w ∧ ∀ j, sel j → matchesAt w j

theorem forget (ok : World → Prop) (obs : World → Index → Prop) (a b : Index → Prop)
    (sub : ∀ j, a j → b j) (yes : Admits ok obs b) : Admits ok obs a := by
-- BEGIN_PROOF:forget
  obtain ⟨w,hw,h⟩ := yes
  exact ⟨w,hw,fun j hj => h j (sub j hj)⟩
-- END_PROOF:forget

-- Index ranges over the recorded labels. A and B can be distinct
-- possibilities anywhere inside the common prior box.
theorem pivot (ok : World → Prop) (obs : World → Index → Prop) (p : Index)
    (alone : ∀ w, ok w → ¬ obs w p)
    (other : Admits ok obs (fun j => j ≠ p)) (sel : Index → Prop) :
    Admits ok obs sel ↔ ¬ sel p := by
-- BEGIN_PROOF:pivot
  constructor
  · rintro ⟨w,h,reads⟩ picked
    exact alone w h (reads p picked)
  · intro absent
    apply forget ok obs sel _ _ other
    intro j hj eq
    exact absent (eq ▸ hj)
-- END_PROOF:pivot

theorem mixed (ok bad : World → Prop) (obs : World → Index → Prop)
    (yes : Admits ok obs (fun _ => True)) (no : Admits bad obs (fun _ => True))
    (sel : Index → Prop) : Admits ok obs sel ∧ Admits bad obs sel := by
-- BEGIN_PROOF:mixed
  exact ⟨forget ok obs sel _ (fun _ _ => trivial) yes, forget bad obs sel _ (fun _ _ => trivial) no⟩
-- END_PROOF:mixed
end PivotCell
#print axioms PivotCell.forget
#print axioms PivotCell.pivot
#print axioms PivotCell.mixed
