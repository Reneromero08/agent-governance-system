/- Which readings determine a task at one realized world?
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh questions218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Disclosures
set_option maxHeartbeats 2000000

variable {World Site : Type} (same : World → Site → Prop) (correct : World → Prop)

-- World ranges over admissible alternatives. correct means the answer
-- agrees with the realized answer. same means agreement at one site.
def Resolved (ask : Site → Prop) : Prop :=
  ∀ w, (∀ j, ask j → same w j) → correct w

theorem hitting (ask : Site → Prop) : Resolved same correct ask ↔
    ∀ w, ¬correct w → ∃ j, ask j ∧ ¬same w j := by
-- BEGIN_PROOF:hitting
  constructor
  · intro h w bad
    apply Classical.byContradiction
    intro none
    apply bad
    apply h w
    intro j hj
    exact Classical.byContradiction (fun x => none ⟨j,hj,x⟩)
  · intro h w agrees
    apply Classical.byContradiction
    intro bad
    obtain ⟨j,hj,miss⟩ := h w bad
    exact miss (agrees j hj)
-- END_PROOF:hitting

theorem forced (ask : Site → Prop) (ok : Resolved same correct ask)
    (p : Site) (w : World) (bad : ¬correct w)
    (rest : ∀ j, j ≠ p → same w j) : ask p := by
-- BEGIN_PROOF:forced
  obtain ⟨j,hj,miss⟩ := (hitting same correct ask).mp ok w bad
  have eq : j = p := Classical.byContradiction (fun ne => miss (rest j ne))
  exact eq ▸ hj
-- END_PROOF:forced

theorem exactSet (need : Site → Prop) (enough : Resolved same correct need)
    (essential : ∀ p, need p → ∃ w, ¬correct w ∧ ∀ j, j ≠ p → same w j)
    (ask : Site → Prop) : Resolved same correct ask ↔ ∀ j, need j → ask j := by
-- BEGIN_PROOF:exactSet
  constructor
  · intro ok j hj
    obtain ⟨w,bad,rest⟩ := essential j hj
    exact forced same correct ask ok j w bad rest
  · intro sub w h
    exact enough w (fun j hj => h j (sub j hj))
-- END_PROOF:exactSet

end Disclosures
#print axioms Disclosures.hitting
#print axioms Disclosures.forced
#print axioms Disclosures.exactSet
