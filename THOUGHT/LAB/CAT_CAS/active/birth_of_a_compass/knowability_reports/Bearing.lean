/-
FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bearing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test informational necessity between discoveries in anonymous image processing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Bearing

variable {W Q V T : Type}

def Knows (read : W → Q → V) (asked : Q → Prop) (w : W) (target : W → T) : Prop :=
  ∀ y, (∀ q, asked q → read w q = read y q) → target w = target y

theorem missing (read : W → Q → V) (w rival : W) (target : W → T) (cut : Q)
    (agree : ∀ q, q ≠ cut → read w q = read rival q)
    (differ : target w ≠ target rival) (asked : Q → Prop)
    (solved : Knows read asked w target) : asked cut := by
-- BEGIN_PROOF:missing
  apply Classical.byContradiction
  intro skipped
  exact differ (solved rival (fun q h => agree q (fun eq => skipped (eq ▸ h))))
-- END_PROOF:missing

theorem transport (read : W → Q → V) (asked : Q → Prop) (w : W)
    (A B : W → T) (edge : Q) (used : asked edge)
    (reference : Knows read asked w A)
    (unique : ∀ y, A w = A y → read w edge = read y edge → B w = B y) :
    Knows read asked w B := by
-- BEGIN_PROOF:transport
  intro y h
  exact unique y (reference y h) (h edge used)
-- END_PROOF:transport
end Bearing
#print axioms Bearing.missing
#print axioms Bearing.transport
