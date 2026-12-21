/-
FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Mirror

-- If two still-tied services can be exchanged in a possible world,
-- a test that separates them there cannot have a known answer at either.
theorem anonymous {W I A : Type} (possible : W → Prop) (reply : W → I → A)
    (a b : I) (swap : ∀ w, possible w → ∃ z, possible z ∧
      reply z a = reply w b ∧ reply z b = reply w a)
    (w : W) (ok : possible w) (diff : reply w a ≠ reply w b) :
    (¬ ∃ x, ∀ t, possible t → reply t a = x) ∧
    (¬ ∃ y, ∀ t, possible t → reply t b = y) := by
-- BEGIN_PROOF:anonymous
  obtain ⟨z,hz,hza,hzb⟩ := swap w ok
  constructor
  · rintro ⟨x,h⟩
    exact diff ((h w ok).trans ((h z hz).symm.trans hza))
  · rintro ⟨y,h⟩
    exact diff (hzb.symm.trans ((h z hz).trans (h w ok).symm))
-- END_PROOF:anonymous

-- Every admissible alignment of two different targets into a cell
-- with distinct source readings forces the same inequality.
theorem forced {W S T A : Type} (possible : W → Prop) (source : S → A)
    (cell : S → Prop) (pull : W → T → S) (reply : W → T → A)
    (a b : T) (apart : a ≠ b)
    (unique : ∀ i j, cell i → cell j → source i = source j → i = j)
    (law : ∀ w, possible w → cell (pull w a) ∧ cell (pull w b) ∧
       (pull w a = pull w b → a = b) ∧
       reply w a = source (pull w a) ∧ reply w b = source (pull w b)) :
    ∀ w, possible w → reply w a ≠ reply w b := by
-- BEGIN_PROOF:forced
  intro w hw eq
  obtain ⟨ha,hb,inj,ra,rb⟩ := law w hw
  exact apart (inj (unique _ _ ha hb (ra.symm.trans (eq.trans rb))))
-- END_PROOF:forced

end Mirror
#print axioms Mirror.anonymous
#print axioms Mirror.forced
