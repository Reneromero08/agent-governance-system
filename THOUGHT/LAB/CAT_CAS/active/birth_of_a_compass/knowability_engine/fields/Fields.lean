/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Fields
open Std Lean.Grind

variable {X Site A Z : Type}

inductive Test (Site A Z : Type) where
  | done : Z → Test Site A Z
  | ask : Site → (A → Test Site A Z) → Test Site A Z

def output (r : Site → A) : Test Site A Z → Z
  | .done z => z
  | .ask j next => output r (next (r j))

theorem same_record (p q : Site → A) (eq : ∀ j, p j = q j)
    (t : Test Site A Z) : output p t = output q t := by
-- BEGIN_PROOF:same_record
  have h : p = q := funext eq
  rw [h]
-- END_PROOF:same_record

theorem any_path (ok : X → Site → A → Prop) (valid : X → Z → Prop)
    (x y : X) (r : Site → A)
    (common : ∀ j, ok x j (r j) ∧ ok y j (r j))
    (different : ∀ z, valid x z → ¬valid y z)
    (t : Test Site A Z) :
    ∃ w, (∀ j, ok w j (r j)) ∧ ¬valid w (output r t) := by
-- BEGIN_PROOF:any_path
  by_cases h : valid x (output r t)
  · exact ⟨y,fun j => (common j).2,different _ h⟩
  · exact ⟨x,fun j => (common j).1,h⟩
-- END_PROOF:any_path

theorem no_joint_reply (left right : A → Prop)
    (no : ∀ z, left z → right z → False) (z : A)
    (possible : left z ∨ right z) : (left z ↔ ¬right z) := by
-- BEGIN_PROOF:no_joint_reply
  exact ⟨no z, fun h => possible.resolve_right h⟩
-- END_PROOF:no_joint_reply

theorem menu (b : Nat) (bound : b ≤ 47) : b < 74-26 := by
-- BEGIN_PROOF:menu
  omega
-- END_PROOF:menu

theorem dimensions : (54-1)+(31-1)-58 = 25 ∧ 26*2+1<54 ∧ 48≤26*2+1 := by
-- BEGIN_PROOF:dimensions
  decide
-- END_PROOF:dimensions

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

theorem positive (p delta w change : R) (floor : p ≤ w)
    (small : delta < p) (bound : -delta ≤ change) : 0 < w+change := by
-- BEGIN_PROOF:positive
  grind
-- END_PROOF:positive

theorem strict_budget (p c eta r d : R)
    (small : c*(2+85*p)*eta < p*(1-d)-c*r) :
    c*(r+2*eta) < p*(1-d-85*eta*c) := by
-- BEGIN_PROOF:strict_budget
  grind
-- END_PROOF:strict_budget

theorem interval (l u x e : R) (lower : l ≤ x) (upper : x ≤ u)
    (narrow : u-l < 2*e) : -2*e < 2*x-(l+u) ∧ 2*x-(l+u) < 2*e := by
-- BEGIN_PROOF:interval
  grind
-- END_PROOF:interval

theorem incompatible (x y z e : R) (gap : 2*e ≤ x-y)
    (fit : x-z < e) : ¬ z-y < e := by
-- BEGIN_PROOF:incompatible
  grind
-- END_PROOF:incompatible

end Fields
