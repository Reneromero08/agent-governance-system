/-
FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B spool_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window
-/
import Std
set_option autoImplicit false

namespace Spool

-- Four cells at one junction. Equal margins force one free direction.
theorem marginal (a b c d e f g h : Int)
    (r : a+b=e+f) (s : c+d=g+h) (t : a+c=e+g) :
    b-f = -(a-e) ∧ c-g = -(a-e) ∧ d-h = a-e := by
-- BEGIN_PROOF:marginal
  omega
-- END_PROOF:marginal

-- Mask values are arbitrary integers. Binary choices suffice in the apparatus.
theorem mask (u v w x t : Int) :
    u*t + v*(-t) + w*(-t) + x*t = (u-v-w+x)*t := by
-- BEGIN_PROOF:mask
  simp only [Int.mul_neg, Int.sub_mul, Int.add_mul]
  omega
-- END_PROOF:mask

-- A circle has two marked sites, with a and b unmarked sites in its gaps.
def blind (h a b : Nat) : Prop := h ≤ a+1 ∧ h ≤ b+1
def zeros (h a b : Nat) : Nat := (a+1-h)+(b+1-h)

theorem same (m k j : Nat) (hk : k < m) (hj : j ≤ k+1) :
    blind j m m ∧ blind j k (2*m-k) ∧
    zeros j m m = zeros j k (2*m-k) := by
-- BEGIN_PROOF:same
  unfold blind zeros
  omega
-- END_PROOF:same

theorem contrast (m k : Nat) (hk : k < m) :
    zeros (k+2) k (2*m-k) = zeros (k+2) m m + 1 := by
-- BEGIN_PROOF:contrast
  unfold zeros
  omega
-- END_PROOF:contrast

theorem alternative (m k a b : Nat) (hk : k < m)
    (total : a+b = 2*m) (old : blind (k+1) a b)
    (reply : zeros (k+2) a b = zeros (k+2) m m + 1) :
    (a=k ∧ b=2*m-k) ∨ (b=k ∧ a=2*m-k) := by
-- BEGIN_PROOF:alternative
  unfold blind at old
  unfold zeros at reply
  omega
-- END_PROOF:alternative

#print axioms marginal
#print axioms mask
#print axioms same
#print axioms contrast
#print axioms alternative
end Spool
