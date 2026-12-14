/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B phase_six.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover equivalent encodings of the island sampler from failed merges
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a pinned software sampler with four choices, synthetic graph families and a supplied rotation
-/
import Std
set_option autoImplicit false
namespace PhaseWindow

def key (x p : Int) := (x + 65536*p) % 262144
def port (x p : Int) := (x / 65536 + p) % 4

-- A rotated sampling window can be represented by a changed word.
theorem emit (x p : Int) : port x p = key x p / 65536 := by
-- BEGIN_PROOF:emit
  unfold port key
  omega
-- END_PROOF:emit

theorem turn (x p i : Int) :
    key ((x + 65536*i) % 4294967296) (p-i) = key x p := by
-- BEGIN_PROOF:turn
  unfold key
  omega
-- END_PROOF:turn

theorem salt (x y p q c : Int) (h : key x p = key y q) :
    key ((x+c) % 4294967296) p = key ((y+c) % 4294967296) q := by
-- BEGIN_PROOF:salt
  unfold key at *
  omega
-- END_PROOF:salt

theorem draw (x y p q : Int) (h : key x p = key y q) :
    key ((1664525*x+1013904223) % 4294967296) p =
    key ((1664525*y+1013904223) % 4294967296) q := by
-- BEGIN_PROOF:draw
  unfold key at *
  omega
-- END_PROOF:draw

#print axioms emit
#print axioms turn
#print axioms salt
#print axioms draw
end PhaseWindow
