/- Probe 7. Integer window endpoints may have different widths.
   The degree condition is exact for the independent edge graph.
   Additional restrictions on the paired observer can remove links.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_window.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000
namespace CompassWindow

def two (x y z : Bool) : Bool := (x && y) || (x && z) || (y && z)

-- Even permutations are 123, 231, 312. Odd ones are 132, 213, 321.
theorem degree : ∀ a b c d e f g h i : Bool,
  (two a b c && two d e f && two g h i &&
   two a d g && two b e h && two c f i) =
  (two (a && e && i) (b && f && g) (c && d && h) ||
   two (a && f && h) (b && d && i) (c && e && g)) := by
-- BEGIN_PROOF:degree
  decide
-- END_PROOF:degree

theorem common : ∀ a b c d e f : Bool,
   two a b c = true → two d e f = true →
   (a && d || b && e || c && f) = true := by
-- BEGIN_PROOF:common
  decide
-- END_PROOF:common

theorem width (y Y z Z r : Int) (h : Y-y+Z-z ≤ 2*r) :
    (Z-y)-(z-Y) ≤ 2*r := by
-- BEGIN_PROOF:width
  omega
-- END_PROOF:width

-- If both x boxes meet one inferred packet of width at most 2r, the
-- lower end of one cannot lie past the other upper end after expansion.
theorem touch (l u m M r : Int) (a : l ≤ M) (b : m ≤ u) (w : M-m ≤ 2*r) :
    l-r ≤ u+r := by
-- BEGIN_PROOF:touch
  omega
-- END_PROOF:touch

-- Sweep any finite family in order of lower endpoint. At insertion of
-- the last member all earlier intervals must still be active.
theorem last {I : Type} (lo hi : I → Int) (r : Int) (k : I)
    (order : ∀ i, lo i ≤ lo k) :
    (∀ i j, lo i - hi j ≤ 2*r) ↔ (∀ j, lo k-r ≤ hi j+r) := by
-- BEGIN_PROOF:last
  constructor
  · intro h j
    have := h k j
    omega
  · intro h i j
    have := order i
    have := h j
    omega
-- END_PROOF:last

theorem expire (h l L : Int) (sorted : l ≤ L) (gone : h < l) : h < L := by
-- BEGIN_PROOF:expire
  omega
-- END_PROOF:expire

theorem cutoff (x y lo hi h r : Int) (left : hi ≤ x+h) (right : y-h ≤ lo)
    (gate : lo-r ≤ hi+r) : y-x ≤ 2*(h+r) := by
-- BEGIN_PROOF:cutoff
  omega
-- END_PROOF:cutoff
end CompassWindow
#print axioms CompassWindow.degree
#print axioms CompassWindow.common
#print axioms CompassWindow.width
#print axioms CompassWindow.touch
#print axioms CompassWindow.last
#print axioms CompassWindow.expire
#print axioms CompassWindow.cutoff
