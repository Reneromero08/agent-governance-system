/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
-/
import Std
set_option autoImplicit false
namespace Decision

theorem release {World Answer : Type} (live : World → Prop) (act : World → Answer)
    (w : World) (a : Answer) (survives : live w) (all : ∀ x, live x → act x = a) :
    act w = a := by
-- BEGIN_PROOF:release
  exact all w survives
-- END_PROOF:release

theorem forgotten {World Answer : Type} (later : World → Answer)
    (w v : World) (a : Answer) (conflict : later w ≠ later v) :
    ¬(later w = a ∧ later v = a) := by
-- BEGIN_PROOF:forgotten
  intro h
  exact conflict (h.1.trans h.2.symm)
-- END_PROOF:forgotten

theorem transport {W : Type} (f g : W → W)
    (left : ∀ x, g (f x) = x) (a b : W) (h : f a = f b) : a = b := by
-- BEGIN_PROOF:transport
  exact (left a).symm.trans ((congrArg g h).trans (left b))
-- END_PROOF:transport

theorem resume (spent full : Nat) (early : spent ≤ full) :
    spent + (full - spent) = full := by
-- BEGIN_PROOF:resume
  exact Nat.add_sub_of_le early
-- END_PROOF:resume

theorem trade (cost small high low : Nat) (order : low ≤ high)
    (fit : small + high ≤ cost) : cost - (small + high) ≤ cost - (small + low) := by
-- BEGIN_PROOF:trade
  omega
-- END_PROOF:trade

#print axioms release
#print axioms forgotten
#print axioms transport
#print axioms resume
#print axioms trade
end Decision
