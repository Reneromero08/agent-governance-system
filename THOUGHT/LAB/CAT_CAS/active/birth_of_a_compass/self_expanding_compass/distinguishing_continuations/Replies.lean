/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
-/
import Std
set_option autoImplicit false
namespace Replies

theorem fixed (resolved once exclusive joint hits : Nat)
    (one : once ≤ resolved) (privateHit : once ≤ exclusive)
    (cost : once + 2 * (resolved - once) ≤ hits)
    (capacity : hits ≤ 2 * exclusive + 3 * joint) :
    2 * resolved ≤ 3 * (exclusive + joint) := by
-- BEGIN_PROOF:fixed
  omega
-- END_PROOF:fixed

theorem penultimate (hit : Nat) (signedStates : 2 * hit ≤ 4) : hit ≤ 2 := by
-- BEGIN_PROOF:penultimate
  omega
-- END_PROOF:penultimate

theorem adaptive (worlds earlier last next : Nat)
    (count : worlds ≤ 3 * earlier + next + last)
    (one : last ≤ 1) (two : next ≤ 2) :
    worlds + 3 ≤ 3 * (earlier + 2) := by
-- BEGIN_PROOF:adaptive
  omega
-- END_PROOF:adaptive

theorem indistinguishable {World Obs : Type} (f : World → Obs) (g : Obs → World)
    (a b : World) (same : f a = f b) (different : a ≠ b) :
    ¬(g (f a) = a ∧ g (f b) = b) := by
-- BEGIN_PROOF:indistinguishable
  intro h
  exact different (h.1.symm.trans ((congrArg g same).trans h.2))
-- END_PROOF:indistinguishable

theorem update {World Obs : Type} (possible : World → Prop) (observe : World → Obs)
    (w : World) (live : possible w) (reply : Obs) (correct : observe w = reply) :
    (fun a => possible a ∧ observe a = reply) w := by
-- BEGIN_PROOF:update
  exact ⟨live,correct⟩
-- END_PROOF:update

#print axioms fixed
#print axioms penultimate
#print axioms adaptive
#print axioms indistinguishable
#print axioms update
end Replies
