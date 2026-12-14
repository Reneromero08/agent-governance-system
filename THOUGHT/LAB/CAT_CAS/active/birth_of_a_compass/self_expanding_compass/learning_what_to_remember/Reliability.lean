/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
-/
import Std
set_option autoImplicit false
namespace Reliability

-- The candidate with a single trusted question only requires
-- a support that could have generated that one bit.
theorem independent {I : Type} (q : I -> Bool) (reply : Bool)
    (inside : exists i, q i = true) (outside : exists i, q i = false) :
    exists i, q i = reply := by
-- BEGIN_PROOF:independent
  cases reply
  · exact outside
  · exact inside
-- END_PROOF:independent

-- Two monotone measurements and a single fixed underlying device.
theorem linked {I : Type} (q r : I -> Bool) (monotone : forall s, q s = true -> r s = true) :
    ¬ (exists s, q s = true /\ r s = false) := by
-- BEGIN_PROOF:linked
  rintro ⟨s,a,b⟩
  exact Bool.noConfusion ((monotone s a).symm.trans b)
-- END_PROOF:linked

def cost : List Bool -> Nat
  | [] => 0
  | b::xs => if b then Nat.succ (cost xs) else cost xs

-- Unroll the selected machine with live states unused and spent.
def spent : List Bool -> Bool
  | [] => true
  | b::xs => if b then false else spent xs

def unused : List Bool -> Bool
  | [] => true
  | b::xs => if b then spent xs else unused xs

theorem exhausted (xs : List Bool) : spent xs = true <-> cost xs = 0 := by
-- BEGIN_PROOF:exhausted
  induction xs with
  | nil => exact Iff.intro (fun _ => rfl) (fun _ => rfl)
  | cons b xs ih =>
    cases b
    · exact ih
    · exact Iff.intro (fun h => False.elim (Bool.noConfusion h))
        (fun h => False.elim (Nat.noConfusion h))
-- END_PROOF:exhausted

theorem admissible (xs : List Bool) : unused xs = true <-> cost xs <= 1 := by
-- BEGIN_PROOF:admissible
  induction xs with
  | nil => exact Iff.intro (fun _ => Nat.zero_le 1) (fun _ => rfl)
  | cons b xs ih =>
    cases b
    · exact ih
    · constructor
      · intro h
        exact Nat.succ_le_succ (Nat.le_of_eq ((exhausted xs).mp h))
      · intro h
        exact (exhausted xs).mpr (Nat.eq_zero_of_le_zero (Nat.le_of_succ_le_succ h))
-- END_PROOF:admissible

#print axioms independent
#print axioms linked
#print axioms exhausted
#print axioms admissible
end Reliability
