/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
-/
import Std
set_option autoImplicit false
namespace FiveReadings

def miss (a b : Bool) : Nat := if a = b then 0 else 1
def distance : List (Bool × Bool) → Nat
  | [] => 0
  | (a,b)::t => miss a b + distance t

-- Can both worlds produce the same response transcript with the
-- two remaining corruption allowances?
def overlap : List (Bool × Bool) → Nat → Nat → Prop
  | [], _, _ => True
  | (a,b)::t, k, m =>
    ∃ (z : Bool) (u v : Nat), miss a z + u ≤ k ∧ miss b z + v ≤ m ∧ overlap t u v

theorem shared (xs : List (Bool × Bool)) (k m : Nat) :
    overlap xs k m ↔ distance xs ≤ k+m := by
-- BEGIN_PROOF:shared
  induction xs generalizing k m with
  | nil => simp [overlap,distance]
  | cons p t ih =>
    rcases p with ⟨a,b⟩
    rw [overlap,distance]
    constructor
    · rintro ⟨z,u,v,hu,hv,h⟩
      have ht := (ih u v).mp h
      have triangle : miss a b ≤ miss a z + miss b z := by
        cases a <;> cases b <;> cases z <;> decide
      omega
    · intro h
      by_cases ok : miss a b ≤ k
      · refine ⟨b,k - miss a b,m,by omega,by simp [miss],(ih _ _).mpr ?_⟩
        omega
      · have sym : miss b a = miss a b := by cases a <;> cases b <;> decide
        have bound : miss a b ≤ 1 := by cases a <;> cases b <;> decide
        refine ⟨a,k,m - miss b a,by simp [miss],by omega,(ih _ _).mpr ?_⟩
        omega
-- END_PROOF:shared

theorem fixed (xs : List (Bool × Bool)) (budget : xs.length = 5) :
    ¬ overlap xs 2 2 ↔ distance xs = 5 := by
-- BEGIN_PROOF:fixed
  have max : ∀ ys : List (Bool × Bool), distance ys ≤ ys.length := by
    intro ys
    induction ys with
    | nil => exact Nat.le_refl _
    | cons p ys ih =>
      rcases p with ⟨a,b⟩
      have bound : miss a b ≤ 1 := by cases a <;> cases b <;> decide
      rw [distance,List.length_cons]
      omega
  have h := max xs
  rw [shared]
  omega
-- END_PROOF:fixed

#print axioms shared
#print axioms fixed
end FiveReadings
