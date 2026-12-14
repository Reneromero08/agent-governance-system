/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
-/
import Std
set_option autoImplicit false
namespace Inverse

abbrev Pair := Bool × Bool

def diff (a b : Bool) : Nat := if a = b then 0 else 1

def spent : List (Pair × Pair) → Nat
  | [] => 0
  | (a,b)::xs => diff a.1 b.1 + diff a.2 b.2 + spent xs

-- On nonempty support, the learned containment law emits true on
-- the complement exactly when this coordinate is absent.
def readings (d : Nat) (member : Bool) (others : Nat) : Pair :=
  match d with
  | 0 => (decide (others = 0), !member)
  | 1 => (member,decide (0 < others))
  | 2 => (member,decide (others % 2 = 1))
  | _ => (member,decide (others = 1))

def decode (d : Nat) (x : Pair) : Bool := if d = 0 then !x.2 else x.1

theorem invert (d : Nat) (m : Bool) (k : Nat) :
    decode d (readings d m k) = m := by
-- BEGIN_PROOF:invert
  match d with
  | 0 | 1 | 2 | n+3 => simp [decode,readings]
-- END_PROOF:invert

theorem localBound (f : Pair → Bool) (a b : Pair) :
    diff (f a) (f b) ≤ diff a.1 b.1 + diff a.2 b.2 := by
-- BEGIN_PROOF:localBound
  by_cases h : a = b
  · simp [h,diff]
  have tiny : diff (f a) (f b) ≤ 1 := by unfold diff; split <;> omega
  apply Nat.le_trans tiny
  by_cases h1 : a.1 = b.1
  · have h2 : a.2 ≠ b.2 := fun h2 => h (Prod.ext h1 h2)
    simp [diff,h1,h2]
  · simp [diff,h1]
-- END_PROOF:localBound

-- Produce each decoded coordinate directly or flip it at cost one.
inductive Generated : Nat → List Bool → List Bool → Prop
  | nil (n : Nat) : Generated n [] []
  | cons {n : Nat} {as bs : List Bool} (a b : Bool) :
      diff a b ≤ n → Generated (n - diff a b) as bs → Generated n (a::as) (b::bs)

theorem generate (f : Pair → Bool) (xs : List (Pair × Pair)) (n : Nat)
    (good : spent xs ≤ n) :
    Generated n (xs.map fun x => f x.2) (xs.map fun x => f x.1) := by
-- BEGIN_PROOF:generate
  induction xs generalizing n with
  | nil => exact Generated.nil n
  | cons x xs ih =>
    obtain ⟨a,b⟩ := x
    simp only [spent] at good
    simp only [List.map_cons]
    have p := localBound f b a
    have sym (i j : Bool) : diff i j = diff j i := by simp [diff,eq_comm]
    rw [sym b.1 a.1,sym b.2 a.2] at p
    apply Generated.cons
    · omega
    · apply ih
      omega
-- END_PROOF:generate

theorem exactFilter (d : Nat) (xs : List (Pair × Pair)) (cost n : Nat) :
    (Generated n (xs.map fun x => decode d x.2) (xs.map fun x => decode d x.1)
       ∧ spent xs + cost ≤ n) ↔ spent xs + cost ≤ n := by
-- BEGIN_PROOF:exactFilter
  exact ⟨And.right,fun h => ⟨generate (decode d) xs n (by omega),h⟩⟩
-- END_PROOF:exactFilter

#print axioms invert
#print axioms localBound
#print axioms generate
#print axioms exactFilter
end Inverse
