/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
-/
import Std
set_option autoImplicit false
namespace Capacity

theorem combined {S A : Type} (worlds : List S) (need : S → A)
    (outside inside : S → Nat) (r jobs : Nat)
    (ho : ∀ w ∈ worlds, outside w < 2^r)
    (hi : ∀ w ∈ worlds, inside w < 2^jobs)
    (unique : (worlds.map need).Nodup)
    (reader : Nat → A)
    (ok : ∀ w ∈ worlds, reader (outside w * 2^jobs + inside w) = need w) :
    worlds.length ≤ 2^(r + jobs) := by
-- BEGIN_PROOF:combined
  have h : worlds.map need ⊆ (List.range (2^(r+jobs))).map reader := by
    intro label mem
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp mem
    apply List.mem_map.mpr
    refine ⟨outside w * 2^jobs + inside w, List.mem_range.mpr ?_, ok w hw⟩
    rw [Nat.pow_add]
    have a := Nat.add_lt_add_left (hi w hw) (outside w * 2^jobs)
    have b := Nat.mul_le_mul_right (2^jobs) (ho w hw)
    rw [Nat.succ_mul] at b
    exact Nat.lt_of_lt_of_le a b
  simpa using unique.length_le_of_subset h
-- END_PROOF:combined

theorem enough (got outside jobs : Nat)
    (certificate : 2^got ≤ (2:Nat)^(outside+jobs)) : got ≤ outside+jobs := by
-- BEGIN_PROOF:enough
  exact Nat.le_of_not_lt (fun h => (Nat.not_lt_of_ge certificate)
      (Nat.pow_lt_pow_right (by decide) h))
-- END_PROOF:enough

theorem extra (all limited retained slots : Nat)
    (drop : all ≤ retained + slots) (cap : retained ≤ limited) :
    all - limited ≤ slots := by
-- BEGIN_PROOF:extra
  omega
-- END_PROOF:extra

theorem carry {S : Type} (live : S → Prop) (observe : S → Bool) (x y : S)
    (hx : live x) (hy : live y) (same : observe x = observe y) :
    (live x ∧ observe x = observe x) ∧ (live y ∧ observe y = observe x) := by
-- BEGIN_PROOF:carry
  exact ⟨⟨hx,rfl⟩,hy,same.symm⟩
-- END_PROOF:carry

#print axioms combined
#print axioms enough
#print axioms extra
#print axioms carry
end Capacity
