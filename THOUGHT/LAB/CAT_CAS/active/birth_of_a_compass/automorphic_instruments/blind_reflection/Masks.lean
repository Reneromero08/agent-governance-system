/-
FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 2000000

namespace Masks
-- An arbitrary reply can be wrong only at a divisor of the scale.
variable {Law Probe : Type}

def fits (excused : Law → Probe → Prop) (record : Probe → Law)
    (x : Law) : Prop := ∀ p, excused x p ∨ record p = x

theorem fixed (excused : Law → Probe → Prop) (x y : Law) (hne : x ≠ y) :
    (∃ r, fits excused r x ∧ fits excused r y) ↔
      ∀ p, excused x p ∨ excused y p := by
-- BEGIN_PROOF:fixed
  classical
  constructor
  · rintro ⟨r,a,b⟩ p
    rcases a p with h|h
    · exact Or.inl h
    rcases b p with g|g
    · exact Or.inr g
    exact False.elim (hne (h.symm.trans g))
  · intro h
    refine ⟨fun p => if excused x p then y else x, ?_, ?_⟩
    · intro p
      by_cases u : excused x p
      · exact Or.inl u
      exact Or.inr (by simp [u])
    · intro p
      rcases h p with u|u
      · exact Or.inr (by simp [u])
      exact Or.inl u
-- END_PROOF:fixed

def choice (p : Nat) : Prop := p = 3 ∨ p = 5 ∨ p = 7 ∨ p = 11

theorem single (n : Nat) (a : 1 ≤ n) (b : n ≤ 512) :
    ∃ p, choice p ∧ n % p ≠ 0 := by
-- BEGIN_PROOF:single
  by_cases h : n % 3 = 0
  · by_cases i : n % 5 = 0
    · by_cases j : n % 7 = 0
      · exact ⟨11, by unfold choice; decide, by omega⟩
      exact ⟨7, by unfold choice; decide, j⟩
    exact ⟨5, by unfold choice; decide, i⟩
  exact ⟨3, by unfold choice; decide, h⟩
-- END_PROOF:single

def good (a b p : Nat) : Bool := a % p != 0 && b % p != 0

theorem pairs : ∀ a : Fin 39, ∀ b : Fin 30,
    good (13*(a.val+1)) (17*(b.val+1)) 3 ||
    good (13*(a.val+1)) (17*(b.val+1)) 5 ||
    good (13*(a.val+1)) (17*(b.val+1)) 7 ||
    good (13*(a.val+1)) (17*(b.val+1)) 11 := by
-- BEGIN_PROOF:pairs
  decide +kernel
-- END_PROOF:pairs

-- x and y are the scales reported at 17 and 13 (0 for no return).
def survives (x y d : Nat) : Prop :=
  1 ≤ d ∧ d ≤ 512 ∧ (d % 17 = 0 ∨ d = x) ∧ (d % 13 = 0 ∨ d = y)

theorem third (x y : Nat) :
    ∃ p, choice p ∧ ∀ d, survives x y d → d % p ≠ 0 := by
-- BEGIN_PROOF:third
  have both (d p : Nat) (a : 1 ≤ d) (b : d ≤ 512)
      (u : d % 17 = 0) (v : d % 13 = 0) (s : choice p) : d % p ≠ 0 := by
    rcases s with rfl|rfl|rfl|rfl <;> omega
  by_cases e : x = y
  · obtain ⟨p,s,h⟩ := single (if 1 ≤ x ∧ x ≤ 512 then x else 1)
      (by split <;> omega) (by split <;> omega)
    refine ⟨p,s,?_⟩
    rintro d ⟨a,b,u,v⟩
    by_cases t : d = x
    · simp only [show 1 ≤ x ∧ x ≤ 512 by omega] at h
      exact t.symm ▸ h
    exact both d p a b (u.resolve_right t) (v.resolve_right (by omega)) s
  let i : Fin 39 := ⟨if x ≤ 512 then x / 13 - 1 else 0, by split <;> omega⟩
  let j : Fin 30 := ⟨if y ≤ 512 then y / 17 - 1 else 0, by split <;> omega⟩
  have ok : ∃ p, choice p ∧ good (13*(i.val+1)) (17*(j.val+1)) p = true := by
    have r := pairs i j
    simp only [Bool.or_eq_true] at r
    rcases r with ((a|a)|a)|a
    · exact ⟨3,by unfold choice; decide,a⟩
    · exact ⟨5,by unfold choice; decide,a⟩
    · exact ⟨7,by unfold choice; decide,a⟩
    · exact ⟨11,by unfold choice; decide,a⟩
  obtain ⟨p,s,h⟩ := ok
  simp [good] at h
  refine ⟨p,s,?_⟩
  rintro d ⟨a,b,u,v⟩
  rcases u with u|u <;> rcases v with v|v
  · exact both d p a b u v s
  · have hj : d = 17*(j.val+1) := by simp [j, show y ≤ 512 by omega]; omega
    rw [hj]
    exact h.2
  · have hi : d = 13*(i.val+1) := by simp [i, show x ≤ 512 by omega]; omega
    rw [hi]
    exact h.1
  · omega
-- END_PROOF:third
end Masks
#print axioms Masks.fixed
#print axioms Masks.single
#print axioms Masks.pairs
#print axioms Masks.third
