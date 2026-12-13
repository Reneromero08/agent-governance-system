/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
-/
import Std
set_option autoImplicit false
namespace Aperture

abbrev Slot := Fin 16
abbrev Word := Slot → Bool
abbrev Family := List Word

-- This is the neural output of the sealed checkpoint, in low-bit-first order.
def program : Nat := 65534
def window (k j : Slot) : Bool := program.testBit ((j.val + 16 - k.val) % 16)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
theorem emitted : ∀ k j : Slot, window k j = true ↔ j ≠ k := by
-- BEGIN_PROOF:emitted
  decide
-- END_PROOF:emitted

def Within (x y : Word) : Prop := ∀ i, x i = true → y i = true
def support (xs : Family) : Word := fun i => xs.any (fun x => x i)
def restrictTo (xs : Family) (k : Slot) : Family :=
  xs.filter (fun x => (List.finRange 16).all (fun i => !x i || window k i))

theorem membership (xs : Family) (k : Slot) (x : Word) :
    x ∈ restrictTo xs k ↔ x ∈ xs ∧ x k = false := by
-- BEGIN_PROOF:membership
  rw [restrictTo, List.mem_filter, List.all_eq_true]
  constructor
  · rintro ⟨mem, h⟩
    have a := h k (List.mem_finRange k)
    have b : window k k = false := Bool.eq_false_iff.mpr (fun e => (emitted k k).mp e rfl)
    exact ⟨mem, by simpa [b] using a⟩
  · rintro ⟨mem, h⟩
    refine ⟨mem, ?_⟩
    intro i _
    by_cases eq : i = k
    · simp [eq, h]
    · simp [(emitted k i).mpr eq]
-- END_PROOF:membership

-- The family consists of all nonempty stable programs on the current view.
-- The solver keeps only their union and a singleton test. A proper view
-- includes precisely the family members that fit in its selected positions.
inductive Reports : Family → Word → Prop
  | leaf {xs : Family} {x : Word} (mem : x ∈ xs) (sole : ∀ y ∈ xs, y = x) : Reports xs x
  | descend {xs : Family} {x : Word} (k : Slot) (active : support xs k = true)
      (next : Reports (restrictTo xs k) x) : Reports xs x

def Minimal (xs : Family) (x : Word) : Prop :=
  x ∈ xs ∧ ∀ y ∈ xs, Within y x → y = x

theorem sound (xs : Family) (x : Word) (h : Reports xs x) : Minimal xs x := by
-- BEGIN_PROOF:sound
  induction h with
  | leaf mem sole => exact ⟨mem, fun y hy _ => sole y hy⟩
  | @descend ys z k _ _ ih =>
    obtain ⟨hz, hk⟩ := (membership ys k z).mp ih.1
    refine ⟨hz, ?_⟩
    intro y hy sub
    have off : y k = false := Bool.eq_false_iff.mpr (fun eq => by
      have bad := sub k eq
      simp [hk] at bad)
    exact ih.2 y ((membership ys k y).mpr ⟨hy, off⟩) sub
-- END_PROOF:sound

theorem smaller (xs : Family) (k : Slot) (active : support xs k = true) :
    (restrictTo xs k).length < xs.length := by
-- BEGIN_PROOF:smaller
  obtain ⟨z, hz, on⟩ := List.any_eq_true.mp active
  have sub : (restrictTo xs k).Sublist xs := List.filter_sublist
  apply Nat.lt_of_not_le
  intro h
  have mem : z ∈ restrictTo xs k := (sub.eq_of_length_le h).symm ▸ hz
  have off := ((membership xs k z).mp mem).2
  simp [on] at off
-- END_PROOF:smaller

-- Every initial word contains a reported word. Each successful step removes
-- at least one member of the live family, so the construction is finite.
theorem cover (n : Nat) (xs : Family) (x : Word) (len : xs.length ≤ n) (mem : x ∈ xs) :
    ∃ y, Reports xs y ∧ Within y x := by
-- BEGIN_PROOF:cover
  induction n generalizing xs x with
  | zero =>
    have nil := List.eq_nil_of_length_eq_zero (Nat.eq_zero_of_le_zero len)
    simp [nil] at mem
  | succ n ih =>
    have step : ∀ z ∈ xs, Within z x → ∀ k, support xs k = true → z k = false →
        ∃ y, Reports xs y ∧ Within y x := by
      intro z hz sub k active off
      have lt := smaller xs k active
      obtain ⟨y, hy, yz⟩ := ih (restrictTo xs k) z (by omega)
        ((membership xs k z).mpr ⟨hz, off⟩)
      exact ⟨y, Reports.descend k active hy, fun i h => sub i (yz i h)⟩
    by_cases extra : ∃ k, support xs k = true ∧ x k = false
    · obtain ⟨k, active, off⟩ := extra
      exact step x mem (fun _ h => h) k active off
    have sub : ∀ z ∈ xs, Within z x := by
      intro z hz k on
      cases hx : x k with
      | true => rfl
      | false => exact False.elim (extra ⟨k, List.any_eq_true.mpr ⟨z, hz, on⟩, hx⟩)
    by_cases missing : ∃ z ∈ xs, ∃ k, x k = true ∧ z k = false
    · obtain ⟨z, hz, k, on, off⟩ := missing
      exact step z hz (sub z hz) k (List.any_eq_true.mpr ⟨x, mem, on⟩) off
    refine ⟨x, Reports.leaf mem ?_, fun _ h => h⟩
    intro z hz
    funext k
    rw [Bool.eq_iff_iff]
    refine ⟨sub z hz k, ?_⟩
    intro on
    cases h : z k with
    | false => exact False.elim (missing ⟨z, hz, k, on, h⟩)
    | true => rfl
-- END_PROOF:cover

theorem exact_family (xs : Family) (x : Word) : Reports xs x ↔ Minimal xs x := by
-- BEGIN_PROOF:exact_family
  refine ⟨sound xs x, ?_⟩
  intro h
  obtain ⟨y, hy, sub⟩ := cover xs.length xs x (Nat.le_refl _) h.1
  rw [← h.2 y (sound xs y hy).1 sub]
  exact hy
-- END_PROOF:exact_family

def width (x : Word) := ((List.finRange 16).filter x).length

theorem feasible (xs : Family) (limit : Nat) :
    (∃ x ∈ xs, width x ≤ limit) ↔ ∃ y, Reports xs y ∧ width y ≤ limit := by
-- BEGIN_PROOF:feasible
  constructor
  · rintro ⟨x, hx, bound⟩
    obtain ⟨y, hy, sub⟩ := cover xs.length xs x (Nat.le_refl _) hx
    have h := List.length_filter_le y ((List.finRange 16).filter x)
    rw [List.filter_filter] at h
    have eq : (fun i => y i && x i) = y := by
      funext i
      cases q : y i with
      | true => simp [sub i q]
      | false => simp
    rw [eq] at h
    exact ⟨y, hy, Nat.le_trans h bound⟩
  · rintro ⟨y, hy, bound⟩
    exact ⟨y, (sound xs y hy).1, bound⟩
-- END_PROOF:feasible

#print axioms Aperture.emitted
#print axioms Aperture.membership
#print axioms Aperture.sound
#print axioms Aperture.smaller
#print axioms Aperture.cover
#print axioms Aperture.exact_family
#print axioms Aperture.feasible
end Aperture
