/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
-/
import Std
set_option autoImplicit false
namespace Diagnosis

abbrev Selection := Nat → Bool

def total (w : Nat → Nat) (x : Selection) : List Nat → Nat
  | [] => 0
  | j :: js => (if x j then w j else 0) ^^^ total w x js

def flip (x : Selection) (i : Nat) : Selection :=
  fun j => if j = i then !(x j) else x j

-- The response of i is in the binary span of the remaining responses.
def Removable (w : Nat → Nat) (bs : List Nat) (i : Nat) : Prop :=
  ∃ x : Selection, x i = false ∧ total w x bs = w i

def Stable (w : Nat → Nat) (bs : List Nat) (x : Selection) : Prop :=
  (∃ i ∈ bs, x i = true) ∧ total w x bs = 0

variable (w : Nat → Nat) (x : Selection) (i : Nat) (bs : List Nat)

theorem absent (h : i ∉ bs) : total w (flip x i) bs = total w x bs := by
-- BEGIN_PROOF:absent
  induction bs with
  | nil => rfl
  | cons j js ih =>
    have ne : j ≠ i := fun hj => h (by simp [hj])
    have hn : i ∉ js := fun hm => h (List.mem_cons_of_mem j hm)
    rw [total, total, ih hn]
    simp [flip, ne]
-- END_PROOF:absent

theorem toggle (nd : bs.Nodup) (h : i ∈ bs) :
    total w (flip x i) bs = total w x bs ^^^ w i := by
-- BEGIN_PROOF:toggle
  induction bs with
  | nil => simp at h
  | cons j js ih =>
    obtain ⟨hn, ht⟩ := List.nodup_cons.mp nd
    by_cases eq : j = i
    · subst j
      rw [total, total, absent w x i js hn]
      cases hx : x i <;> simp [flip, hx, Nat.xor_comm (w i) (total w x js), Nat.xor_assoc]
    · have hm := (List.mem_cons.mp h).resolve_left (Ne.symm eq)
      rw [total, total, ih ht hm, Nat.xor_assoc]
      simp [flip, eq]
-- END_PROOF:toggle

theorem omission (nd : bs.Nodup) (h : i ∈ bs) :
    Removable w bs i ↔ ∃ y, Stable w bs y ∧ y i = true := by
-- BEGIN_PROOF:omission
  constructor
  · rintro ⟨y, hy, hv⟩
    have hi : flip y i i = true := by simp [flip, hy]
    exact ⟨flip y i, ⟨⟨i, h, hi⟩, by rw [toggle w y i bs nd h, hv, Nat.xor_self]⟩, hi⟩
  · rintro ⟨y, ⟨_, hv⟩, hy⟩
    exact ⟨flip y i, by simp [flip, hy], by rw [toggle w y i bs nd h, hv, Nat.zero_xor]⟩
-- END_PROOF:omission

-- Under uniqueness, the count tests feasibility for any length limit.
theorem width (probe : Selection) (limit : Nat) (nd : bs.Nodup)
    (correct : ∀ j ∈ bs, probe j = true ↔ Removable w bs j)
    (stable : Stable w bs x)
    (unique : ∀ y, Stable w bs y → ∀ j ∈ bs, y j = x j) :
    (bs.filter probe).length ≤ limit ↔
      ∃ y, Stable w bs y ∧ (bs.filter y).length ≤ limit := by
-- BEGIN_PROOF:width
  have equal : bs.filter probe = bs.filter x := by
    apply List.filter_congr
    intro j hj
    rw [Bool.eq_iff_iff, correct j hj, omission w j bs nd hj]
    constructor
    · rintro ⟨y, h, hy⟩
      rw [← unique y h j hj]
      exact hy
    · exact fun hx => ⟨x, stable, hx⟩
  rw [equal]
  constructor
  · exact fun h => ⟨x, stable, h⟩
  · rintro ⟨y, hy, bound⟩
    rw [List.filter_congr (l := bs) (unique y hy)] at bound
    exact bound
-- END_PROOF:width

#print axioms Diagnosis.absent
#print axioms Diagnosis.toggle
#print axioms Diagnosis.omission
#print axioms Diagnosis.width

end Diagnosis
