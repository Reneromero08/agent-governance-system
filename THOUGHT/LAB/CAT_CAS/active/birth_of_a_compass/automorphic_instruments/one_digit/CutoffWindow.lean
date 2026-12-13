/- A sharp cutoff for an interval with affine lower and upper bounds.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cutoff222.py verify --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish location recovery from coefficient recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational certificate for a finite interval projection
OFF-FRAME: estimates individual weights from a reflection model
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CutoffWindow
set_option maxHeartbeats 1000000

variable {I J : Type}
def Ends (low : I → Rat) (high : J → Rat) (lo hi : Rat) : Prop :=
  (∀ i, low i ≤ lo) ∧ (∀ j, hi ≤ high j) ∧ (∃ i, low i = lo) ∧ (∃ j, high j = hi)

-- An interval is narrow exactly when one cross-pair of bounds is narrow.
theorem pair (low : I → Rat) (high : J → Rat) (lo hi w : Rat)
    (h : Ends low high lo hi) :
    hi - lo ≤ w ↔ ∃ i j, high j - low i ≤ w := by
-- BEGIN_PROOF:pair
  obtain ⟨a,b,⟨i,hi'⟩,⟨j,hj'⟩⟩ := h
  constructor
  · intro hw
    exact ⟨i,j,by grind⟩
  · rintro ⟨r,s,hrs⟩
    have p := a r
    have q := b s
    grind
-- END_PROOF:pair

-- At the critical radius every affine width is at least w. One
-- attains w. Constant widths (the two box bounds) exceed w.
def Critical (a m : I → J → Rat) (w t : Rat) : Prop :=
  (∀ i j, (0 < m i j ∧ w ≤ a i j + m i j * t) ∨ (m i j = 0 ∧ w < a i j)) ∧
  (∃ i j, 0 < m i j ∧ a i j + m i j * t = w)

theorem cutoff (a m : I → J → Rat) (w t e : Rat)
    (c : Critical a m w t) :
    (∃ i j, a i j + m i j * e ≤ w) ↔ e ≤ t := by
-- BEGIN_PROOF:cutoff
  constructor
  · rintro ⟨i,j,h⟩
    rcases c.1 i j with ⟨p,q⟩ | ⟨p,q⟩
    · exact Rat.le_of_mul_le_mul_left (c := m i j) (by grind) p
    · rw [p] at h
      grind
  · intro h
    obtain ⟨i,j,p,q⟩ := c.2
    have r := Rat.mul_le_mul_of_nonneg_left h (show 0 ≤ m i j by grind)
    exact ⟨i,j,by grind⟩
-- END_PROOF:cutoff

theorem width (a m : I → J → Rat) (w t e lo hi : Rat)
    (low : I → Rat) (high : J → Rat)
    (c : Critical a m w t) (h : Ends low high lo hi)
    (lin : ∀ i j, high j - low i = a i j + m i j * e) :
    hi - lo ≤ w ↔ e ≤ t := by
-- BEGIN_PROOF:width
  rw [pair low high lo hi w h, ← cutoff a m w t e c]
  simp only [lin]
-- END_PROOF:width

-- Strict admission, weak rejection and weak width bound.
theorem window (start rival t : Rat) (ok : Rat → Prop)
    (h : ∀ e, start < e → (ok e ↔ e ≤ t)) :
    (∃ e, start < e ∧ e ≤ rival ∧ ok e) ↔ start < rival ∧ start < t := by
-- BEGIN_PROOF:window
  constructor
  · rintro ⟨e,he,hd,hp⟩
    have p := (h e he).mp hp
    grind
  · rintro ⟨hd,ht⟩
    by_cases r : rival ≤ t
    · exact ⟨rival, hd, by grind, (h rival hd).mpr r⟩
    · exact ⟨t, ht, by grind, (h t ht).mpr (by grind)⟩
-- END_PROOF:window

end CutoffWindow
#print axioms CutoffWindow.pair
#print axioms CutoffWindow.cutoff
#print axioms CutoffWindow.width
#print axioms CutoffWindow.window
