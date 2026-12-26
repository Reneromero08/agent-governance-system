/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify25.py --check
-/
import Std
set_option autoImplicit false
namespace E25

-- Each pair is an occupied count and an upper capacity from a rank test.
def obeys (a : Nat × Nat) : Prop := a.1 ≤ a.2

theorem total (items : List (Nat × Nat))
    (h : ∀ a ∈ items, obeys a) :
    (items.map Prod.fst).sum ≤ (items.map Prod.snd).sum := by
-- BEGIN_PROOF:total
  induction items with
  | nil => exact Nat.le_refl _
  | cons a rest ih =>
    have ha : a.1 ≤ a.2 := h a (by simp)
    have hr := ih (fun b hb => h b (List.mem_cons_of_mem _ hb))
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add ha hr
-- END_PROOF:total

theorem saturation (items : List (Nat × Nat))
    (h : ∀ a ∈ items, obeys a)
    (e : (items.map Prod.fst).sum = (items.map Prod.snd).sum) :
    ∀ a ∈ items, a.1 = a.2 := by
-- BEGIN_PROOF:saturation
  induction items with
  | nil => simp
  | cons a rest ih =>
    have ha : a.1 ≤ a.2 := h a (by simp)
    have tail : ∀ b ∈ rest, obeys b := fun b hb => h b (List.mem_cons_of_mem _ hb)
    have hr := total rest tail
    simp only [List.map_cons, List.sum_cons] at e
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hrest
    · omega
    · exact ih tail (by omega) b hrest
-- END_PROOF:saturation

theorem insufficient (items : List (Nat × Nat))
    (h : ∀ a ∈ items, obeys a)
    (gap : (items.map Prod.snd).sum < (items.map Prod.fst).sum) : False := by
-- BEGIN_PROOF:insufficient
  exact Nat.not_lt_of_le (total items h) gap
-- END_PROOF:insufficient

theorem transport {V : Type} (W J E : V → V)
    (right : ∀ x, W (J x) = x) (v : V) :
    W (J (E (W v))) = E (W v) := by
-- BEGIN_PROOF:transport
  rw [right]
-- END_PROOF:transport

theorem mass {V A : Type} (W J E : V → V) (f : V → A)
    (right : ∀ x, W (J x) = x) (norm : ∀ x, f (W x) = f x) (v : V) :
    f (J (E (W v))) = f (E (W v)) := by
-- BEGIN_PROOF:mass
  exact (norm _).symm.trans (congrArg f (right _))
-- END_PROOF:mass

theorem phase_change {V A : Type} (L : V → A) (S T W : V → V)
    (left : ∀ x, T (S x) = x) (v : V) :
    L (T (S (W v))) = L (W v) := by
-- BEGIN_PROOF:phase_change
  rw [left]
-- END_PROOF:phase_change

end E25
