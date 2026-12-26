/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify24.py --check
-/
import Std
set_option autoImplicit false
namespace E24

-- A and D are endomorphisms of tuples of rows. The assumptions express
-- invertible coordinates and pure multiplication without a matrix library.
theorem mixed_operator {V : Type} (B B' W W' D : V → V)
    (b : ∀ v, B' (B v) = v) (w : ∀ v, W (W' v) = v) (v : V) :
    W' (B' (B (D (W (W' v))))) = W' (D v) := by
-- BEGIN_PROOF:mixed_operator
  rw [w, b]
-- END_PROOF:mixed_operator

theorem transport {V : Type} (W W' D E : V → V)
    (h : ∀ v, W (W' v) = v) (v : V) :
    W' (D (W (W' (E (W v))))) = W' (D (E (W v))) := by
-- BEGIN_PROOF:transport
  rw [h]
-- END_PROOF:transport

theorem shared_product {V : Type} (W W' D E : V → V)
    (h : ∀ v, W (W' v) = v) (comm : ∀ v, D (E v) = E (D v)) (v : V) :
    W' (D (W (W' (E (W v))))) = W' (E (W (W' (D (W v))))) := by
-- BEGIN_PROOF:shared_product
  rw [h, h, comm]
-- END_PROOF:shared_product

theorem separate (x y r e : Int) (a : x-r ≤ e) (b : r-y ≤ e)
    (gap : 2*e < x-y) : False := by
-- BEGIN_PROOF:separate
  omega
-- END_PROOF:separate

theorem lost_answer (x y e : Int) (gap : 2*e < x-y) :
    ¬ ∃ a, x-a ≤ e ∧ a-y ≤ e := by
-- BEGIN_PROOF:lost_answer
  intro h
  obtain ⟨a, u, v⟩ := h
  exact separate x y a e u v gap
-- END_PROOF:lost_answer

theorem hyperplane (t a : Int) (exposed : a ≠ 0) (reply : t * a = 0) : t = 0 := by
-- BEGIN_PROOF:hyperplane
  exact (Int.mul_eq_zero.mp reply).resolve_right exposed
-- END_PROOF:hyperplane

end E24
