/-
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B certify.py --check
-/
import Std
set_option autoImplicit false
namespace Switch
open Std Lean.Grind

variable {X A B Y : Type}

-- A first reply belongs to a forbidden region whenever a continuation
-- allows two worlds that are too far apart.
def ambiguity (live : X → A → B → Prop) (close : X → X → Prop) (a : A) : Prop :=
  ∃ x y b, live x a b ∧ live y a b ∧ ¬ close x y

theorem switching (left right : X → A → B → Prop) (close : X → X → Prop)
    (L R : A → Prop) [DecidablePred L]
    (hl : ∀ a, ambiguity left close a → L a)
    (hr : ∀ a, ambiguity right close a → R a)
    (apart : ∀ a, L a → R a → False)
    (a : A) (b : B) (x y : X)
    (hx : (if L a then right else left) x a b)
    (hy : (if L a then right else left) y a b) : close x y := by
-- BEGIN_PROOF:switching
  apply Classical.byContradiction
  intro bad
  by_cases h : L a
  · rw [ite_eq_left h] at hx hy
    exact apart a h (hr a ⟨x, y, b, hx, hy, bad⟩)
  · rw [ite_eq_right h] at hx hy
    exact h (hl a ⟨x, y, b, hx, hy, bad⟩)
-- END_PROOF:switching

-- The converse when failure means a shared reading with no acceptable output.
theorem unavoidable (left right : X → A → B → Prop) (valid : X → Y → Prop)
    (a : A)
    (bad : ∀ live, live = left ∨ live = right →
      ∃ x y b, live x a b ∧ live y a b ∧ ∀ z, valid x z → ¬valid y z)
    (route : A → Bool) (read : A → B → Y) :
    ∃ x b, (if route a then right else left) x a b ∧ ¬valid x (read a b) := by
-- BEGIN_PROOF:unavoidable
  let live := if route a then right else left
  have either : live = left ∨ live = right := by
    unfold live
    split <;> simp
  obtain ⟨x,y,b,p,q,h⟩ := bad live either
  by_cases good : valid x (read a b)
  · exact ⟨y,b,q,h _ good⟩
  · exact ⟨x,b,p,good⟩
-- END_PROOF:unavoidable

theorem fixed (live : X → A → Prop) (valid : X → Y → Prop)
    (x y : X) (a : A) (p : live x a) (q : live y a)
    (separate : ∀ z, valid x z → ¬valid y z) (read : A → Y) :
    ∃ w, live w a ∧ ¬valid w (read a) := by
-- BEGIN_PROOF:fixed
  by_cases good : valid x (read a)
  · exact ⟨y,q,separate _ good⟩
  · exact ⟨x,p,good⟩
-- END_PROOF:fixed

-- Counting after proving that each bad row removes two independent coordinates.
theorem menu_size (s b : Nat) (hs : 0 < s) (loss : 2*b ≤ s-1) :
    b < s-s/2 ∧ s/2 + (s-s/2) = s := by
-- BEGIN_PROOF:menu_size
  omega
-- END_PROOF:menu_size

theorem face_cost (k s support constraints : Nat)
    (hk : k = s/2) (one : 0 < k)
    (budget : constraints ≤ 2*(k-1)+1)
    (edge : support ≤ constraints+1) : support ≤ s := by
-- BEGIN_PROOF:face_cost
  omega
-- END_PROOF:face_cost

variable {T : Type} [CommRing T] [LE T] [LT T] [LawfulOrderLT T]
  [IsLinearOrder T] [OrderedRing T]

theorem disjoint (u v a b t : T) (gap : a+b < v-u)
    (h : t-u ≤ a) (g : v-t ≤ b) : False := by
-- BEGIN_PROOF:disjoint
  grind
-- END_PROOF:disjoint

theorem radius (u v t e : T) (p : u-t ≤ e) (q : t-v ≤ e) :
    u-v ≤ 2*e := by
-- BEGIN_PROOF:radius
  grind
-- END_PROOF:radius

end Switch
