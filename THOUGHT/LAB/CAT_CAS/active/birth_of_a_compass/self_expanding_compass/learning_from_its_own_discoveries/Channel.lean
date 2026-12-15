/-
FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
-/
import Std
set_option autoImplicit false
namespace Channel69

def eq4 (u v : Int) : Prop := ∃ k : Int, u - v = 4 * k

variable {I : Type}
-- One arbitrary displacement or none on an entire physical word.
def near (r w : I → Int) (a : Int) (e : I) : Prop :=
  ∀ t, t ≠ e → eq4 (r t) (w t + a)

def common (u v : I → Int) : Prop :=
  ∃ (r : I → Int) (a b : Int) (i j : I), near r u a i ∧ near r v b j

def missed (u v : I → Int) : Prop :=
  ∃ (c : Int) (i j : I), ∀ t, t ≠ i → t ≠ j → eq4 (u t) (v t + c)

theorem diff {r x y a b : Int}
    (hx : eq4 r (x + a)) (hy : eq4 r (y + b)) :
    eq4 x (y + (b - a)) := by
-- BEGIN_PROOF:diff
  obtain ⟨p,hp⟩ := hx
  obtain ⟨q,hq⟩ := hy
  exact ⟨q-p, by omega⟩
-- END_PROOF:diff

theorem necessity (u v : I → Int) (h : common u v) : missed u v := by
-- BEGIN_PROOF:necessity
  obtain ⟨r,a,b,i,j,hx,hy⟩ := h
  exact ⟨b-a,i,j,fun t hi hj => diff (hx t hi) (hy t hj)⟩
-- END_PROOF:necessity

theorem produce [DecidableEq I] (u v : I → Int) (h : missed u v) : common u v := by
-- BEGIN_PROOF:produce
  obtain ⟨c,i,j,hc⟩ := h
  refine ⟨fun t => if t = i then v t + c else u t, 0,c,i,j,?_,?_⟩
  · intro t ht
    simp only [ite_eq_right ht]
    exact ⟨0, by omega⟩
  · intro t ht
    by_cases k : t = i
    · simp only [ite_eq_left k]
      exact ⟨0, by omega⟩
    · simp only [ite_eq_right k]
      exact hc t k ht
-- END_PROOF:produce

theorem exact_test [DecidableEq I] (u v : I → Int) : common u v ↔ missed u v := by
-- BEGIN_PROOF:exact_test
  exact ⟨necessity u v, produce u v⟩
-- END_PROOF:exact_test

-- A certificate is relative to its language. Two different response
-- laws providing identical evidence cannot both be identified correctly.
theorem blind_spot {A B C : Type} (f g : A → B) (x : A)
    (differs : f x ≠ g x) (evidence : (A → B) → C)
    (same : evidence f = evidence g) (learn : C → A → B) :
    learn (evidence f) x ≠ f x ∨ learn (evidence g) x ≠ g x := by
-- BEGIN_PROOF:blind_spot
  by_cases h : learn (evidence f) x = f x
  · right
    rw [← same, h]
    exact differs
  · exact Or.inl h
-- END_PROOF:blind_spot

-- Functions a and b are the two complete menus, with a phase added
-- uniformly to the first. A controller may choose each next contact
-- from prior replies. Equal oracles give the same output under any policy.
theorem rotation {Decision : Type} (a b : I → Int) (s : Int)
    (covariant : ∀ t, eq4 (b t) (a t + s))
    (decide : (I → Int) → Decision) :
    decide (fun t => (a t + s) % 4) = decide (fun t => b t % 4) := by
-- BEGIN_PROOF:rotation
  congr 1
  funext t
  obtain ⟨k,hk⟩ := covariant t
  omega
-- END_PROOF:rotation

#print axioms diff
#print axioms necessity
#print axioms produce
#print axioms exact_test
#print axioms blind_spot
#print axioms rotation
end Channel69
