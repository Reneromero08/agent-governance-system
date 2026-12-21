/-
FRAME: readout
OFF-FRAME: bounded discovery in finite anonymous production networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_graft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separating learned applicability from physical access
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Graft

variable {V E : Type}

structure Bench (V E : Type) where
  stock : V → Prop
  on : E → Prop
  left : E → V
  right : E → V

-- The bench already omits the parent. The output map is unknown.
inductive Can (b : Bench V E) (f : E → V) : V → Prop
  | seed (v) (h : b.stock v) : Can b f v
  | make (e) (h : b.on e) (l : Can b f (b.left e))
      (r : Can b f (b.right e)) : Can b f (f e)

def inside (b : Bench V E) (f : E → V) (e : E) :=
  b.on e ∧ Can b f (b.left e) ∧ Can b f (b.right e)

theorem sufficient (b : Bench V E) (f g : E → V)
    (agree : ∀ e, inside b f e → g e = f e)
    (v : V) (h : Can b g v) : Can b f v := by
-- BEGIN_PROOF:sufficient
  induction h with
  | seed x hs => exact .seed x hs
  | make e he _ _ l r =>
    rw [agree e ⟨he,l,r⟩]
    exact .make e he l r
-- END_PROOF:sufficient

theorem preserve (b : Bench V E) (f g : E → V) (t : V)
    (edit : ∀ e, g e = f e ∨ g e = t)
    (v : V) (h : Can b f v) : Can b g v ∨ Can b g t := by
-- BEGIN_PROOF:preserve
  induction h with
  | seed x hs => exact .inl (.seed x hs)
  | make e he _ _ l r =>
    rcases l with hl | done
    · rcases r with hr | done
      · have got := Can.make e he hl hr
        rcases edit e with stay | hit
        · rw [stay] at got
          exact .inl got
        · rw [hit] at got
          exact .inr got
      · exact .inr done
    · exact .inr done
-- END_PROOF:preserve

theorem necessary (b : Bench V E) (f : E → V) (t : V)
    (e : E) (h : inside b f e) :
    ∃ g : E → V, (∀ j, j ≠ e → g j = f j) ∧ Can b g t := by
-- BEGIN_PROOF:necessary
  classical
  let g : E → V := fun j => if j = e then t else f j
  have diff : ∀ j, j ≠ e → g j = f j := by
    intro j hj
    simp [g,hj]
  have edit : ∀ j, g j = f j ∨ g j = t := by
    intro j
    by_cases eq : j = e
    · right
      simp [g,eq]
    · exact .inl (diff j eq)
  refine ⟨g,diff,?_⟩
  rcases preserve b f g t edit _ h.2.1 with l | hit
  · rcases preserve b f g t edit _ h.2.2 with r | hit
    · have made := Can.make e h.1 l r
      have eq : g e = t := by simp [g]
      rw [eq] at made
      exact made
    · exact hit
  · exact hit
-- END_PROOF:necessary

end Graft
#print axioms Graft.sufficient
#print axioms Graft.preserve
#print axioms Graft.necessary
