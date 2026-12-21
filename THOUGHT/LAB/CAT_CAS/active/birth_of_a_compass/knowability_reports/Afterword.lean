/-
FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Afterword

-- Paths use only observed transitions. Each occurrence in a real log
-- has a suffix leading to the true last context.
inductive Walk {V : Type} (e : V → V → Prop) : V → V → Prop where
  | stay (x : V) : Walk e x x
  | more {x y z : V} : Walk e x y → e y z → Walk e x z

theorem join {V : Type} {e : V → V → Prop} {x y z : V}
    (p : Walk e x y) (q : Walk e y z) : Walk e x z := by
-- BEGIN_PROOF:join
  induction q with
  | stay => exact p
  | more _ h ih => exact Walk.more ih h
-- END_PROOF:join

-- Every vertex is observed. From any feasible end, moving only along
-- recorded transitions preserves reachability from every vertex.
theorem ends {V : Type} {e : V → V → Prop} {t : V}
    (real : ∀ x, Walk e x t) (z : V) : (∀ x, Walk e x z) ↔ Walk e t z := by
-- BEGIN_PROOF:ends
  exact ⟨fun h => h t, fun h x => join (real x) h⟩
-- END_PROOF:ends

-- A closed set with one answer suffices even if the walk need not stop
-- at any particular member. The converse uses reachable vertices.
theorem projected {V A : Type} (e : V → V → Prop) (label : V → A)
    (t : V) (a : A) : (∀ z, Walk e t z → label z = a) ↔
    ∃ S : V → Prop, S t ∧ (∀ u v, S u → e u v → S v) ∧
      (∀ v, S v → label v = a) := by
-- BEGIN_PROOF:projected
  constructor
  · intro h
    exact ⟨Walk e t, Walk.stay t, fun _ _ Hu Huv => Walk.more Hu Huv, h⟩
  · rintro ⟨S, start, closed, same⟩ z path
    apply same
    induction path with
    | stay => exact start
    | more _ h ih => exact closed _ _ ih h
-- END_PROOF:projected

theorem sink {V : Type} {e : V → V → Prop} (x z : V)
    (stop : ∀ y, ¬ e x y) (path : Walk e x z) : z = x := by
-- BEGIN_PROOF:sink
  induction path with
  | stay => rfl
  | more _ h ih =>
    subst_vars
    exact False.elim (stop _ h)
-- END_PROOF:sink

end Afterword
#print axioms Afterword.join
#print axioms Afterword.ends
#print axioms Afterword.projected
#print axioms Afterword.sink
