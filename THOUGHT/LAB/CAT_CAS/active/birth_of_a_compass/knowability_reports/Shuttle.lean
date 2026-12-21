/-
FRAME: readout
OFF-FRAME: finite opaque operations and one writable register
CARRIER: catalytic_tape
REPRO: python3 -B shuttle_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing reusable updates from conflicting histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Shuttle
variable {X A B : Type}

theorem collision (obs : X → A) (need : X → B) (x y : X)
    (same : obs x = obs y) (apart : need x ≠ need y) :
    ¬ ∃ f : A → B, ∀ z, f (obs z) = need z := by
-- BEGIN_PROOF:collision
  rintro ⟨f,ok⟩
  exact apart ((ok x).symm.trans ((congrArg f same).trans (ok y)))
-- END_PROOF:collision

theorem transport (step : X → A → X) (emit : X → B → X)
    (view : X → X) (rule : A → List B)
    (law : ∀ x a, (rule a).foldl emit (view x) = view (step x a))
    (w : List A) (x : X) :
    (w.flatMap rule).foldl emit (view x) = view (w.foldl step x) := by
-- BEGIN_PROOF:transport
  induction w generalizing x with
  | nil => rfl
  | cons a w ih =>
    simp only [List.flatMap_cons, List.foldl_append, law, List.foldl_cons]
    exact ih _
-- END_PROOF:transport

theorem restore (step : X → A → X) (node : X → X → X)
    (free : A → List A) (side : X → A → List A)
    (first : ∀ x y a, (free a).foldl step (node x y) = node (step x a) y)
    (second : ∀ x y a, (side x a).foldl step (node x y) = node x (step y a))
    (x y : X) (p q : List A) :
    (q.flatMap (side x) ++ p.flatMap free).foldl step (node x y) =
      node (p.foldl step x) (q.foldl step y) := by
-- BEGIN_PROOF:restore
  rw [List.foldl_append]
  have h := transport step step (node x) (side x) (second x) q y
  rw [h]
  exact transport step step (fun z => node z (q.foldl step y))
    free (fun z a => first z _ a) p x
-- END_PROOF:restore

inductive Tree (X : Type) where
  | leaf (x : X)
  | fork (a b c : Tree X)

def value (g : X → X → X → X) : Tree X → X
  | .leaf x => x
  | .fork a b c => g (value g a) (value g b) (value g c)

def leaves : Tree X → List X
  | .leaf x => [x]
  | .fork a b c => leaves a ++ leaves b ++ leaves c

inductive State (X : Type) where
  | start
  | one (x : X)
  | two (x y : X)

def advance (g : X → X → X → X) : State X → X → State X
  | .start, z => .one z
  | .one x, z => .two x z
  | .two x y, z => .one (g x y z)

def agree (g : X → X → X → X) : State X → State X → Prop
  | .start, .start => True
  | .one x, .one y => x = y
  | .two x y, .two u v => ∀ z, g x y z = g u v z
  | _, _ => False

theorem flatten (g : X → X → X → X)
    (mid : ∀ a b c d e, g (g a b c) d e = g a (g b c d) e)
    (right : ∀ a b c d e, g (g a b c) d e = g a b (g c d e))
    (t : Tree X) (s : State X) :
    agree g ((leaves t).foldl (advance g) s) (advance g s (value g t)) := by
-- BEGIN_PROOF:flatten
  induction t generalizing s with
  | leaf x => cases s <;> simp [leaves, value, advance, agree]
  | fork a b c ha hb hc =>
    have lift : ∀ u v : State X, agree g u v → ∀ z, advance g u z = advance g v z := by
      intro u v
      cases u <;> cases v <;> simp [agree, advance]
      all_goals grind
    have applyOne (t' : Tree X) (u v : State X) (h : agree g u v) :
        (leaves t').foldl (advance g) u = (leaves t').foldl (advance g) v := by
      have ne : leaves t' ≠ [] := by
        clear h
        induction t' with
        | leaf => simp [leaves]
        | fork a1 b1 c1 ih _ _ =>
          simp only [leaves]
          cases eq : leaves a1 with
          | nil => exact False.elim (ih eq)
          | cons => simp
      cases eq : leaves t' with
      | nil => exact False.elim (ne eq)
      | cons z zs => simp only [List.foldl_cons, lift _ _ h z]
    simp only [leaves,List.foldl_append,value]
    rw [applyOne b _ _ (ha s),applyOne c _ _ (hb _)]
    have h := hc (advance g (advance g s (value g a)) (value g b))
    cases s <;> cases eq : (leaves c).foldl (advance g) _
      <;> simp only [advance] at eq h ⊢
      <;> rw [eq] at h <;> simp only [agree] at h ⊢
      <;> first | exact h | exact h.trans (right _ _ _ _ _) |
        exact fun z => (h z).trans (mid _ _ _ _ _)
-- END_PROOF:flatten

end Shuttle
#print axioms Shuttle.collision
#print axioms Shuttle.transport
#print axioms Shuttle.restore
#print axioms Shuttle.flatten
