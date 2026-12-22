/-
FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B selvedge_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Selvedge
inductive Tree where
  | bit : Bool → Tree
  | fork : Tree → Tree → Tree

structure Meter (Q : Type) where
  leaf : Bool → Q
  base : Bool → Int
  join : Q → Q → Q
  toll : Q → Q → Int

variable {Q P : Type}

def state (m : Meter Q) : Tree → Q
  | .bit b => m.leaf b
  | .fork l r => m.join (state m l) (state m r)

def bill (m : Meter Q) : Tree → Int
  | .bit b => m.base b
  | .fork l r => bill m l + bill m r + m.toll (state m l) (state m r)

-- B consists of states reached by a leaf or by a join of representatives.
-- R marks the K represented states. There is at most one other state.
theorem spare (m : Meter Q) (n : Meter P) (project : Q → P)
    (R B : Q → Prop)
    (unique : ∀ x y, ¬ R x → ¬ R y → x = y)
    (included : ∀ x, R x → B x)
    (root : ∀ x y, R x → R y → B (m.join x y))
    (base : ∀ b, B (m.leaf b) ∧ project (m.leaf b) = n.leaf b ∧ m.base b = n.base b)
    (tests : ∀ x y, B x → B y → (R x ∨ R y ∨ x = y) →
      project (m.join x y) = n.join (project x) (project y) ∧
      m.toll x y = n.toll (project x) (project y)) (t : Tree) :
    B (state m t) ∧ project (state m t) = state n t ∧ bill m t = bill n t := by
-- BEGIN_PROOF:spare
  induction t with
  | bit b => exact base b
  | fork l r left right =>
    obtain ⟨bl, sl, cl⟩ := left
    obtain ⟨br, sr, cr⟩ := right
    have covered : R (state m l) ∨ R (state m r) ∨ state m l = state m r := by
      by_cases hl : R (state m l)
      · exact Or.inl hl
      by_cases hr : R (state m r)
      · exact Or.inr (Or.inl hr)
      exact Or.inr (Or.inr (unique _ _ hl hr))
    have inside : B (m.join (state m l) (state m r)) := by
      by_cases hj : R (m.join (state m l) (state m r))
      · exact included _ hj
      by_cases hl : R (state m l)
      · by_cases hr : R (state m r)
        · exact root _ _ hl hr
        rw [unique _ _ hj hr]
        exact br
      rw [unique _ _ hj hl]
      exact bl
    obtain ⟨s,c⟩ := tests _ _ bl br covered
    refine ⟨inside, ?_, ?_⟩
    · simp only [state, s, sl, sr]
    · simp only [bill, cl, cr, c, sl, sr]
-- END_PROOF:spare
#print axioms spare
end Selvedge
