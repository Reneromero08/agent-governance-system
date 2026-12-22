/-
FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B reagent_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Reagent

inductive Recipe (A : Type) where
  | seed : A → Recipe A
  | call : Recipe A → Recipe A → Recipe A

variable {A : Type}
def eval (F : A → A → A) : Recipe A → A
  | .seed a => a
  | .call x y => F (eval F x) (eval F y)

def valid (S : A → Prop) : Recipe A → Prop
  | .seed a => S a
  | .call x y => valid S x ∧ valid S y

def reachable (F : A → A → A) (S : A → Prop) (u : A) : Prop :=
  ∃ p, valid S p ∧ eval F p = u

theorem access (F G : A → A → A) (S : A → Prop) :
    (∀ p, valid S p → eval F p = eval G p) ↔
    (∀ x y, reachable F S x → reachable F S y → F x y = G x y) := by
-- BEGIN_PROOF:access
  constructor
  · intro same x y hx hy
    obtain ⟨a, ha, rfl⟩ := hx
    obtain ⟨b, hb, rfl⟩ := hy
    have h := same (.call a b) ⟨ha, hb⟩
    simp only [eval, same a ha, same b hb] at h ⊢
    exact h
  · intro agree p
    induction p with
    | seed a => intro _; rfl
    | call a b ia ib =>
      intro h
      obtain ⟨ha, hb⟩ := h
      have hxy := agree (eval F a) (eval F b) ⟨a, ha, rfl⟩ ⟨b, hb, rfl⟩
      simp only [eval, ia ha, ib hb] at hxy ⊢
      exact hxy
-- END_PROOF:access

end Reagent
#print axioms Reagent.access
