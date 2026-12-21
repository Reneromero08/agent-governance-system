/-
FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_prefix.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace JunctionFreedom

variable {X : Type}
def fits (le : X → X → Prop) (yes no p : X → Prop) : Prop :=
  (∀ a b, le a b → p a → p b) ∧ (∀ a, yes a → p a) ∧ (∀ b, no b → ¬p b)

def unresolved (le : X → X → Prop) (yes no : X → Prop) (x : X) : Prop :=
  (¬ ∃ a, yes a ∧ le a x) ∧ (¬ ∃ b, no b ∧ le x b)

theorem separation (le : X → X → Prop)
    (refl : ∀ x, le x x) (trans : ∀ x y z, le x y → le y z → le x z)
    (yes no : X → Prop) (clean : ∀ a b, yes a → no b → ¬le a b)
    (x y : X) :
    (∃ p, fits le yes no p ∧ p x ∧ ¬p y) ↔
      (¬le x y) ∧ (¬ ∃ b, no b ∧ le x b) ∧ (¬ ∃ a, yes a ∧ le a y) := by
-- BEGIN_PROOF:separation
  constructor
  · rintro ⟨p,⟨m,pos,neg⟩,px,ny⟩
    refine ⟨fun e => ny (m x y e px), ?_, ?_⟩
    · rintro ⟨b,n,e⟩
      exact neg b n (m x b e px)
    · rintro ⟨a,h,e⟩
      exact ny (m a y e (pos a h))
  · rintro ⟨apart,free,openY⟩
    refine ⟨fun z => le x z ∨ ∃ a, yes a ∧ le a z, ⟨?_,?_,?_⟩,
      Or.inl (refl x), fun e => e.elim apart openY⟩
    · rintro a b h (e | ⟨u,t,w⟩)
      · exact Or.inl (trans x a b e h)
      · exact Or.inr ⟨u,t,trans u a b w h⟩
    · exact fun a h => Or.inr ⟨a,h,refl a⟩
    · rintro b n (e | ⟨a,h,t⟩)
      · exact free ⟨b,n,e⟩
      · exact clean a b h n t
-- END_PROOF:separation

theorem implication (le : X → X → Prop)
    (refl : ∀ x, le x x) (trans : ∀ x y z, le x y → le y z → le x z)
    (yes no : X → Prop) (clean : ∀ a b, yes a → no b → ¬le a b)
    (x y : X) (u : unresolved le yes no x) (v : unresolved le yes no y) :
    (∀ p, fits le yes no p → p x → p y) ↔ le x y := by
-- BEGIN_PROOF:implication
  constructor
  · intro h
    apply Classical.byContradiction
    intro n
    obtain ⟨p,f,a,b⟩ := (separation le refl trans yes no clean x y).2 ⟨n,u.2,v.1⟩
    exact b (h p f a)
  · exact fun h _ f => f.1 x y h
-- END_PROOF:implication

theorem identity (le : X → X → Prop)
    (refl : ∀ x, le x x) (trans : ∀ x y z, le x y → le y z → le x z)
    (anti : ∀ x y, le x y → le y x → x = y)
    (yes no : X → Prop) (clean : ∀ a b, yes a → no b → ¬le a b)
    (x y : X) (u : unresolved le yes no x) (v : unresolved le yes no y)
    (same : ∀ p, fits le yes no p → (p x ↔ p y)) : x = y := by
-- BEGIN_PROOF:identity
  apply anti x y
  · exact (implication le refl trans yes no clean x y u v).1 (fun p f => (same p f).1)
  · exact (implication le refl trans yes no clean y x v u).1 (fun p f => (same p f).2)
-- END_PROOF:identity

end JunctionFreedom
#print axioms JunctionFreedom.separation
#print axioms JunctionFreedom.implication
#print axioms JunctionFreedom.identity
