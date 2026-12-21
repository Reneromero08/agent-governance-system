/-
FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B clasp_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Clasp
variable {I X J : Type}

def bounded (sensor : I → X → Prop) (q : X → Prop) :=
  ∃ i, ∀ x, q x → sensor i x

theorem propagate {A : Type} (sensor : I → X → Prop)
    (cells : A → X → Prop) (q : X → Prop)
    (inputs : ∀ a, bounded sensor (cells a))
    (guard : ∃ a, ∀ x, q x → cells a x) :
    bounded sensor q := by
-- BEGIN_PROOF:propagate
  obtain ⟨a,h⟩ := guard
  obtain ⟨i,p⟩ := inputs a
  exact ⟨i,fun x v => p x (h x v)⟩
-- END_PROOF:propagate

inductive Policy (X J : Type) where
  | leaf (out : J → X → Prop)
  | probe (q : X → Prop) (no yes : Policy X J)

def depth : Policy X J → Nat
  | .leaf _ => 0
  | .probe _ a b => 1 + max (depth a) (depth b)

def sound (s : I → X → Prop) (goal : J → X → Prop)
    (d : X → Prop) : Policy X J → Prop
  | .leaf out => ∀ j, bounded s (out j) ∧ ∀ x, d x → (goal j x ↔ out j x)
  | .probe q a b => bounded s q ∧
      sound s goal (fun x => d x ∧ ¬ q x) a ∧
      sound s goal (fun x => d x ∧ q x) b

theorem spine (s : I → X → Prop) (goal : J → X → Prop)
    (d : X → Prop) (t : Policy X J) (ok : sound s goal d t) :
    ∃ taps : List I, taps.length ≤ depth t ∧
      ∀ j, ∃ i, ∀ x, d x → goal j x →
        (∃ k ∈ taps, s k x) ∨ s i x := by
-- BEGIN_PROOF:spine
  induction t generalizing d with
  | leaf out =>
    refine ⟨[], Nat.le_refl 0, ?_⟩
    intro j
    obtain ⟨⟨i,u⟩,h⟩ := ok j
    exact ⟨i,fun x a g => Or.inr (u x ((h x a).mp g))⟩
  | probe q a b left _ =>
    obtain ⟨⟨k,p⟩,u,_⟩ := ok
    obtain ⟨taps,le,cover⟩ := left _ u
    refine ⟨k::taps, ?_, ?_⟩
    · simp only [List.length_cons, depth]
      omega
    · intro j
      obtain ⟨i,h⟩ := cover j
      refine ⟨i,?_⟩
      intro x ax g
      by_cases hit : q x
      · exact Or.inl ⟨k,by simp,p x hit⟩
      · rcases h x ⟨ax,hit⟩ g with ⟨l,m,v⟩|v
        · exact Or.inl ⟨l, List.mem_cons_of_mem k m, v⟩
        · exact Or.inr v
-- END_PROOF:spine

theorem maximal (s : I → X → Prop) (q : X → Prop) (rank : X → Nat)
    (limit : Nat) (cap : bounded s q)
    (room : ∀ x, q x → rank x < limit)
    (feasible : (X → Prop) → Prop)
    (shrink : ∀ a b : X → Prop, (∀ x, a x → b x) → feasible b → feasible a)
    (left : feasible (fun x => ¬ q x)) :
    ∃ i, feasible (fun x => ¬ (s i x ∧ rank x < limit)) := by
-- BEGIN_PROOF:maximal
  obtain ⟨i,h⟩ := cap
  exact ⟨i,shrink _ _ (fun x u v => u ⟨h x v, room x v⟩) left⟩
-- END_PROOF:maximal

end Clasp
#print axioms Clasp.propagate
#print axioms Clasp.spine
#print axioms Clasp.maximal
