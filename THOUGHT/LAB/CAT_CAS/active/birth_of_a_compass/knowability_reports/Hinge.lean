/-
FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B hinge_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Hinge

variable {X P I : Type}

inductive Circuit (I P : Type) where
  | raw (i : I)
  | gate (input : P → Circuit I P)

def evaluate (wire : I → X → Bool) (cell : X → (P → Bool) → Bool) :
    Circuit I P → X → Bool
  | .raw i, x => wire i x
  | .gate children, x => cell x (fun p => evaluate wire cell (children p) x)

def cover (cell : X → (P → Bool) → Bool) (goal : X → Bool) : Prop :=
  ∃ v : X → P → Bool, (∀ x, cell x (v x) = goal x) ∧
    ∀ p, ∃ x, v x p ≠ goal x

theorem barrier (wire : I → X → Bool) (cell : X → (P → Bool) → Bool)
    (goal : X → Bool) (none : ¬cover cell goal)
    (t : Circuit I P) (correct : ∀ x, evaluate wire cell t x = goal x) :
    ∃ i, ∀ x, wire i x = goal x := by
-- BEGIN_PROOF:barrier
  induction t with
  | raw i => exact ⟨i,correct⟩
  | gate cs ih =>
    apply Classical.byContradiction
    intro miss
    apply none
    refine ⟨fun x p => evaluate wire cell (cs p) x, correct, ?_⟩
    intro p
    apply Classical.byContradiction
    intro noError
    apply miss
    apply ih p
    intro x
    apply Classical.byContradiction
    exact fun err => noError ⟨x,err⟩
-- END_PROOF:barrier

def stable (cell : X → (P → Bool) → Bool) (goal : X → Bool) : Prop :=
  ∀ x v w, cell x v = goal x →
    (∀ p, v p = goal x → w p = goal x) → cell x w = goal x

theorem merge (wire : I → X → Bool) (cell : X → (P → Bool) → Bool)
    (goal : X → Bool) (shrink : stable cell goal)
    (v : X → P → Bool) (ok : ∀ x, cell x (v x) = goal x)
    (cs : P → Circuit I P)
    (pieces : ∀ p x, v x p = goal x → evaluate wire cell (cs p) x = goal x) :
    ∀ x, evaluate wire cell (.gate cs) x = goal x := by
-- BEGIN_PROOF:merge
  intro x
  exact shrink x (v x) (fun p => evaluate wire cell (cs p) x)
    (ok x) (fun p => pieces p x)
-- END_PROOF:merge

theorem robust (goal : X → Bool) (answers : I → X → Bool)
    (lo hi : I) (ordered : ∀ i x, (answers lo x = true → answers i x = true) ∧
      (answers hi x = false → answers i x = false)) :
    (∀ i x, answers i x = goal x) ↔
    (∀ x, answers (if goal x then lo else hi) x = goal x) := by
-- BEGIN_PROOF:robust
  constructor
  · exact fun h x => h _ x
  · intro h i x
    have t := h x
    cases e : goal x with
    | true => exact (ordered i x).1 (by simpa [e] using t)
    | false => exact (ordered i x).2 (by simpa [e] using t)
-- END_PROOF:robust

theorem factorTwo (a b n : Nat) (ab : a ≤ b) (bn : b < n) :
    (∃ u v, u ≤ a ∧ v ≤ a ∧ b < u+v ∧ u+v ≤ n) ↔ b < 2*a := by
-- BEGIN_PROOF:factorTwo
  constructor
  · rintro ⟨u,v,h,k,x,y⟩
    omega
  · intro h
    exact ⟨a,b+1-a,by omega,by omega,by omega,by omega⟩
-- END_PROOF:factorTwo

end Hinge
#print axioms Hinge.barrier
#print axioms Hinge.merge
#print axioms Hinge.robust
#print axioms Hinge.factorTwo
