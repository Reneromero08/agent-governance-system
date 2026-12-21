/-
FRAME: readout
OFF-FRAME: identifying an original state from destructive experiments
CARRIER: catalytic_tape
REPRO: python3 -B audit_reprise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning observational partitions into new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Reprise

variable {S A : Type}
abbrev Relation (X : Type) := X → X → Prop

def finer (p q : Relation S) := ∀ x y, p x y → q x y

def pull (lamp : S → Bool) (move : A → S → S) (a : A)
    (p : Relation S) : Relation S :=
  fun x y => lamp x = lamp y ∧ p (move a x) (move a y)

def tied (lamp : S → Bool) (move : A → S → S) : List A → Relation S
  | [] => fun x y => lamp x = lamp y
  | a :: w => pull lamp move a (tied lamp move w)

theorem monotone (lamp : S → Bool) (move : A → S → S) (a : A)
    (p q : Relation S) (h : finer p q) :
    finer (pull lamp move a p) (pull lamp move a q) := by
-- BEGIN_PROOF:monotone
  intro x y eq
  exact ⟨eq.1, h _ _ eq.2⟩
-- END_PROOF:monotone

-- Local closure up to refinement dominates all finite scripts.
theorem universal (lamp : S → Bool) (move : A → S → S)
    (kept : Relation S → Prop)
    (home : ∃ p, kept p ∧ finer p (tied lamp move []))
    (closed : ∀ p, kept p → ∀ a, ∃ q, kept q ∧ finer q (pull lamp move a p))
    (w : List A) : ∃ p, kept p ∧ finer p (tied lamp move w) := by
-- BEGIN_PROOF:universal
  induction w with
  | nil => exact home
  | cons a w ih =>
    obtain ⟨p, hp, ref⟩ := ih
    obtain ⟨q, hq, ref'⟩ := closed p hp a
    exact ⟨q,hq,fun x y same => monotone lamp move a p _ ref x y (ref' x y same)⟩
-- END_PROOF:universal

-- A resolving pair survives simultaneous replacement by refinements.
theorem replace (p q u v : Relation S) (a : finer u p) (b : finer v q)
    (resolves : ∀ x y, p x y → q x y → x = y) :
    ∀ x y, u x y → v x y → x = y := by
-- BEGIN_PROOF:replace
  exact fun x y h k => resolves x y (a x y h) (b x y k)
-- END_PROOF:replace

-- A fixed second test exists exactly when it can split every remaining block.
theorem common {O : Type} (first : S → O) (menu : Relation S → Prop) :
    (∃ p, menu p ∧ ∀ x y, first x = first y → p x y → x = y) ↔
    ∃ p, menu p ∧ ∀ z x y, first x = z → first y = z → p x y → x = y := by
-- BEGIN_PROOF:common
  constructor
  · rintro ⟨p, ok, h⟩
    exact ⟨p,ok,fun _ x y hx hy => h x y (hx.trans hy.symm)⟩
  · rintro ⟨p, ok, h⟩
    exact ⟨p,ok,fun x y e => h (first y) x y e rfl⟩
-- END_PROOF:common

end Reprise
#print axioms Reprise.monotone
#print axioms Reprise.universal
#print axioms Reprise.replace
#print axioms Reprise.common
