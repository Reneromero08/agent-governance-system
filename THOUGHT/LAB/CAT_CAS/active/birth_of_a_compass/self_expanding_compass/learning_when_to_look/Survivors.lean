/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Survivors54

-- A candidate specifies the base residue of each reading and its combined
-- phase and defect bit. Unknown base signs are free, even on unqueried dates.
structure Law where
  cell : Nat → Nat
  flip : Nat → Bool

def predict (a : Law) (x : Nat → Bool) (t : Nat) : Bool :=
  Bool.xor (a.flip t) (x (a.cell t))

def fits (r : Nat → Option Bool) (a : Law) (x : Nat → Bool) : Prop :=
  ∀ t b, r t = some b → predict a x t = b

def consistent (r : Nat → Option Bool) (a : Law) : Prop :=
  ∀ s t b c, r s = some b → r t = some c → a.cell s = a.cell t →
    Bool.xor (a.flip s) b = Bool.xor (a.flip t) c

theorem undo (f x b : Bool) : Bool.xor f x = b ↔ x = Bool.xor f b := by
-- BEGIN_PROOF:undo
  cases f <;> cases x <;> cases b <;> decide
-- END_PROOF:undo

theorem alive (r : Nat → Option Bool) (a : Law) :
    consistent r a ↔ ∃ x, fits r a x := by
-- BEGIN_PROOF:alive
  constructor
  · intro h
    classical
    let x : Nat → Bool := fun j =>
      decide (∃ s b, r s = some b ∧ a.cell s = j ∧ Bool.xor (a.flip s) b = true)
    refine ⟨x,?_⟩
    intro t c ht
    apply (undo _ _ _).mpr
    cases e : Bool.xor (a.flip t) c
    · apply Bool.eq_false_iff.mpr
      intro k
      obtain ⟨s,b,hs,f,u⟩ := of_decide_eq_true k
      rw [h s t b c hs ht f,e] at u
      contradiction
    · exact decide_eq_true ⟨t,c,ht,rfl,e⟩
  · rintro ⟨x,hx⟩ s t b c hs ht eq
    have l := (undo (a.flip s) (x (a.cell s)) b).mp (hx s b hs)
    have m := (undo (a.flip t) (x (a.cell t)) c).mp (hx t c ht)
    rw [← l,← m,eq]
-- END_PROOF:alive

theorem extra (r : Nat → Option Bool) (a : Law) (x : Nat → Bool)
    (h : fits r a x) (t : Nat)
    (unknown : ∀ s b, r s = some b → a.cell s ≠ a.cell t) :
    ∃ y, fits r a y ∧ predict a x t ≠ predict a y t := by
-- BEGIN_PROOF:extra
  let y : Nat → Bool := fun j => if j = a.cell t then !(x j) else x j
  refine ⟨y,?_,?_⟩
  · intro s b hs
    rw [← h s b hs]
    simp [predict,y,unknown s b hs]
  · simp only [predict,y,ite_true]
    cases a.flip t <;> cases x (a.cell t) <;> decide
-- END_PROOF:extra

theorem force (r : Nat → Option Bool) (admitLaw : Law → Prop)
    (t : Nat) (v : Bool) :
    (∀ a x, admitLaw a → fits r a x → predict a x t = v) ↔
    (∀ a, admitLaw a → consistent r a →
      ∃ s b, r s = some b ∧ a.cell s = a.cell t ∧
      Bool.xor (a.flip t) (Bool.xor (a.flip s) b) = v) := by
-- BEGIN_PROOF:force
  constructor
  · intro answer a ha live
    obtain ⟨x,hx⟩ := (alive r a).mp live
    have seen : ∃ s b, r s = some b ∧ a.cell s = a.cell t := by
      apply Classical.byContradiction
      intro none
      obtain ⟨y,hy,difference⟩ := extra r a x hx t (fun s b hs eq => none ⟨s,b,hs,eq⟩)
      exact difference ((answer a x ha hx).trans (answer a y ha hy).symm)
    obtain ⟨s,b,hs,e⟩ := seen
    refine ⟨s,b,hs,e,?_⟩
    have l := (undo (a.flip s) (x (a.cell s)) b).mp (hx s b hs)
    rw [← l,e]
    exact answer a x ha hx
  · intro cert a x ha hx
    obtain ⟨s,b,hs,e,h⟩ := cert a ha ((alive r a).mpr ⟨x,hx⟩)
    have l := (undo (a.flip s) (x (a.cell s)) b).mp (hx s b hs)
    rw [← l,e] at h
    exact h
-- END_PROOF:force

#print axioms undo
#print axioms alive
#print axioms extra
#print axioms force
end Survivors54
