/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
-/
import Std
set_option autoImplicit false
namespace FutureMerge

-- A later offer can contain an action and a public task. A later
-- reading can be the value alone or a pair (value, tag).
variable {O R : Type}
structure Event (O R : Type) where
  offer : O
  use : Bool
  read : R
  target : Bool

def feasible (family : Event O R → Prop) : Prop :=
  ∃ (buy : O → Bool) (decide : O → R → Bool), ∀ e, family e →
    buy e.offer = e.use ∧ (e.use = true → decide e.offer e.read = e.target)

def agrees (family : Event O R → Prop) : Prop :=
  ∀ e f, family e → family f → e.offer = f.offer →
    e.use = f.use ∧ (e.use = true → e.read = f.read → e.target = f.target)

theorem necessary (family : Event O R → Prop) (h : feasible family) :
    agrees family := by
-- BEGIN_PROOF:necessary
  obtain ⟨b,d,ok⟩ := h
  intro e f he hf ho
  have bu := ((ok e he).1.symm.trans (congrArg b ho)).trans (ok f hf).1
  refine ⟨bu, ?_⟩
  intro live same
  have a := (ok e he).2 live
  have z := (ok f hf).2 (bu.symm.trans live)
  rw [ho,same] at a
  exact a.symm.trans z
-- END_PROOF:necessary

-- Finite membership may be implemented by scanning a table. The
-- two deciders are explicit hypotheses, avoiding classical choice.
def enabled (s : Event O R → Prop) (o : O) : Prop :=
  ∃ e, s e ∧ e.offer = o ∧ e.use = true

def yes (s : Event O R → Prop) (o : O) (r : R) : Prop :=
  ∃ e, s e ∧ e.offer = o ∧ e.use = true ∧ e.read = r ∧ e.target = true

theorem sufficient (s : Event O R → Prop)
    [be : ∀ o, Decidable (enabled s o)] [de : ∀ o r, Decidable (yes s o r)]
    (safe : agrees s) : feasible s := by
-- BEGIN_PROOF:sufficient
  refine ⟨fun o => decide (enabled s o), fun o r => decide (yes s o r), ?_⟩
  intro e he
  constructor
  · change decide (enabled s e.offer) = e.use
    cases u : e.use with
    | true => exact decide_eq_true ⟨e,he,rfl,u⟩
    | false =>
      apply decide_eq_false
      rintro ⟨f,hf,eq,on⟩
      exact Bool.noConfusion (u.symm.trans (((safe e f he hf eq.symm).1).trans on))
  · intro live
    change decide (yes s e.offer e.read) = e.target
    cases a : e.target with
    | true => exact decide_eq_true ⟨e,he,rfl,live,rfl,a⟩
    | false =>
      apply decide_eq_false
      rintro ⟨f,hf,eq,_,seen,out⟩
      have forced := (safe e f he hf eq.symm).2 live seen.symm
      exact Bool.noConfusion (a.symm.trans (forced.trans out))
-- END_PROOF:sufficient

#print axioms necessary
#print axioms sufficient
end FutureMerge
