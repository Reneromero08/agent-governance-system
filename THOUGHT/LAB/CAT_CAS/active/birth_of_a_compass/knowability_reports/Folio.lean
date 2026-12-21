/-
FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B folio_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Folio

inductive Script (K : Type) where
  | done
  | ask (key : K) (next : Nat → Script K)

variable {K : Type}

def log (f : K → Nat) : Script K → List Nat
  | .done => []
  | .ask k next => f k :: log f (next (f k))

def visits (f : K → Nat) (x : K) : Script K → Prop
  | .done => False
  | .ask k next => x = k ∨ visits f x (next (f k))

theorem replay (f g : K → Nat) (t : Script K) :
    log f t = log g t ↔ ∀ x, visits f x t → f x = g x := by
-- BEGIN_PROOF:replay
  induction t with
  | done => simp [log, visits]
  | ask k next ih =>
    simp only [log, List.cons.injEq, visits]
    constructor
    · rintro ⟨eq,tail⟩ x (h|h)
      · exact h.symm ▸ eq
      · rw [← eq] at tail
        exact (ih (f k)).mp tail x h
    · intro h
      have e := h k (Or.inl rfl)
      refine ⟨e, ?_⟩
      rw [← e]
      exact (ih (f k)).mpr (fun x v => h x (Or.inr v))
-- END_PROOF:replay

def fits (paid : Script K → Prop) (f g : K → Nat) :=
  ∀ t, paid t → log f t = log g t

def recorded (paid : Script K → Prop) (f : K → Nat) (x : K) :=
  ∃ t, paid t ∧ visits f x t

theorem exact (paid : Script K → Prop) (f : K → Nat) (t : Script K)
    (legal : (K → Nat) → Prop) (leaf : K → Prop)
    (paths : ∀ x, visits f x t →
      ∃ y, leaf y ∧ visits f y t ∧ (recorded paid f y → recorded paid f x))
    (flip : ∀ y, leaf y → ∃ g, legal g ∧ f y ≠ g y ∧ ∀ x, x ≠ y → f x = g x) :
    (∀ g, legal g → fits paid f g → log f t = log g t) ↔
    ∀ y, leaf y → visits f y t → recorded paid f y := by
-- BEGIN_PROOF:exact
  constructor
  · intro h y l v
    obtain ⟨g,w,d,a⟩ := flip y l
    apply Classical.byContradiction
    intro missing
    have matchesPaid : fits paid f g := by
      intro s paidS
      apply (replay f g s).mpr
      intro x hit
      apply a
      intro eq
      subst x
      exact missing ⟨s,paidS,hit⟩
    exact d ((replay f g t).mp (h g w matchesPaid) y v)
  · intro h g _ agrees
    apply (replay f g t).mpr
    intro x v
    obtain ⟨y,l,u,p⟩ := paths x v
    obtain ⟨s,b,a⟩ := p (h y l u)
    exact (replay f g s).mp (agrees s b) x a
-- END_PROOF:exact

end Folio
#print axioms Folio.replay
#print axioms Folio.exact
