/-
FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B proof77.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
-/
import Std
set_option autoImplicit false
namespace Question77

variable {W Y Z A : Type}

-- A world may have many possible readings. Only readings that can
-- actually occur constrain the decoder.
inductive Link (R : W → Y → Prop) : W → W → Prop
  | refl (w : W) : Link R w w
  | step {a b c : W} {t : Y} : Link R a b → R b t → R c t → Link R a c

theorem forced (R : W → Y → Prop) (q : W → A) (read : Y → A)
    (safe : ∀ w t, R w t → read t = q w) {x z : W} (h : Link R x z) :
    q x = q z := by
-- BEGIN_PROOF:forced
  induction h with
  | refl => rfl
  | step _ h₁ h₂ ih => exact ih.trans ((safe _ _ h₁).symm.trans (safe _ _ h₂))
-- END_PROOF:forced

-- Use the set of all linked worlds as the answer. Either end
-- of an overlap can extend a path, so this is a well-defined decoder.
def token (R : W → Y → Prop) (w : W) : W → Prop := fun z => Link R z w
def decode (R : W → Y → Prop) (t : Y) : W → Prop :=
  fun z => ∃ v, R v t ∧ Link R z v

theorem attainable (R : W → Y → Prop) (w : W) (t : Y) (seen : R w t) :
    decode R t = token R w := by
-- BEGIN_PROOF:attainable
  funext z
  apply propext
  constructor
  · rintro ⟨v,h,p⟩
    exact Link.step p h seen
  · intro h
    exact ⟨w,seen,h⟩
-- END_PROOF:attainable

theorem strongest (R : W → Y → Prop) (x z : W) :
    token R x = token R z ↔ Link R x z := by
-- BEGIN_PROOF:strongest
  constructor
  · intro h
    have p : token R x x := Link.refl x
    rw [h] at p
    exact p
  · exact forced R (token R) (decode R) (attainable R)
-- END_PROOF:strongest

def both (L : W → Y → Prop) (R : W → Z → Prop) (w : W) (p : Y × Z) :=
  L w p.1 ∧ R w p.2

theorem project (L : W → Y → Prop) (R : W → Z → Prop) {x z : W}
    (h : Link (both L R) x z) : Link L x z ∧ Link R x z := by
-- BEGIN_PROOF:project
  induction h with
  | refl => exact ⟨.refl _,.refl _⟩
  | step _ a b ih => exact ⟨.step ih.1 a.1 b.1,.step ih.2 a.2 b.2⟩
-- END_PROOF:project

-- Adjacent positions touch. The second order is 2,0,3,1.
def left (i t : Fin 4) : Prop := i.val = t.val ∨ i.val + 1 = t.val
def right (i t : Fin 4) : Prop := left (if i = 0 then 1 else if i = 1 then 3 else if i = 2 then 0 else 2) t

theorem loss :
    Link left 0 1 ∧ Link right 0 1 ∧ ¬ Link (both left right) 0 1 := by
-- BEGIN_PROOF:loss
  have l : Link left 0 1 := .step (t := 1) (.refl 0) (Or.inr rfl) (Or.inl rfl)
  have r : Link right 0 3 := .step (t := 2) (.refl 0) (Or.inr rfl) (Or.inl rfl)
  have s : Link right 0 1 := .step (t := 3) r (Or.inr rfl) (Or.inl rfl)
  refine ⟨l,s,?_⟩
  have unique : ∀ a b i j : Fin 4, left a i → left b i →
      right a j → right b j → a = b := by
    unfold right left
    decide
  have diag : ∀ a b, Link (both left right) a b → a = b := by
    intro a b h
    induction h with
    | refl => rfl
    | step _ x y ih => exact ih.trans (unique _ _ _ _ x.1 y.1 x.2 y.2)
  intro h
  exact (by decide : (0 : Fin 4) ≠ 1) (diag 0 1 h)
-- END_PROOF:loss

-- Assign each disjoint coordinate to one of two rival fault budgets.
theorem split (d f : Nat) :
    (∃ a b : Nat, a ≤ f ∧ b ≤ f ∧ a + b = d) ↔ d ≤ 2*f := by
-- BEGIN_PROOF:split
  constructor
  · rintro ⟨a,b,ha,hb,he⟩
    omega
  · intro h
    exact ⟨min d f,d - min d f,by omega,by omega,by omega⟩
-- END_PROOF:split

-- Only positive remaining demands must be stored across extensions.
def need (f d : Nat) := 2*f + 1 - d

theorem update (f d k : Nat) : need f (d+k) = need f d - k := by
-- BEGIN_PROOF:update
  unfold need
  omega
-- END_PROOF:update

-- Two different residual counts always disagree on some future
-- number of independent disjoint settings.
theorem necessary (f a b : Nat) :
    (∀ k : Nat, a + k ≤ 2*f ↔ b + k ≤ 2*f) ↔ need f a = need f b := by
-- BEGIN_PROOF:necessary
  unfold need
  constructor
  · intro h
    have ha := h (2*f + 1 - a)
    have hb := h (2*f + 1 - b)
    omega
  · intro h k
    omega
-- END_PROOF:necessary

#print axioms forced
#print axioms attainable
#print axioms strongest
#print axioms project
#print axioms loss
#print axioms split
#print axioms update
#print axioms necessary
end Question77
