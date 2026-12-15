/-
FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
-/
import Questions
set_option autoImplicit false
namespace Colours59
open Questions59

variable {A : Type}

abbrev Ink (A : Type) := A → Pins

def clash (s : Ink A) : Prop := ∃ x a b, a ≠ b ∧ s a x ∧ s b x

def mark (s : Ink A) (e : Edge) (c : A) : Ink A :=
  fun a x => s a x ∨ (a = c ∧ (x = e.1 ∨ x = e.2))

def play : List Edge → Nat → Ink A → Prop
  | [], _, s => clash s
  | _ :: _, 0, s => clash s
  | e :: es, d+1, s => play es (d+1) s ∨ ∀ c, play es d (mark s e c)

-- Projection to a versus every other color can forget contradictions.
def covers (a : A) (p n : Pins) (s : Ink A) : Prop :=
  (∀ x, p x → s a x) ∧ (∀ y, n y → ∃ b, b ≠ a ∧ s b y)

-- Conversely, the adversary can answer from the two anchor colors alone.
def inside (a b : A) (p n : Pins) (s : Ink A) : Prop :=
  ∀ c x, s c x → (c = a ∧ p x) ∨ (c = b ∧ n x)

theorem enough (a : A) (es : List Edge) (d : Nat) (p n : Pins) (s : Ink A)
    (h : covers a p n s) : game es d p n → play es d s := by
-- BEGIN_PROOF:enough
  induction es generalizing d p n s with
  | nil =>
    rintro ⟨x, y, hx, hy, rfl⟩
    obtain ⟨b, ne, hs⟩ := h.2 _ hy
    exact ⟨_, b, a, ne, hs, h.1 _ hx⟩
  | cons e es ih =>
    cases d with
    | zero =>
      rintro ⟨x, y, hx, hy, rfl⟩
      obtain ⟨b, ne, hs⟩ := h.2 _ hy
      exact ⟨_, b, a, ne, hs, h.1 _ hx⟩
    | succ d =>
      simp only [game, play]
      rintro (skip | ⟨l,r⟩)
      · exact Or.inl (ih _ _ _ _ h skip)
      apply Or.inr
      intro c
      by_cases eq : c = a
      · apply ih _ _ _ _ _ l
        unfold covers more mark
        unfold covers at h
        grind
      · apply ih _ _ _ _ _ r
        constructor
        · exact fun x hx => Or.inl (h.1 x hx)
        · rintro y (hy | he)
          · obtain ⟨b, ne, hb⟩ := h.2 _ hy
            exact ⟨b, ne, Or.inl hb⟩
          · exact ⟨c, eq, Or.inr ⟨rfl, he⟩⟩
-- END_PROOF:enough

theorem necessary (a b : A) (es : List Edge) (d : Nat) (p n : Pins) (s : Ink A)
    (h : inside a b p n s) : play es d s → game es d p n := by
-- BEGIN_PROOF:necessary
  induction es generalizing d p n s with
  | nil =>
    rintro ⟨x, c, f, ne, hc, hf⟩
    refine ⟨x, x, ?_, ?_, rfl⟩ <;> have l := h c x hc <;> have r := h f x hf <;> grind
  | cons e es ih =>
    cases d with
    | zero =>
      rintro ⟨x, c, f, ne, hc, hf⟩
      refine ⟨x, x, ?_, ?_, rfl⟩ <;> have l := h c x hc <;> have r := h f x hf <;> grind
    | succ d =>
      simp only [game, play]
      rintro (skip | ask)
      · exact Or.inl (ih _ _ _ _ h skip)
      apply Or.inr
      constructor
      · apply ih _ _ _ _ _ (ask a)
        unfold inside mark more
        unfold inside at h
        grind
      · apply ih _ _ _ _ _ (ask b)
        unfold inside mark more
        unfold inside at h
        grind
-- END_PROOF:necessary

def anchors (a b : A) (p n : Pins) : Ink A :=
  fun c x => (c = a ∧ p x) ∨ (c = b ∧ n x)

theorem exactDepth (a b : A) (ne : a ≠ b) (es : List Edge) (d : Nat) (p n : Pins) :
    play es d (anchors a b p n) ↔ cross (plan es d) p n := by
-- BEGIN_PROOF:exactDepth
  rw [← complete es d p n]
  constructor
  · exact necessary a b es d p n _ (fun _ _ hx => hx)
  · apply enough a
    exact ⟨fun _ hx => Or.inl ⟨rfl, hx⟩,
           fun _ hx => ⟨b, Ne.symm ne, Or.inr ⟨rfl, hx⟩⟩⟩
-- END_PROOF:exactDepth

#print axioms enough
#print axioms necessary
#print axioms exactDepth
end Colours59
