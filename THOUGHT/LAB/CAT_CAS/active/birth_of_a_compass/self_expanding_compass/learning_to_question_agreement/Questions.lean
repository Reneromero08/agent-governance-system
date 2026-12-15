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
import Std
set_option autoImplicit false
namespace Questions59

abbrev Pins := Nat → Prop
abbrev Rel := Nat → Nat → Prop
abbrev Edge := Nat × Nat

def more (p : Pins) (e : Edge) : Pins :=
  fun x => p x ∨ x = e.1 ∨ x = e.2

def cross (r : Rel) (p n : Pins) : Prop :=
  ∃ u v, p u ∧ n v ∧ r u v

-- The agent skips or pays for the first date. A paid reply pins both
-- endpoints with the same sign. Both continuations must win.
def game : List Edge → Nat → Pins → Pins → Prop
  | [], _, p, n => cross Eq p n
  | _ :: _, 0, p, n => cross Eq p n
  | e :: es, d+1, p, n =>
      game es (d+1) p n ∨
      (game es d (more p e) n ∧ game es d p (more n e))

-- Derived from the four decoded two-wire terms. Wire 0 names the
-- positive pin and wire 1 the negative pin. Edges 2,3 are the query.
def localRule (r : Rel) (e : Edge) (u v : Nat) : Prop :=
  (r e.1 v ∧ r u e.2) ∨ (r e.1 v ∧ r u e.1) ∨
  (r u e.2 ∧ r e.2 v) ∨ (r u e.1 ∧ r e.2 v)

def plan : List Edge → Nat → Nat → Nat → Prop
  | [], _, u, v => u = v
  | _ :: _, 0, u, v => u = v
  | e :: es, d+1, u, v => plan es (d+1) u v ∨ localRule (plan es d) e u v

theorem factor (r : Rel) (e : Edge) (u v : Nat) :
    localRule r e u v ↔ (r u e.1 ∨ r u e.2) ∧ (r e.1 v ∨ r e.2 v) := by
-- BEGIN_PROOF:factor
  unfold localRule
  grind
-- END_PROOF:factor

theorem symmetry (es : List Edge) (d u v : Nat) :
    plan es d u v → plan es d v u := by
-- BEGIN_PROOF:symmetry
  induction es generalizing d u v with
  | nil => simp [plan, Eq.comm]
  | cons e es ih =>
    cases d with
    | zero => simp [plan, Eq.comm]
    | succ d =>
      simp only [plan, factor]
      rintro (h | ⟨l, r⟩)
      · exact Or.inl (ih _ _ _ h)
      · exact Or.inr ⟨r.imp (ih _ _ _) (ih _ _ _), l.imp (ih _ _ _) (ih _ _ _)⟩
-- END_PROOF:symmetry

theorem increasing (es : List Edge) (d : Nat) (p n : Pins) :
    game es d p n → game es (d+1) p n := by
-- BEGIN_PROOF:increasing
  induction es generalizing d p n with
  | nil => simp [game]
  | cons e es ih =>
    cases d with
    | zero =>
      intro h
      apply Or.inl
      apply ih 0
      cases es <;> exact h
    | succ d =>
      simp only [game]
      rintro (skip | ⟨l, r⟩)
      · exact Or.inl (ih _ _ _ skip)
      · exact Or.inr ⟨ih _ _ _ l, ih _ _ _ r⟩
-- END_PROOF:increasing

theorem step (s r : Rel) (e : Edge) (p n : Pins)
    (carry : cross r p n → cross s p n) :
    (cross s p n ∨ (cross r (more p e) n ∧ cross r p (more n e))) ↔
    cross (fun u v => s u v ∨ localRule r e u v) p n := by
-- BEGIN_PROOF:step
  have lift : cross s p n → cross (fun u v => s u v ∨ localRule r e u v) p n := by
    rintro ⟨u, v, hu, hv, hs⟩
    exact ⟨u, v, hu, hv, Or.inl hs⟩
  constructor
  · rintro (h | ⟨⟨a,v,ha,hv,hav⟩,⟨u,b,hu,hb,hub⟩⟩)
    · exact lift h
    rcases ha with hp | hx
    · exact lift (carry ⟨a,v,hp,hv,hav⟩)
    rcases hb with hn | hy
    · exact lift (carry ⟨u,b,hu,hn,hub⟩)
    refine ⟨u,v,hu,hv,Or.inr ((factor r e u v).mpr ⟨?_,?_⟩)⟩
    · rcases hy with rfl | rfl
      · exact Or.inl hub
      · exact Or.inr hub
    · rcases hx with rfl | rfl
      · exact Or.inl hav
      · exact Or.inr hav
  · rintro ⟨u,v,hu,hv,hs | hr⟩
    · exact Or.inl ⟨u,v,hu,hv,hs⟩
    obtain ⟨l,r'⟩ := (factor r e u v).mp hr
    right
    constructor
    · rcases r' with h | h
      · exact ⟨e.1,v,Or.inr (Or.inl rfl),hv,h⟩
      · exact ⟨e.2,v,Or.inr (Or.inr rfl),hv,h⟩
    · rcases l with h | h
      · exact ⟨u,e.1,hu,Or.inr (Or.inl rfl),h⟩
      · exact ⟨u,e.2,hu,Or.inr (Or.inr rfl),h⟩
-- END_PROOF:step

theorem complete (es : List Edge) (d : Nat) (p n : Pins) :
    game es d p n ↔ cross (plan es d) p n := by
-- BEGIN_PROOF:complete
  induction es generalizing d p n with
  | nil => rfl
  | cons e es ih =>
    cases d with
    | zero => rfl
    | succ d =>
      rw [game, ih, ih, ih]
      have carry : cross (plan es d) p n → cross (plan es (d+1)) p n := by
        intro h
        exact (ih (d+1) p n).mp (increasing es d p n ((ih d p n).mpr h))
      exact step _ _ e p n carry
-- END_PROOF:complete

#print axioms factor
#print axioms symmetry
#print axioms increasing
#print axioms step
#print axioms complete
end Questions59
