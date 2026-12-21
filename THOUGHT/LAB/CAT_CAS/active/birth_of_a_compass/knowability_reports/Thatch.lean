/-
FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B thatch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Thatch

variable {V : Type}

-- Each vertex has direct access to at least one vertex of each lower level.
structure Levels (E : V → V → Prop) (h : V → Nat) (H : Nat) : Prop where
  bound : ∀ x, h x ≤ H
  top : ∃ x, h x = H
  drops : ∀ x y, E x y → h y < h x
  full : ∀ x j, j < h x → ∃ y, E x y ∧ h y = j

-- Tables 8 and 1 in the learned program.
def live (E : V → V → Prop) : Nat → V → Prop
  | 0, _ => True
  | t+1, x => live E t x ∧ ∃ y, E x y ∧ live E t y

def lamp (E : V → V → Prop) : Nat → V → Prop
  | 0, _ => False
  | t+1, x => ¬ lamp E t x ∧ ¬ live E (t+1) x

variable {E : V → V → Prop} {h : V → Nat} {H : Nat}

theorem peel (L : Levels E h H) (t : Nat) (x : V) :
    live E t x ↔ t ≤ h x := by
-- BEGIN_PROOF:peel
  induction t generalizing x with
  | zero => simp [live]
  | succ t ih =>
    rw [live,ih]
    constructor
    · rintro ⟨_,y,e,a⟩
      have := L.drops x y e
      have := (ih y).mp a
      omega
    · intro a
      obtain ⟨y,e,b⟩ := L.full x t a
      exact ⟨by omega,y,e,(ih y).mpr (by omega)⟩
-- END_PROOF:peel

theorem firstStop (L : Levels E h H) (t : Nat) (a : t ≤ H) :
    (∃ x, live E t x ∧ ¬live E (t+1) x) ∧ (∀ x, ¬live E (H+1) x) := by
-- BEGIN_PROOF:firstStop
  constructor
  · obtain ⟨x,hx⟩ := L.top
    have ex : ∃ y, h y = t := by
      by_cases ht : t = H
      · exact ⟨x,by omega⟩
      · obtain ⟨y,_,hy⟩ := L.full x t (by omega)
        exact ⟨y,hy⟩
    obtain ⟨y,hy⟩ := ex
    exact ⟨y,(peel L _ _).mpr (by omega),fun z => by
      have := (peel L _ _).mp z
      omega⟩
  · intro x
    rw [peel L]
    have := L.bound x
    omega
-- END_PROOF:firstStop

theorem toggles (L : Levels E h H) (t : Nat) (x : V) :
    lamp E t x ↔ (t - h x) % 2 = 1 := by
-- BEGIN_PROOF:toggles
  induction t with
  | zero => simp [lamp]
  | succ t ih =>
    rw [lamp,ih,peel L]
    omega
-- END_PROOF:toggles

def cut (E : V → V → Prop) (t : Nat) := fun x y => E x y ∧ ¬lamp E t y
def shorter (h : V → Nat) (H : Nat) := fun x => ((H+1)/2) - (H+1-h x)/2

theorem descend (L : Levels E h H) :
    Levels (cut E (H+1)) (shorter h H) (((H+1)/2)) := by
-- BEGIN_PROOF:descend
  constructor
  · intro x
    unfold shorter
    omega
  · obtain ⟨x,hx⟩ := L.top
    exact ⟨x,by unfold shorter; omega⟩
  · intro x y e
    rcases e with ⟨e,b⟩
    have := L.drops x y e
    have := L.bound x
    rw [toggles L] at b
    unfold shorter
    omega
  · intro x j hj
    unfold shorter at hj
    have := L.bound x
    let k := H - (2 * (((H+1)/2)-j) - 1)
    have hk : k < h x := by unfold k; omega
    obtain ⟨y,e,hy⟩ := L.full x k hk
    unfold k at hy
    refine ⟨y,⟨e,?_⟩,?_⟩
    · rw [toggles L]
      omega
    · unfold shorter
      omega
-- END_PROOF:descend

-- Keep only edges entering a zero lamp (table 5).
-- t counts the passes, including the final pass that empties X.
noncomputable def encode : Nat → (V → V → Prop) → Nat → V → Nat
  | 0, _, _, _ => 0
  | n+1, R, m, x => by
    classical
    exact (if lamp R (m+1) x then 1 else 0) +
      2 * encode n (cut R (m+1)) ((m+1)/2) x

theorem binary (L : Levels E h H) (n : Nat) (room : H ≤ 2^n) (x : V) :
    encode n E H x + 1 = if h x = H then 2^n else H - h x := by
-- BEGIN_PROOF:binary
  induction n generalizing E h H with
  | zero =>
    have := L.bound x
    simp at room
    rw [encode,Nat.pow_zero]
    split <;> omega
  | succ n ih =>
    have := L.bound x
    rw [Nat.pow_succ] at room ⊢
    have hyp := ih (descend L) (by omega)
    unfold shorter at hyp
    rw [encode]
    split <;> rename_i b <;> rw [toggles L] at b <;>
      split at hyp <;> split <;> omega
-- END_PROOF:binary

theorem separates (L : Levels E h H) (n : Nat) (room : H < 2^n)
    (x y : V) (e : E x y) : encode n E H x ≠ encode n E H y := by
-- BEGIN_PROOF:separates
  have a := binary L n (Nat.le_of_lt room) x
  have b := binary L n (Nat.le_of_lt room) y
  have := L.bound x
  have := L.drops x y e
  split at a <;> split at b <;> omega
-- END_PROOF:separates

end Thatch
#print axioms Thatch.peel
#print axioms Thatch.firstStop
#print axioms Thatch.toggles
#print axioms Thatch.descend
#print axioms Thatch.binary
#print axioms Thatch.separates
