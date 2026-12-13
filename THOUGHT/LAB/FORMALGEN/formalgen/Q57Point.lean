import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Primary MERA at depth two. The 32 leaves feed 16 parents, then eight ring nodes.
def primaryEdges : List (Nat × Nat) :=
  ((List.range 48).map fun k => (k, 32 + k / 2)) ++
  ((List.range 8).map fun k => (48 + k, 48 + (k+1) % 8))

def crosses (s : Nat → Bool) (e : Nat × Nat) : Nat :=
  if s e.1 = s e.2 then 0 else 1

def cutBits (s : Nat → Bool) : List (Nat × Nat) → Nat
  | [] => 0
  | e :: es => crosses s e + cutBits s es

-- A zero cut must put every adjacent pair on the same side.
private theorem sameSide (s : Nat → Bool) (es : List (Nat × Nat)) (e : Nat × Nat)
    (mem : e ∈ es) (zero : cutBits s es = 0) : s e.1 = s e.2 := by
  induction es with
  | nil => contradiction
  | cons x xs ih =>
    simp only [cutBits, Nat.add_eq_zero_iff] at zero
    rcases List.mem_cons.mp mem with rfl | later
    · simpa [crosses] using zero.1
    · exact ih later zero.2

-- The recorded EH-11 bridge uses L=2 and offset zero.
def separatesPair (s : Nat → Bool) : Prop :=
  s 0 = true ∧ s 1 = true ∧ ∀ i : Fin 30, s (i.val + 2) = false

def q57Minimum (sites depth bits : Rat) : Prop :=
  sites = 32 ∧ depth = 2 ∧ ∃ z : Nat, (z : Rat) = bits ∧
    (∃ s, separatesPair s ∧ cutBits s primaryEdges = z) ∧
    (∀ s, separatesPair s → z ≤ cutBits s primaryEdges)

private theorem lower (es : List (Nat × Nat)) (p : (0,32) ∈ es) (q : (32,48) ∈ es)
    (r : (33,48) ∈ es) (t : (2,33) ∈ es) (s : Nat → Bool) (h : separatesPair s) :
    1 ≤ cutBits s es := by
  by_cases zero : cutBits s es = 0
  · have a : s 0 = s 32 := sameSide s es (0,32) p zero
    have b : s 32 = s 48 := sameSide s es (32,48) q zero
    have c : s 33 = s 48 := sameSide s es (33,48) r zero
    have d : s 2 = s 33 := sameSide s es (2,33) t zero
    have right : s 2 = false := h.2.2 ⟨0, by decide⟩
    have left := h.1
    rw [a, b, ← c, ← d, right] at left
    exact Bool.noConfusion left
  · exact Nat.pos_of_ne_zero zero

theorem check_q57_mincut : q57Minimum (32/1) (2/1) (1/1) := by
  refine ⟨by decide +kernel, by decide +kernel, 1, by decide +kernel, ?_, ?_⟩
  · refine ⟨fun i => i == 0 || i == 1 || i == 32, ?_⟩
    unfold separatesPair
    decide +kernel
  · exact lower primaryEdges (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
#print axioms check_q57_mincut

-- This proves the graph capacity wire copy. The physical RT interpretation is assumed.
def rtWire (bits bulk : Rat) : Rat × Rat := (bits, bulk)

def cutDomain (bits bulk : Rat) : Prop :=
  1 ≤ bits ∧ bits ≤ 4 ∧ 32 ≤ bulk ∧ bulk ≤ 128 ∧ 8 * bits ≤ bulk

theorem check_q57_rt :
    ∀ bits bulk, cutDomain bits bulk →
      rtWire bits bulk = (bits, bulk) ∧ cutDomain (rtWire bits bulk).1 (rtWire bits bulk).2 := by
  intro bits bulk h
  exact ⟨rfl, h⟩
#print axioms check_q57_rt

end FormalGen.Point
