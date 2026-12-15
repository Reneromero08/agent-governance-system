/-
FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
-/
import Std
set_option autoImplicit false
namespace Reference60

variable {X Y M : Type}

theorem commute (read : X → Y) (hidden probe : X → X)
    (quiet : ∀ x, read (hidden x) = read x)
    (order : ∀ x, probe (hidden x) = hidden (probe x)) (x : X) :
    read (probe (hidden x)) = read (probe x) := by
-- BEGIN_PROOF:commute
  rw [order, quiet]
-- END_PROOF:commute

theorem transport (read : X → Y) (hidden probe pulled : X → X)
    (quiet : ∀ x, read (hidden x) = read x)
    (law : ∀ x, probe (hidden x) = hidden (pulled x)) (x : X) :
    read (probe (hidden x)) = read (pulled x) := by
-- BEGIN_PROOF:transport
  rw [law, quiet]
-- END_PROOF:transport

-- Even uncertain measurements can carry messages iff the sets
-- of possible replies for distinct messages are pairwise disjoint.
theorem recover (range : M → Y → Prop) :
    (∃ decide : Y → Option M, ∀ m y, range m y → decide y = some m) ↔
    ∀ a b y, range a y → range b y → a = b := by
-- BEGIN_PROOF:recover
  classical
  constructor
  · rintro ⟨f, hf⟩ a b y ha hb
    exact Option.some.inj ((hf a y ha).symm.trans (hf b y hb))
  · intro h
    refine ⟨fun y => if e : ∃ m, range m y then some (Classical.choose e) else none, ?_⟩
    intro m y hy
    have e : ∃ n, range n y := ⟨m,hy⟩
    simp only [dite_eq_left e]
    exact congrArg some (h _ _ y (Classical.choose_spec e) hy)
-- END_PROOF:recover

abbrev Times := Nat → Prop

def agrees (slot : Nat → Nat) (onTimes : Times) (a b : Nat → Bool) : Prop :=
  ∀ t, onTimes t → a (slot t) = b (slot t)

-- One proposed coordinate frame, arbitrary binary residual.
theorem coverage (slot : Nat → Nat) (paid target : Times) :
    (∀ a b, agrees slot paid a b → agrees slot target a b) ↔
    ∀ t, target t → ∃ u, paid u ∧ slot u = slot t := by
-- BEGIN_PROOF:coverage
  constructor
  · intro h t ht
    apply Classical.byContradiction
    intro miss
    have all : agrees slot paid (fun _ => false) (fun i => decide (i = slot t)) := by
      intro u hu
      have ne : slot u ≠ slot t := fun eq => miss ⟨u,hu,eq⟩
      simp [ne]
    have clash := h _ _ all t ht
    simp at clash
  · intro cover a b h t ht
    obtain ⟨u, hu, eq⟩ := cover t ht
    rw [← eq]
    exact h u hu
-- END_PROOF:coverage

theorem firstCopy (h t : Nat) (hw : 383 < h) (lim : h ≤ 639)
    (lo : 4096 ≤ t) (hi : t < 4224) :
    3457 ≤ t-h ∧ t-h < 3840 ∧ (t-h)%h = t%h := by
-- BEGIN_PROOF:firstCopy
  refine ⟨by omega, by omega, ?_⟩
  have eq : (t-h)+h = t := by omega
  exact (Nat.add_mod_right (t-h) h).symm.trans (congrArg (fun x => x%h) eq)
-- END_PROOF:firstCopy

theorem block (h t : Nat) (pos : 0 < h) (lim : h ≤ 639)
    (lo : 4096 ≤ t) (hi : t < 4224) :
    ∃ u, 3457 ≤ u ∧ u < 3840 ∧ u%h = t%h := by
-- BEGIN_PROOF:block
  by_cases test : 383 < h
  · exact ⟨t-h,firstCopy h t test lim lo hi⟩
  have lt := Nat.mod_lt (t-3457) pos
  refine ⟨3457 + (t-3457)%h, by omega, by omega, ?_⟩
  rw [Nat.add_mod_mod, Nat.add_sub_of_le (by omega : 3457 ≤ t)]
-- END_PROOF:block

#print axioms commute
#print axioms transport
#print axioms recover
#print axioms coverage
#print axioms firstCopy
#print axioms block
end Reference60
