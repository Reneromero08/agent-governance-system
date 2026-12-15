/-
FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
-/
import Std
set_option autoImplicit false
namespace Teacher52

structure Clock where
  width : Nat
  pos : 0 < width
  reverse : Bool

def sign (c : Clock) (x : Nat → Bool) (t : Nat) : Bool :=
  Bool.xor (c.reverse && decide ((t / c.width) % 2 = 1)) (x (t % c.width))

def fits (r : Nat → Option Bool) (c : Clock) (x : Nat → Bool) : Prop :=
  ∀ t b, r t = some b → sign c x t = b

def change (c : Clock) (x : Nat → Bool) (t i : Nat) : Bool :=
  if i = t % c.width then !(x i) else x i

theorem rival (r : Nat → Option Bool) (c : Clock) (x : Nat → Bool) (t : Nat)
    (ok : fits r c x)
    (free : ∀ u b, r u = some b → u % c.width ≠ t % c.width) :
    fits r c (change c x t) ∧ sign c (change c x t) t ≠ sign c x t := by
-- BEGIN_PROOF:rival
  constructor
  · intro u b h
    rw [← ok u b h]
    simp [sign, change, free u b h]
  · unfold sign
    simp only [change, ite_true]
    cases c.reverse <;> cases h : x (t % c.width) <;>
      cases h' : decide ((t / c.width) % 2 = 1) <;> decide
-- END_PROOF:rival

theorem observed (r : Nat → Option Bool) (c : Clock) (x y : Nat → Bool) (t : Nat)
    (hx : fits r c x) (hy : fits r c y)
    (cell : ∃ u b, r u = some b ∧ u % c.width = t % c.width) :
    sign c x t = sign c y t := by
-- BEGIN_PROOF:observed
  obtain ⟨u,b,h,e⟩ := cell
  have eq := (hx u b h).trans (hy u b h).symm
  unfold sign at eq
  rw [e] at eq
  have same : x (t % c.width) = y (t % c.width) := by
    cases hp : (c.reverse && decide ((u / c.width) % 2 = 1)) <;> simp [hp] at eq <;> exact eq
  simp [sign,same]
-- END_PROOF:observed

theorem complete (r : Nat → Option Bool) (c : Clock) (t : Nat)
    (possible : ∃ x, fits r c x) :
    (∀ x y, fits r c x → fits r c y → sign c x t = sign c y t) ↔
    (∃ u b, r u = some b ∧ u % c.width = t % c.width) := by
-- BEGIN_PROOF:complete
  constructor
  · intro agreement
    obtain ⟨x,hx⟩ := possible
    apply Classical.byContradiction
    intro h
    obtain ⟨hy,diff⟩ := rival r c x t hx (fun u b f e => h ⟨u,b,f,e⟩)
    exact diff (agreement _ _ hy hx)
  · intro cell x y hx hy
    exact observed r c x y t hx hy cell
-- END_PROOF:complete

theorem consensus (r : Nat → Option Bool) (P : Clock → Prop) (t : Nat) (a : Bool)
    (vote : ∀ c, P c → (∃ x, fits r c x) →
      (∃ u b, r u = some b ∧ u % c.width = t % c.width) ∧
      (∃ x, fits r c x ∧ sign c x t = a)) :
    ∀ c x, P c → fits r c x → sign c x t = a := by
-- BEGIN_PROOF:consensus
  intro c x h hx
  obtain ⟨cell,y,hy,answer⟩ := vote c h ⟨x,hx⟩
  exact (observed r c x y t hx hy cell).trans answer
-- END_PROOF:consensus

end Teacher52
#print axioms Teacher52.rival
#print axioms Teacher52.observed
#print axioms Teacher52.complete
#print axioms Teacher52.consensus
