/- What two independent answers per site buy in a one-weight test.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh paired220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish possible decisions from a common solution
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional information theorem for the single-weight trial
OFF-FRAME: estimates individual weights with independently varying targets
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace TwoReadings
set_option maxHeartbeats 1000000

variable {I Y X : Type}
variable (allowed : I → Y → Prop) (seen : I → Bool → Y)
variable (fits : X → I → Y → Prop)

-- At a disclosed site both observations are fixed. Elsewhere the two
-- coordinates can vary separately in the same nonempty set.
def possible (ask : I → Prop) (i : I) (y : Y) : Prop :=
  allowed i y ∧ (ask i → ∃ b, y = seen i b)

def replies (ask : I → Prop) (w : I → Bool → Y) : Prop :=
  ∀ i b, allowed i (w i b) ∧ (ask i → w i b = seen i b)

def yes (w : I → Bool → Y) : Prop := ∃ x, ∀ i b, fits x i (w i b)

def certain (ask : I → Prop) : Prop :=
  ∀ w, replies allowed seen ask w → yes fits w

def common (ask : I → Prop) : Prop :=
  ∃ x, ∀ i y, possible allowed seen ask i y → fits x i y

-- Two offending constraints witness an empty intersection. Their sites
-- may be equal. For infinite domains the hypothesis is substantive.
def two (ask : I → Prop) : Prop :=
  ¬common allowed seen fits ask →
    ∃ i y j z, possible allowed seen ask i y ∧ possible allowed seen ask j z ∧
      ∀ x, fits x i y → fits x j z → False

theorem includePair (valid : ∀ i b, allowed i (seen i b))
    (ask : I → Prop) (i j : I) (y z : Y)
    (a : possible allowed seen ask i y) (b : possible allowed seen ask j z) :
    ∃ w, replies allowed seen ask w ∧ (∃ k, w i k = y) ∧ (∃ k, w j k = z) := by
-- BEGIN_PROOF:includePair
  classical
  let w := fun (s : I) (t : Bool) =>
    if ask s then seen s t else
    if t = false ∧ s = i then y else
    if t = true ∧ s = j then z else seen s t
  refine ⟨w, ?_, ?_, ?_⟩
  · intro s t
    by_cases h : ask s
    · simp [w, h, valid]
    · refine ⟨?_, fun f => False.elim (h f)⟩
      simp only [w, ite_eq_right h]
      split
      · next eq => exact eq.2.symm ▸ a.1
      · split
        · next eq => exact eq.2.symm ▸ b.1
        · exact valid s t
  · by_cases h : ask i
    · obtain ⟨k,hk⟩ := a.2 h
      exact ⟨k, by simp [w, h, hk]⟩
    · exact ⟨false, by simp [w,h]⟩
  · by_cases h : ask j
    · obtain ⟨k,hk⟩ := b.2 h
      exact ⟨k, by simp [w, h, hk]⟩
    · exact ⟨true, by simp [w,h]⟩
-- END_PROOF:includePair

theorem interchange (valid : ∀ i b, allowed i (seen i b))
    (ask : I → Prop) (pair : two allowed seen fits ask) :
    certain allowed seen fits ask ↔ common allowed seen fits ask := by
-- BEGIN_PROOF:interchange
  constructor
  · intro every
    apply Classical.byContradiction
    intro no
    obtain ⟨i,y,j,z,a,b,clash⟩ := pair no
    obtain ⟨w,h,⟨s,es⟩,⟨t,et⟩⟩ := includePair allowed seen valid ask i j y z a b
    obtain ⟨x,hx⟩ := every w h
    exact clash x (es ▸ hx i s) (et ▸ hx j t)
  · rintro ⟨x,hx⟩ w hw
    exact ⟨x,fun i b => hx i _ ⟨(hw i b).1,fun a => ⟨b,(hw i b).2 a⟩⟩⟩
-- END_PROOF:interchange

def risk (x : X) (i : I) := ∃ y, allowed i y ∧ ¬ fits x i y

-- Every sufficient disclosure contains the risks of some weight that
-- fits the recorded wave. Every such risk set is itself sufficient.
theorem risks (valid : ∀ i b, allowed i (seen i b))
    (ask : I → Prop) (pair : two allowed seen fits ask) :
    certain allowed seen fits ask ↔
      ∃ x, (∀ i b, fits x i (seen i b)) ∧ ∀ i, risk allowed fits x i → ask i := by
-- BEGIN_PROOF:risks
  rw [interchange allowed seen fits valid ask pair]
  constructor
  · rintro ⟨x,hx⟩
    refine ⟨x,fun i b => hx i _ ⟨valid i b,fun _ => ⟨b,rfl⟩⟩,?_⟩
    rintro i ⟨y,hy,miss⟩
    exact Classical.byContradiction (fun hidden =>
      miss (hx i y ⟨hy,fun f => False.elim (hidden f)⟩))
  · rintro ⟨x,hx,bound⟩
    refine ⟨x,?_⟩
    intro i y hy
    apply Classical.byContradiction
    intro bad
    obtain ⟨b,eq⟩ := hy.2 (bound i ⟨y,hy.1,bad⟩)
    exact bad (eq.symm ▸ hx i b)
-- END_PROOF:risks

-- If the two observations must agree, every allowed pair has its own
-- solution. The two intervals still have no shared solution.
def half (t : Bool) (x : Rat) : Prop :=
  if t then 0 < x ∧ x < 1 else -1 < x ∧ x < 0

theorem tied :
    (∀ w : Bool → Bool, w false = w true → ∃ x, ∀ b, half (w b) x) ∧
    ¬(∃ x, ∀ t, half t x) := by
-- BEGIN_PROOF:tied
  constructor
  · intro w same
    cases h : w true with
    | false =>
      refine ⟨-1/2, ?_⟩
      intro b
      cases b <;> rw [show w _ = false from by grind] <;> simp [half] <;> grind
    | true =>
      refine ⟨1/2, ?_⟩
      intro b
      cases b <;> rw [show w _ = true from by grind] <;> simp [half] <;> grind
  · rintro ⟨x,all⟩
    have l := all false
    have r := all true
    simp [half] at l r
    grind
-- END_PROOF:tied

end TwoReadings
#print axioms TwoReadings.includePair
#print axioms TwoReadings.interchange
#print axioms TwoReadings.risks
#print axioms TwoReadings.tied
