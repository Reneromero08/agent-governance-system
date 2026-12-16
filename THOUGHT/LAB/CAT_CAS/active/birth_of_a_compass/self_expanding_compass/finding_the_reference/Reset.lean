/-
FRAME: bridge
CONSTRUCTION INPUTS: candidate laws, composable commands, neutral input and an opaque sensor
VERIFICATION INPUTS: a common section, fixed injective relabelling and the hidden order of multiplication
CARRIER: catalytic_tape
REPRO: python -B probe75.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn a disagreement into an observable equality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analyst extension after transfer with additional control of both inputs
-/
import Std
set_option autoImplicit false
namespace Reset75

-- If both laws admit the same reset, one can replay the first
-- prediction through either law. Only equality within a run matters.
theorem replay {X Y A B : Type} (F G : X → Y) (reset : Y → X)
    (hf : ∀ y, F (reset y) = y) (hg : ∀ y, G (reset y) = y)
    (p : Y → A) (q : Y → B) (hq : Function.Injective q) (x : X) :
    p (F x) = p (F (reset (F x))) ∧
    (q (G x) = q (G (reset (F x))) ↔ G x = F x) := by
-- BEGIN_PROOF:replay
  rw [hf, hg]
  exact ⟨rfl, ⟨fun h => hq h, fun h => congrArg q h⟩⟩
-- END_PROOF:replay

-- The hidden labels may differ completely between the two models.
theorem same_partition {X Y A B : Type} (F G : X → Y) (reset : Y → X)
    (hf : ∀ y, F (reset y) = y) (hg : ∀ y, G (reset y) = y)
    (p : Y → A) (q : Y → B) (hp : Function.Injective p) (hq : Function.Injective q) :
    (∀ x z, p (F x) = p (F z) ↔ q (G x) = q (G z)) ↔ ∀ x, F x = G x := by
-- BEGIN_PROOF:same_partition
  constructor
  · intro h x
    have pair := replay F G reset hf hg p q hq x
    exact (pair.2.mp ((h x _).mp pair.1)).symm
  · intro eq x z
    rw [eq x, eq z]
    exact ⟨fun h => congrArg q (hp h), fun h => congrArg p (hq h)⟩
-- END_PROOF:same_partition

theorem order {Y : Type} (m : Y → Y → Y) (e : Y)
    (left : ∀ y, m e y = y) (right : ∀ y, m y e = y)
    (cancel : ∀ a b r, m a r = m b r → a = b) (a b y : Y) :
    m (m e y) e = y ∧ m (m y e) e = y ∧
    (m (m a b) a = m (m b a) a ↔ m a b = m b a) := by
-- BEGIN_PROOF:order
  rw [left, right, right]
  exact ⟨rfl, rfl, ⟨cancel _ _ _, fun h => congrArg (fun z => m z a) h⟩⟩
-- END_PROOF:order

#print axioms replay
#print axioms same_partition
#print axioms order
end Reset75
