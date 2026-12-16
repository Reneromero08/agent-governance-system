/-
FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B proof76.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
-/
import Std
set_option autoImplicit false
namespace Instrument76

theorem cut {G : Type} (m : G → G → G) (inv : G → G) (e : G)
    (assoc : ∀ a b c, m (m a b) c = m a (m b c))
    (le : ∀ x, m e x = x) (re : ∀ x, m x e = x)
    (li : ∀ x, m (inv x) x = e) (ri : ∀ x, m x (inv x) = e)
    (a b c d : G) : m a b = m c d ↔ m (inv c) a = m d (inv b) := by
-- BEGIN_PROOF:cut
  constructor
  · intro h
    have t := congrArg (fun z => m (inv c) (m z (inv b))) h
    change m (inv c) (m (m a b) (inv b)) = m (inv c) (m (m c d) (inv b)) at t
    rw [assoc a b, ri b, re a, assoc c d, ← assoc (inv c) c, li c, le] at t
    exact t
  · intro h
    have t := congrArg (fun z => m (m c z) b) h
    change m (m c (m (inv c) a)) b = m (m c (m d (inv b))) b at t
    rw [← assoc c (inv c), ri c, le a, assoc c (m d (inv b)), assoc d (inv b),
        li b, re d] at t
    exact t
-- END_PROOF:cut

-- A signature difference can rule out every possible control, even
-- a control computed by a program outside our synthesis language.
theorem obstruction {X Y Z : Type} (F G : X → Y) (observe : Y → Y → Z)
    (y : Y) (constant : Z) (fixed : ∀ x, observe (F x) (G x) = constant)
    (miss : observe y y ≠ constant) :
    ¬ ∃ x, F x = y ∧ G x = y := by
-- BEGIN_PROOF:obstruction
  rintro ⟨x,h,k⟩
  have hx := fixed x
  rw [h,k] at hx
  exact miss hx
-- END_PROOF:obstruction

-- A single operational equality can settle a case even without a
-- shared setting producing a requested pair of named outputs.
theorem contrast {X Y A B : Type} (F G : X → Y) (p : Y → A) (q : Y → B)
    (hq : Function.Injective q) (x z : X)
    (fixed : F x = F z) (moves : G x ≠ G z) :
    p (F x) = p (F z) ∧ q (G x) ≠ q (G z) := by
-- BEGIN_PROOF:contrast
  exact ⟨congrArg p fixed, fun h => moves (hq h)⟩
-- END_PROOF:contrast

-- A signed combination, as used by the no-singleton panels.
theorem combine (a b t : Int) (h : a - b = 1) :
    a*t + b*(-t) = t := by
-- BEGIN_PROOF:combine
  rw [Int.mul_neg, ← Int.sub_eq_add_neg, ← Int.sub_mul, h, Int.one_mul]
-- END_PROOF:combine

#print axioms cut
#print axioms obstruction
#print axioms contrast
#print axioms combine
end Instrument76
