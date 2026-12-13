/-
Two distinct minima on an integer distance grid and the affine response model.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B theory194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false

namespace Doublet

def dist (p x : Int) : Int := max (p-x) (x-p)
def defect (p x y : Int) : Int := min (dist p x) (dist p y)
def dip (h p x y : Int) : Prop :=
  defect p x y < defect (p-h) x y ∧ defect p x y < defect (p+h) x y

theorem two (h i j x y : Int) (hp : 0 < h)
    (separation : i = j ∨ i+h = j ∨ i+2*h ≤ j)
    (hx : 2*dist i x < h) (hy : 2*dist j y < h) :
    (i < j ∧ dip h i x y ∧ dip h j x y) ↔ 3*h < 2*(x-i)+2*(y-x) := by
-- BEGIN_PROOF:two
  unfold dist at hx hy
  constructor
  · rintro ⟨lt, a, b⟩
    rcases separation with eq | eq | far
    · omega
    · have ha := a.2
      have hb := b.1
      rw [eq] at ha
      rw [show j-h = i by omega] at hb
      omega
    · omega
  · intro gap
    have far : i+2*h ≤ j := by omega
    have inside (p q : Int) (u v : Int)
        (a : 2*max (p-u) (u-p) < h) (b : 2*max (q-v) (v-q) < h)
        (apart : p+2*h ≤ q ∨ q+2*h ≤ p) : dip h p u v := by
      unfold dip defect dist
      constructor <;> omega
    refine ⟨by omega, inside i j x y hx hy (Or.inl far), ?_⟩
    have d := inside j i y x hy hx (Or.inr far)
    unfold dip defect at d ⊢
    simpa only [Int.min_comm] using d
-- END_PROOF:two

def hits (h g : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => hits h g n + (if 2*h ≤ n+g then 1 else 0)

theorem count (h g n : Nat) : hits h g n = n-(2*h-g) := by
-- BEGIN_PROOF:count
  induction n with
  | zero => simp [hits]
  | succ n ih =>
    rw [hits, ih]
    split <;> omega
-- END_PROOF:count

theorem frequency (h g : Nat) : hits h g h = min h (g-h) := by
-- BEGIN_PROOF:frequency
  rw [count]
  omega
-- END_PROOF:frequency

def quadratic (a b c t : Rat) := a*t*t + 2*c*t*(1-t) + b*(1-t)*(1-t)

theorem optimum (a b c t : Rat) :
    (a+b-2*c)*quadratic a b c t =
      a*b-c*c + ((a+b-2*c)*t-(b-c))*((a+b-2*c)*t-(b-c)) := by
-- BEGIN_PROOF:optimum
  unfold quadratic
  grind
-- END_PROOF:optimum

theorem exact (a b c t : Rat) (stationary : (a+b-2*c)*t = b-c) :
    (a+b-2*c)*quadratic a b c t = a*b-c*c := by
-- BEGIN_PROOF:exact
  rw [optimum, stationary]
  grind
-- END_PROOF:exact

end Doublet
#print axioms Doublet.two
#print axioms Doublet.frequency
#print axioms Doublet.optimum
#print axioms Doublet.exact
