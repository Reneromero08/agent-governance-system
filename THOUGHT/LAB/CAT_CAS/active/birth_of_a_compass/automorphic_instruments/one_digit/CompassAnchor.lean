/- Decisions on a common transcript and relative orientation in two frames.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassAnchor
open Std Lean.Grind
set_option maxHeartbeats 1400000

-- A deterministic decision tree. The answer can be an arbitrary type.
inductive Tree (I V W : Type) where
  | stop : W -> Tree I V W
  | ask : I -> (V -> Tree I V W) -> Tree I V W

variable {I V W : Type}

def run (f : I -> V) : Tree I V W -> W
  | .stop w => w
  | .ask i k => run f (k (f i))

def seen (f : I -> V) : Tree I V W -> List I
  | .stop _ => []
  | .ask i k => i :: seen f (k (f i))

theorem decision (f g : I -> V) (d : Tree I V W)
    (h : ∀ i ∈ seen f d, g i = f i) : run g d = run f d := by
-- BEGIN_PROOF:decision
  induction d with
  | stop w => rfl
  | ask i k ih =>
    have same : g i = f i := h i (by simp [seen])
    rw [run,run,same]
    exact ih (f i) (fun j hj => h j (by simp [seen,hj]))
-- END_PROOF:decision

variable {R : Type} [CommRing R]
variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

-- It suffices to match the indices seen on one path, not every index.
theorem noReader (f g h : I -> V) (d : Tree I V R)
    (hg : ∀ i ∈ seen f d, g i = f i) (hh : ∀ i ∈ seen f d, h i = f i)
    (a b e : R) (gap : 2*e < a-b)
    (ga : a-run g d <= e) (hb : run h d-b <= e) : False := by
-- BEGIN_PROOF:noReader
  rw [decision f g d hg] at ga
  rw [decision f h d hh] at hb
  grind
-- END_PROOF:noReader

theorem centers (x y z e : R) (lo : x <= z) (hi : z <= y)
    (width : y-x < 2*e) : -2*e < 2*z-x-y ∧ 2*z-x-y < 2*e := by
-- BEGIN_PROOF:centers
  grind
-- END_PROOF:centers

theorem gain (u v a b g : R) (contrast : a-b = u-v) (mean : 2*g = u+v-a-b) :
    g+a = u ∧ g+b = v := by
-- BEGIN_PROOF:gain
  grind
-- END_PROOF:gain

-- D_(nu*p) - D_nu * D_p = A*gap_p/2 for coprime inputs.
omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem evenProduct (x y u v : R) :
    2*(x*u+y*v)-(x+y)*(u+v) = (x-y)*(u-v) := by
-- BEGIN_PROOF:evenProduct
  grind
-- END_PROOF:evenProduct

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem oddContrast (x y a b c : R) :
    (c+x*(a+b)+y*(a-b))-(c+x*(a-b)+y*(a+b)) = 2*(x-y)*b := by
-- BEGIN_PROOF:oddContrast
  grind
-- END_PROOF:oddContrast

theorem signMargin (x y v e : R) (bound : x-y <= 2*e)
    (h : 3*e < x) (g : y-v <= e) : 0 < v := by
-- BEGIN_PROOF:signMargin
  grind
-- END_PROOF:signMargin

theorem robust (x y v e p : R) (bound : x-y <= p)
    (h : e+p < x) (g : y-v <= e) : e < y ∧ 0 < v := by
-- BEGIN_PROOF:robust
  grind
-- END_PROOF:robust

-- Relative bit = XOR of local readings of the same asymmetric standard.
-- The payload can be an unrelated prime on another state.
theorem transfer (anchor a b target : Bool) :
    (((anchor ^^ a) ^^ (anchor ^^ b)) ^^ (target ^^ b)) = (target ^^ a) := by
-- BEGIN_PROOF:transfer
  cases anchor <;> cases a <;> cases b <;> cases target <;> rfl
-- END_PROOF:transfer

theorem drift (anchor a b target : Bool) :
    (((anchor ^^ a) ^^ (anchor ^^ b)) ^^ (target ^^ (!b))) ≠ (target ^^ a) := by
-- BEGIN_PROOF:drift
  cases anchor <;> cases a <;> cases b <;> cases target <;> decide
-- END_PROOF:drift

-- A nonzero gap promise and an always-sound reader have different costs.
theorem promise (x y e : R) (h : e < x) (g : x-y <= e) : 0 < y := by
-- BEGIN_PROOF:promise
  grind
-- END_PROOF:promise

theorem certify (x y e : R) (h : 2*e < x) (g : x-y <= e) : e < y := by
-- BEGIN_PROOF:certify
  grind
-- END_PROOF:certify

-- A reader sound at equality must remain silent on an indistinguishable
-- nonzero input, even when the two frames are already aligned.
theorem tie (f g : I -> V) (d : Tree I V (Option Bool))
    (hg : ∀ i ∈ seen f d, g i = f i) (silent : run f d = none) : run g d = none := by
-- BEGIN_PROOF:tie
  rw [decision f g d hg,silent]
-- END_PROOF:tie

theorem four (k : Nat) (noTriple : k <= 3 -> False) (reader : k <= 4) :
    k = 4 := by
-- BEGIN_PROOF:four
  have h : ¬ k <= 3 := noTriple
  omega
-- END_PROOF:four

end CompassAnchor
#print axioms CompassAnchor.decision
#print axioms CompassAnchor.noReader
#print axioms CompassAnchor.centers
#print axioms CompassAnchor.gain
#print axioms CompassAnchor.evenProduct
#print axioms CompassAnchor.oddContrast
#print axioms CompassAnchor.signMargin
#print axioms CompassAnchor.robust
#print axioms CompassAnchor.transfer
#print axioms CompassAnchor.drift
#print axioms CompassAnchor.promise
#print axioms CompassAnchor.certify
#print axioms CompassAnchor.tie
#print axioms CompassAnchor.four
