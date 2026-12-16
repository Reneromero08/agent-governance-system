/- A common shift can hide a whole record, even under adaptive queries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassArithmetic272

theorem rawSpan (per span : Nat) (eq : span = per + per + per + per)
    (e f g h : Int) (a : - (per : Int) <= e) (b : e <= per)
    (c : - (per : Int) <= f) (d : f <= per)
    (i : - (per : Int) <= g) (j : g <= per)
    (k : - (per : Int) <= h) (l : h <= per) :
    -(span : Int) <= e - f - g + h /\ e - f - g + h <= (span : Int) := by
-- BEGIN_PROOF:rawSpan
  omega
-- END_PROOF:rawSpan

theorem strictSpan (span guard : Nat) (eq : guard = span + 1)
    (gap : Nat) : span < gap <-> guard <= gap := by
-- BEGIN_PROOF:strictSpan
  omega
-- END_PROOF:strictSpan

-- Four ticks per input unit allow a common half-shift and midpoint
-- without integer rounding. I can be an arbitrary set of sites.
theorem sharedRecord {I : Type} (x y : I -> Int) (lo hi p : Int)
    (lower : forall i, lo <= x i - y i) (upper : forall i, x i - y i <= hi)
    (width : hi - lo <= 4*p) :
    exists (shift : Int) (z : I -> Int), forall i,
      -4*p <= z i - (4*x i + shift) /\ z i - (4*x i + shift) <= 4*p /\
      -4*p <= z i - 4*y i /\ z i - 4*y i <= 4*p := by
  refine ⟨-2*(lo+hi), fun i => 2*(x i+y i)-(lo+hi), ?_⟩
  intro i
  have a := lower i
  have b := upper i
  dsimp
  omega

theorem mustAgree {I : Type} (x y z : I -> Int) (g h p : Int)
    (first : forall i, -(4*p) <= z i - (4*x i+g) /\ z i - (4*x i+g) <= 4*p)
    (second : forall i, -(4*p) <= z i - (4*y i+h) /\ z i - (4*y i+h) <= 4*p)
    (i j : I) : (x i - y i) - (x j - y j) <= 4*p := by
  have a := first i
  have b := first j
  have c := second i
  have d := second j
  omega

theorem obstruction {I A : Type} (read : (I -> Int) -> A) (z : I -> Int)
    (a b : A) (diff : a ≠ b) : ¬(read z = a /\ read z = b) := by
  intro draws
  exact diff (draws.1.symm.trans draws.2)

theorem strictReturns (d p : Int) (h : 0 <= p) :
    (forall x y : Int, -p <= x -> x <= p -> -p <= y -> y <= p -> 0 < d+x-y)
    <-> 2*p < d := by
  constructor
  · intro robust
    have corner := robust (-p) p (by omega) (by omega) (by omega) (by omega)
    omega
  · intros
    omega

-- Optimizing two independent times separately minimizes their maximum.
theorem leastPair {I J : Type} (f : I -> Nat) (g : J -> Nat) (i : I) (j : J)
    (left : forall u, f i <= f u) (right : forall v, g j <= g v)
    (u : I) (v : J) : max (f i) (g j) <= max (f u) (g v) := by
  have a := left u
  have b := right v
  omega

theorem reverseReference (reference x y : Int) :
    (x - reference + reference, y - reference + reference) = (x, y) := by
  simp

end CompassArithmetic272
#print axioms CompassArithmetic272.rawSpan
#print axioms CompassArithmetic272.strictSpan
#print axioms CompassArithmetic272.sharedRecord
#print axioms CompassArithmetic272.mustAgree
#print axioms CompassArithmetic272.obstruction
#print axioms CompassArithmetic272.strictReturns
#print axioms CompassArithmetic272.leastPair
#print axioms CompassArithmetic272.reverseReference
