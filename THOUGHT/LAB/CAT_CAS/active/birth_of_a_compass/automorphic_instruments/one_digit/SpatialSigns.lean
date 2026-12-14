/- Signed spatial distances, with one bit for each admissible relative sign.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace SpatialSigns

def span (a b c : Bool) : Bool := (a && b) || (b && c) || (a && c)
def mid (a b c : Int) : Int := max (min a b) (min (max a b) c)

theorem cut (a b c t : Int) : mid a b c ≤ t ↔
    (a ≤ t ∧ b ≤ t) ∨ (b ≤ t ∧ c ≤ t) ∨ (a ≤ t ∧ c ≤ t) := by
-- BEGIN_PROOF:cut
  unfold mid
  omega
-- END_PROOF:cut

-- Each pair permits the same sign, the opposite sign, both, or neither.
-- Fix the first sign. The other two give four choices modulo global flip.
def count (a u b v c w : Bool) : Nat :=
  (span a b c).toNat + (span a v w).toNat +
  (span u b w).toNat + (span u v c).toNat

theorem projective : ∀ a u b v c w : Bool,
    span (a || u) (b || v) (c || w) = true ↔ 0 < count a u b v c w := by
-- BEGIN_PROOF:projective
  decide
-- END_PROOF:projective

theorem tree : ∀ a b : Bool, count a (!a) b (!b) false false = 1 := by
-- BEGIN_PROOF:tree
  decide
-- END_PROOF:tree

theorem triangle : ∀ a b c : Bool, count a (!a) b (!b) c (!c) =
    if (a == b) == c then 1 else 3 := by
-- BEGIN_PROOF:triangle
  decide
-- END_PROOF:triangle

-- On a connected graph ordered from a root, choose a parent for each
-- next vertex. Any admissible relative sign on each tree edge can be
-- realized simultaneously. This is about connectivity, not all edges.
theorem mix (ok : Nat → Nat → Bool → Prop) (n : Nat)
    (reaches : ∀ i, i < n → ∃ j, j ≤ i ∧ ∃ b, ok j (i+1) b) :
    ∃ s : Nat → Bool, s 0 = false ∧ ∀ i, i < n →
      ∃ j, j ≤ i ∧ ok j (i+1) (s j ^^ s (i+1)) := by
-- BEGIN_PROOF:mix
  induction n with
  | zero =>
    exact ⟨fun _ => false, rfl, fun i hi => by omega⟩
  | succ n ih =>
    obtain ⟨s,root,good⟩ := ih (fun i hi => reaches i (by omega))
    obtain ⟨j,hj,b,hb⟩ := reaches n (by omega)
    refine ⟨fun k => if k ≤ n then s k else s j ^^ b, by simp [root], ?_⟩
    intro i hi
    by_cases h : i = n
    · subst i
      refine ⟨j,hj,?_⟩
      have cancel : ∀ x y : Bool, (x ^^ (x ^^ y)) = y := by decide
      simpa [hj,show ¬ n + 1 ≤ n by omega,cancel] using hb
    · obtain ⟨k,hk,t⟩ := good i (by omega)
      refine ⟨k,hk,?_⟩
      simpa [show k ≤ n by omega,show i+1 ≤ n by omega] using t
-- END_PROOF:mix

theorem median (x y z : Int) (p : x ≤ y) (q : y ≤ z) :
    mid (y-x) (z-x) (z-y) = max (y-x) (z-y) := by
-- BEGIN_PROOF:median
  unfold mid
  omega
-- END_PROOF:median

theorem shape (a b g : Int) :
    min (a+b-2*g) (a+b+2*g) = a+b-2*max g (-g) := by
-- BEGIN_PROOF:shape
  omega
-- END_PROOF:shape

-- Two exact positively proportional vectors have the same unit direction.
-- Clear the nonzero norm denominator in a single coordinate.
theorem sameDirection (x n a b : Int) :
    (a*x)*(b*n) = (b*x)*(a*n) := by
-- BEGIN_PROOF:sameDirection
  ac_rfl
-- END_PROOF:sameDirection

end SpatialSigns
#print axioms SpatialSigns.cut
#print axioms SpatialSigns.projective
#print axioms SpatialSigns.tree
#print axioms SpatialSigns.triangle
#print axioms SpatialSigns.mix
#print axioms SpatialSigns.median
#print axioms SpatialSigns.shape
#print axioms SpatialSigns.sameDirection
