/- What can the next measurement settle, and how much must be retained?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1600000
set_option exponentiation.threshold 1024
namespace ThirdProbe
open Std Lean.Grind

variable {Y Q X : Type}

def exclusive (a b : Y → Prop) := ∃ y, a y ∧ ¬ b y

theorem useless (a b : Y → Prop) :
    (¬ exclusive a b ∧ ¬ exclusive b a) ↔ (∀ y, a y ↔ b y) := by
-- BEGIN_PROOF:useless
  unfold exclusive
  grind
-- END_PROOF:useless

theorem decideSign (a b : Y → Prop) :
    (∃ f : Y → Bool, (∀ y, a y → f y = true) ∧ (∀ y, b y → f y = false)) ↔
    ¬ ∃ y, a y ∧ b y := by
-- BEGIN_PROOF:decideSign
  classical
  constructor
  · rintro ⟨f, ha, hb⟩ ⟨y,h,k⟩
    have := ha y h
    have := hb y k
    grind
  · intro disjoint
    refine ⟨fun y => if a y then true else false, ?_, ?_⟩
    · intro y h
      simp [h]
    · intro y h
      have h' : ¬ a y := fun h0 => disjoint ⟨y,h0,h⟩
      simp [h']
-- END_PROOF:decideSign

-- The ideal observer sees even the complete response function. Every
-- finite adaptive use of that function also induces such a decoder.
theorem shared (a b : X → Prop) (obs : X → Q → Y)
    (same : ∃ u v, a u ∧ b v ∧ ∀ q, obs u q = obs v q) :
    ¬ ∃ f : (Q → Y) → Bool, (∀ u, a u → f (obs u) = true) ∧
                                (∀ v, b v → f (obs v) = false) := by
-- BEGIN_PROOF:shared
  obtain ⟨u,v,hu,hv,eq⟩ := same
  rintro ⟨f,h,k⟩
  have r := h u hu
  rw [show obs u = obs v from funext eq, k v hv] at r
  cases r
-- END_PROOF:shared

def inRange (a b z : Int) := a ≤ z ∧ z ≤ b

theorem clash (l u r s : Q → Int) (h : ∀ i, l i ≤ u i) (k : ∀ i, r i ≤ s i) :
    (∃ z : Q → Int, ∀ i, inRange (l i) (u i) (z i) ∧ inRange (r i) (s i) (z i)) ↔
    ∀ i, l i ≤ s i ∧ r i ≤ u i := by
-- BEGIN_PROOF:clash
  unfold inRange
  constructor
  · rintro ⟨z,hz⟩ i
    have := hz i
    omega
  · intro cross
    refine ⟨fun i => max (l i) (r i), ?_⟩
    intro i
    have := cross i
    have := h i
    have := k i
    dsimp
    omega
-- END_PROOF:clash

theorem margin (l h a b v w : Int) (left : a ≤ l ∧ h ≤ b) :
    max (a-w) (v-b) ≤ max (l-w) (v-h) := by
-- BEGIN_PROOF:margin
  omega
-- END_PROOF:margin

theorem touching (x y e : Int) (ord : x ≤ y) (he : 0 ≤ e) :
    (∃ z, inRange (x-e) (x+e) z ∧ inRange (y-e) (y+e) z) ↔ y-x ≤ 2*e := by
-- BEGIN_PROOF:touching
  unfold inRange
  constructor
  · rintro ⟨z,h,k⟩
    omega
  · intro gap
    exact ⟨x+e,by omega⟩
-- END_PROOF:touching

theorem falsePrune :
    inRange (1-2) (1+2) 0 ∧ inRange (0-2) (0+2) 1 ∧
    inRange (0-1) (0+1) (-1) ∧ ¬ inRange (1-1) (1+1) (-1) := by
-- BEGIN_PROOF:falsePrune
  unfold inRange
  decide
-- END_PROOF:falsePrune

-- Count endpoint records in the scalar model.
theorem rankWindow (a b e u : Int) (ord : a ≤ b) (ha : inRange (a-e) (a+e) u)
    (hb : inRange (b-e) (b+e) u) :
    0 ≤ b-a ∧ b-a ≤ 2*e ∧ b-e ≤ u ∧ u ≤ a+e := by
-- BEGIN_PROOF:rankWindow
  unfold inRange at *
  omega
-- END_PROOF:rankWindow

theorem distinguish (a b e z : Int) (h : a ≤ b ∧ b-a ≤ 2*e) :
    (∃ u, inRange (a-e) (a+e) u ∧ inRange (b-e) (b+e) u ∧ inRange (u-e) (u+e) z) ↔
     inRange (b-2*e) (a+2*e) z := by
-- BEGIN_PROOF:distinguish
  unfold inRange
  constructor
  · rintro ⟨u,ha,hb,hc⟩
    omega
  · intro hz
    exact ⟨max (b-e) (z-e),by omega⟩
-- END_PROOF:distinguish

theorem cellSpacing (l h r s e a b c d : Int) (he : 0 ≤ e) (gap : h+2*e ≤ r)
    (u : inRange l h a) (v : inRange r s c) (w : b ≤ a+2*e) (z : c ≤ d) :
    a ≤ c ∧ b ≤ d := by
-- BEGIN_PROOF:cellSpacing
  unfold inRange at *
  omega
-- END_PROOF:cellSpacing

variable {R : Type} [CommRing R]

theorem projection (x y p q : R) :
    let a := y-p*x
    let b := y+q*x
    b-a = (p+q)*x ∧ q*a+p*b = (p+q)*y := by
-- BEGIN_PROOF:projection
  dsimp
  grind
-- END_PROOF:projection

theorem corners [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
    (l u v h a b p q : R) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (x : l ≤ a ∧ a ≤ u) (y : v ≤ b ∧ b ≤ h) :
    v-u ≤ b-a ∧ b-a ≤ h-l ∧ q*l+p*v ≤ q*a+p*b ∧ q*a+p*b ≤ q*u+p*h := by
-- BEGIN_PROOF:corners
  have := OrderedRing.mul_le_mul_of_nonneg_left x.1 hq
  have := OrderedRing.mul_le_mul_of_nonneg_left y.1 hp
  have := OrderedRing.mul_le_mul_of_nonneg_left x.2 hq
  have := OrderedRing.mul_le_mul_of_nonneg_left y.2 hp
  grind
-- END_PROOF:corners

def block : Nat :=
    (59174400098 * 891120851746 * 232631621029 * 415054117465)^3

theorem bitBounds :
    2^496 < 1981941195566*block ∧ 3058972222842*block+1 ≤ 2^497 := by
-- BEGIN_PROOF:bitBounds
  unfold block
  decide
-- END_PROOF:bitBounds

def graph : List ((Nat × Nat) × (Nat × Nat)) :=
  [((0,0),(1,1)), ((0,0),(1,3)), ((0,0),(2,2)), ((0,0),(2,4)),
   ((0,1),(2,2)), ((0,1),(2,4)), ((0,1),(4,4)), ((0,2),(1,1)),
   ((0,2),(1,3)), ((0,2),(3,3)), ((1,1),(2,4)), ((1,1),(4,4)),
   ((1,3),(2,2)), ((2,2),(3,3))]

def valid {A : Type} (f : Nat × Nat → A) :=
  ∀ e ∈ graph, f e.1 ≠ f e.2

theorem bitFails (f : Nat × Nat → Bool) : ¬ valid f := by
-- BEGIN_PROOF:bitFails
  intro h
  have a := h ((0,0),(1,1)) (by decide)
  have b := h ((0,0),(2,4)) (by decide)
  have c := h ((1,1),(2,4)) (by decide)
  have no : ∀ x y z : Bool, x ≠ y → x ≠ z → y ≠ z → False := by decide
  exact no _ _ _ a b c
-- END_PROOF:bitFails

def colour (v : Nat × Nat) : Fin 3 :=
  match v.1 with
  | 1 | 3 => 1
  | 2 | 4 => 2
  | _ => 0

theorem threeLetters : valid colour := by
-- BEGIN_PROOF:threeLetters
  unfold valid
  decide
-- END_PROOF:threeLetters

end ThirdProbe

#print axioms ThirdProbe.useless
#print axioms ThirdProbe.decideSign
#print axioms ThirdProbe.shared
#print axioms ThirdProbe.clash
#print axioms ThirdProbe.margin
#print axioms ThirdProbe.touching
#print axioms ThirdProbe.falsePrune
#print axioms ThirdProbe.rankWindow
#print axioms ThirdProbe.distinguish
#print axioms ThirdProbe.cellSpacing
#print axioms ThirdProbe.projection
#print axioms ThirdProbe.corners
#print axioms ThirdProbe.bitBounds
#print axioms ThirdProbe.bitFails
#print axioms ThirdProbe.threeLetters
