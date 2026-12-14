/- Collision thresholds and the existence of a pair exchange.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1600000
namespace LinkWindow

-- Finite matchings, ordered x intervals. No assumption on the spacing of y.
theorem pick {A : Type} (w : A → Nat) (p : A → Prop) (h : ∃ a, p a) :
    ∃ a, p a ∧ ∀ b, p b → w a ≤ w b := by
-- BEGIN_PROOF:pick
  classical
  suffices aux : ∀ n : Nat, (∃ a, p a ∧ w a ≤ n) → ∃ a, p a ∧ ∀ b, p b → w a ≤ w b by
    obtain ⟨a,ha⟩ := h
    exact aux (w a) ⟨a,ha,Nat.le_refl _⟩
  intro n
  induction n with
  | zero =>
    rintro ⟨a,ha,r⟩
    exact ⟨a,ha,fun b _ => Nat.le_trans r (Nat.zero_le _)⟩
  | succ n ih =>
    intro ex
    by_cases low : ∃ a, p a ∧ w a ≤ n
    · exact ih low
    obtain ⟨a,ha,r⟩ := ex
    refine ⟨a,ha,?_⟩
    intro b hb
    have k : ¬w b ≤ n := fun q => low ⟨b,hb,q⟩
    omega
-- END_PROOF:pick

-- From another perfect matching find two edges that cross both diagonal cells.
theorem crossing {n : Nat} (f : Fin n → Fin n)
    (inj : ∀ i j, f i = f j → i = j)
    (onto : ∀ j, ∃ i, f i = j)
    (diff : ∃ i, f i ≠ i) :
    ∃ i j, i < j ∧ f j ≤ i ∧ j ≤ f i := by
-- BEGIN_PROOF:crossing
  obtain ⟨a,ha,least⟩ := pick Fin.val (fun t => f t ≠ t) diff
  obtain ⟨b,hb⟩ := onto a
  have ne : a ≠ b := by
    intro e
    subst b
    contradiction
  have moved : f b ≠ b := by rw [hb]; exact ne
  have ab := least b moved
  have desc : ∃ t, f t < t := ⟨b,by omega⟩
  obtain ⟨j,hj,first⟩ := pick Fin.val (fun t => f t < t) desc
  have start : f (f j) ≠ f j := by
    intro h
    have bad := inj _ _ h
    omega
  have existsLeft : ∃ i, f j ≤ i ∧ i < j ∧ f i ≠ i := ⟨f j,by omega,hj,start⟩
  obtain ⟨i,⟨lo,hi,mi⟩,last⟩ :=
    pick (fun t : Fin n => n-t.val) (fun t => f j ≤ t ∧ t < j ∧ f t ≠ t) existsLeft
  have up : i < f i := by
    by_cases h : f i < i
    · have := first i h
      omega
    omega
  refine ⟨i,j,hi,lo,?_⟩
  by_cases less : f i < j
  · have next : f (f i) ≠ f i := fun h => mi (inj _ _ h)
    have := last (f i) ⟨by omega,less,next⟩
    omega
  omega
-- END_PROOF:crossing

theorem pair {n : Nat} (ok : Fin n → Fin n → Prop)
    (self : ∀ i, ok i i)
    (row : ∀ i u v j, u ≤ j → j ≤ v → ok i u → ok i v → ok i j)
    (f : Fin n → Fin n) (inj : ∀ i j, f i = f j → i = j)
    (onto : ∀ j, ∃ i, f i = j) (diff : ∃ i, f i ≠ i)
    (fits : ∀ i, ok i (f i)) :
    ∃ i j, i < j ∧ ok i j ∧ ok j i := by
-- BEGIN_PROOF:pair
  obtain ⟨i,j,h,u,v⟩ := crossing f inj onto diff
  exact ⟨i,j,h,row i i (f i) j (by omega) v (self i) (fits i),
      row j (f j) j i u (by omega) (fits j) (self j)⟩
-- END_PROOF:pair

-- The axes are exact in this hexagon. p/q is the slope and t/q is the
-- maximum distance between clean responses, twice the error allowance.
def fits (a b c x y z t : Int) : Prop :=
  -t ≤ a-x ∧ a-x ≤ t ∧ -t ≤ b-y ∧ b-y ≤ t ∧ -t ≤ c-z ∧ c-z ≤ t

def anonymous (p q t : Int) : Prop :=
  let f := fits q (2*q+p) (2*p)
  let x := 2*q
  let y := p
  let z := q+2*p
  f x y z t ∨ f x z y t ∨ f y x z t ∨ f y z x t ∨ f z x y t ∨ f z y x t

theorem hexagon (p q t : Int) (pos : 0 < q) :
    anonymous p q t ↔
    (-t ≤ 2*p ∧ 2*p ≤ t) ∨ (-t ≤ 2*(p-q) ∧ 2*(p-q) ≤ t) ∨ 2*q ≤ t := by
-- BEGIN_PROOF:hexagon
  unfold anonymous
  simp only [fits]
  omega
-- END_PROOF:hexagon

theorem labeled (p q t : Int) :
    fits q (2*q+p) (2*p) (q+2*p) (2*q) p t ↔ -t ≤ 2*p ∧ 2*p ≤ t := by
-- BEGIN_PROOF:labeled
  unfold fits
  omega
-- END_PROOF:labeled
def unordered (p q x y z t : Int) : Prop :=
  let f := fits q (2*q+p) (2*p)
  f x y z t ∨ f x z y t ∨ f y x z t ∨ f y z x t ∨ f z x y t ∨ f z y x t

theorem swap12 (p q t : Int) (h : 0 < q) :
    unordered p q (2*q) (q+p) (2*p) t ↔ (-t ≤ p ∧ p ≤ t) ∨ q ≤ t := by
-- BEGIN_PROOF:swap12
  unfold unordered
  simp only [fits]
  omega
-- END_PROOF:swap12

theorem otherSwaps (p q t : Int) (_h : 0 < q) :
    unordered p q 0 (2*q+p) (q+2*p) t ∨ unordered p q q p (2*q+2*p) t →
    (-t ≤ p ∧ p ≤ t) ∨ q ≤ t := by
-- BEGIN_PROOF:otherSwaps
  unfold unordered
  simp only [fits]
  omega
-- END_PROOF:otherSwaps

theorem pureWindow (p q t : Int) (h : 0 < q) :
    (anonymous q q t ∧ anonymous p q t ∧
     ¬(unordered q q (2*q) (q+q) (2*q) t ∧ unordered p q (2*q) (q+p) (2*p) t)) ↔
      t < q ∧ ((-t ≤ 2*p ∧ 2*p ≤ t) ∨ (-t ≤ 2*(p-q) ∧ 2*(p-q) ≤ t)) := by
-- BEGIN_PROOF:pureWindow
  rw [hexagon q q t h,hexagon p q t h,swap12 q q t h,swap12 p q t h]
  omega
-- END_PROOF:pureWindow
open Std Lean.Grind
variable {F : Type} [CommRing F] [LE F] [LT F] [LawfulOrderLT F]
  [IsLinearOrder F] [OrderedRing F]

-- A and B are readings of y+c*x and y+d*x still attached to a y packet.
-- X is the separate x reading. b is its original value, a the original
-- x on the y side and u an alternative x for the same y packet.
theorem gap (a b y u v c d A B X e g h : F) (s : c ≤ d)
    (xb : b-X ≤ h) (xu : X-u ≤ h)
    (aa : y+c*a-A ≤ e) (ab : A-(v+c*u) ≤ e)
    (ba : B-(y+d*a) ≤ g) (bb : v+d*u-B ≤ g) :
    (d-c)*(b-a) ≤ 2*((d-c)*h+e+g) := by
-- BEGIN_PROOF:gap
  have k : 0 ≤ d-c := by grind
  have := OrderedRing.mul_le_mul_of_nonneg_left xb k
  have := OrderedRing.mul_le_mul_of_nonneg_left xu k
  grind
-- END_PROOF:gap

theorem scale (t w e : F) (lo : 0 ≤ t) (hi : t ≤ 1)
    (a : -e ≤ w) (b : w ≤ e) : -e ≤ t*w ∧ t*w ≤ e := by
-- BEGIN_PROOF:scale
  have hp : 0 ≤ e := by grind
  have := OrderedRing.mul_le_mul_of_nonneg_left a lo
  have := OrderedRing.mul_le_mul_of_nonneg_left b lo
  have := OrderedRing.mul_le_mul_of_nonneg_left hi hp
  grind
-- END_PROOF:scale

theorem signedScale (t w e : F) (lo : -1 ≤ t) (hi : t ≤ 1)
    (a : -e ≤ w) (b : w ≤ e) : -e ≤ t*w ∧ t*w ≤ e := by
-- BEGIN_PROOF:signedScale
  by_cases h : 0 ≤ t
  · exact scale t w e h hi a b
  have := scale (-t) (-w) e (by grind) (by grind) (by grind) (by grind)
  grind
-- END_PROOF:signedScale

theorem witness (t a y c h r v e : F)
    (lo : -1 ≤ t) (hi : t ≤ 1) (pos : 0 ≤ h)
    (left : -e ≤ v+c*r) (right : v+c*r ≤ e) :
    let b := a+2*t*(h+r)
    let u := a+2*t*r
    let w := y+2*t*v
    let X := b-t*h
    let Z := y+c*a+t*(v+c*r)
    (-h ≤ X-b ∧ X-b ≤ h) ∧ (-h ≤ X-u ∧ X-u ≤ h) ∧
    (-e ≤ Z-(y+c*a) ∧ Z-(y+c*a) ≤ e) ∧ (-e ≤ Z-(w+c*u) ∧ Z-(w+c*u) ≤ e) := by
-- BEGIN_PROOF:witness
  dsimp
  have := signedScale t (v+c*r) e lo hi left right
  have := signedScale t h h lo hi (by grind) (by grind)
  grind
-- END_PROOF:witness

theorem convex (a b l h s t u v : F)
    (ordered : a ≤ s ∧ s ≤ u ∧ b ≤ t ∧ t ≤ v)
    (first : a ≤ h ∧ l ≤ b) (last : u ≤ h ∧ l ≤ v) :
    s ≤ h ∧ l ≤ t := by
-- BEGIN_PROOF:convex
  grind
-- END_PROOF:convex

end LinkWindow

#print axioms LinkWindow.pick
#print axioms LinkWindow.crossing
#print axioms LinkWindow.pair
#print axioms LinkWindow.hexagon
#print axioms LinkWindow.labeled
#print axioms LinkWindow.swap12
#print axioms LinkWindow.otherSwaps
#print axioms LinkWindow.pureWindow
#print axioms LinkWindow.gap
#print axioms LinkWindow.scale
#print axioms LinkWindow.signedScale
#print axioms LinkWindow.witness
#print axioms LinkWindow.convex
