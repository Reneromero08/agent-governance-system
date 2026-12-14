/- Interactive lower bound, shared subsets and a conditional second prime.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Conversation
open Std Lean.Grind
set_option maxHeartbeats 1500000

-- The label at a node may depend on the entire preceding conversation.
-- Its Boolean branching function sees only that speaker's private oracle.
inductive Protocol (A B : Type) where
  | stop : (B -> Bool) -> Protocol A B
  | alice : (A -> Bool) -> Protocol A B -> Protocol A B -> Protocol A B
  | bob : (B -> Bool) -> Protocol A B -> Protocol A B -> Protocol A B

variable {A B X : Type}

def transcript : Protocol A B -> A -> B -> List Bool
  | .stop _, _, _ => []
  | .alice f l r, a, b => f a :: (if f a then transcript l a b else transcript r a b)
  | .bob f l r, a, b => f b :: (if f b then transcript l a b else transcript r a b)

def answer : Protocol A B -> A -> B -> Bool
  | .stop g, _, b => g b
  | .alice f l r, a, b => if f a then answer l a b else answer r a b
  | .bob f l r, a, b => if f b then answer l a b else answer r a b

theorem cross (p : Protocol A B) (a u : A) (b v : B)
    (h : transcript p a b = transcript p u v) : answer p a v = answer p u v := by
-- BEGIN_PROOF:cross
  induction p with
  | stop f => rfl
  | alice f l r il ir =>
    cases x : f a <;> cases y : f u <;> simp [transcript,answer,x,y] at h ⊢
    · exact ir h
    · exact il h
  | bob f l r il ir =>
    cases x : f b <;> cases y : f v <;> simp [transcript,answer,x,y] at h ⊢
    · exact ir h
    · exact il h
-- END_PROOF:cross

theorem separate (p : Protocol A B) (a u : A) (b v : B)
    (direct : answer p u v = true) (opposite : answer p a v = false) :
    transcript p a b ≠ transcript p u v := by
-- BEGIN_PROOF:separate
  intro e
  have h := cross p a u b v e
  rw [direct,opposite] at h
  contradiction
-- END_PROOF:separate

-- The finite grid, the covering theorem and the analytic step supply
-- the two propositions hit and flipped. They are not proved here.
theorem lower (p : Protocol A B) (a : X -> A) (b : X -> B) (close : X -> X -> Prop)
    (m k : Nat) (direct : ∀ x, answer p (a x) (b x) = true)
    (flipped : ∀ x y, close x y -> answer p (a x) (b y) = false)
    (hit : m <= k -> ∃ x y, close x y ∧
      transcript p (a x) (b x) = transcript p (a y) (b y)) : k+1 <= m := by
-- BEGIN_PROOF:lower
  by_cases h : m <= k
  · obtain ⟨x,y,c,e⟩ := hit h
    exact False.elim (separate p _ _ _ _ (direct y) (flipped x y c) e)
  · omega
-- END_PROOF:lower

theorem evenPath (f : Nat -> Bool) (n : Nat)
    (h : ∀ i, i < 2*n -> f i ≠ f (i+1)) : f (2*n) = f 0 := by
-- BEGIN_PROOF:evenPath
  induction n with
  | zero => rfl
  | succ n ih =>
    have old := ih (fun i hi => h i (by omega))
    have a := h (2*n) (by omega)
    have b := h (2*n+1) (by omega)
    have two : ∀ x y z : Bool, x ≠ y -> y ≠ z -> z = x := by
      intro x y z
      cases x <;> cases y <;> cases z <;> simp
    rw [show 2*(n+1) = 2*n+1+1 by omega]
    exact (two _ _ _ a b).trans old
-- END_PROOF:evenPath

theorem cycle (f : Nat -> Bool) (h : ∀ i, i < 1600 -> f i ≠ f (i+1))
    (endpoints : f 1600 ≠ f 0) : False := by
-- BEGIN_PROOF:cycle
  exact endpoints (evenPath f 800 h)
-- END_PROOF:cycle

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

theorem requested (x a b u v : R) (ea : x-a <= u) (eb : b-x <= v)
    (clear : u+v < b) : 0 < a := by
-- BEGIN_PROOF:requested
  grind
-- END_PROOF:requested

theorem loud (x b u v : R) (h : x-b <= v) (g : b-x <= v)
    (clear : x > 2*(u+v)+v ∨ x < -(2*(u+v)+v)) :
    2*(u+v) < b ∨ b < -(2*(u+v)) := by
-- BEGIN_PROOF:loud
  grind
-- END_PROOF:loud

theorem sameRank (a c b d t : R) (h : a-b <= t) (g : d-c <= t)
    (gap : 2*t < d-b) : a < c := by
-- BEGIN_PROOF:sameRank
  grind
-- END_PROOF:sameRank

theorem faint (u v w a b : R) (left : v <= b) (right : u-w <= b)
    (gap : 2*(a+b)+2*b < u) : 2*(a+b) < w-v := by
-- BEGIN_PROOF:faint
  grind
-- END_PROOF:faint

theorem secondary (x y a b : R) (obs : x-y <= b)
    (margin : a+2*b < x) : a+b < y := by
-- BEGIN_PROOF:secondary
  grind
-- END_PROOF:secondary

theorem binStable (x v lo hi e : R) (l : lo+e < x) (r : x+e < hi)
    (h : x-v <= e) (g : v-x <= e) : lo < v ∧ v < hi := by
-- BEGIN_PROOF:binStable
  grind
-- END_PROOF:binStable

theorem noPartner (a b : R) (ha : a ≠ 0) (hb : b ≠ 0) :
    (-a, (0 : R)) ≠ (a,0) ∧ (-a, (0 : R)) ≠ (0,b) ∧ (-a, (0 : R)) ≠ (-a,-b) := by
-- BEGIN_PROOF:noPartner
  simp only [ne_eq, Prod.mk.injEq]
  grind
-- END_PROOF:noPartner

theorem interval (a b c d x : R) (l : a <= x) (r : x <= b)
    (u : c <= x) (v : x <= d) : a <= d ∧ c <= b := by
-- BEGIN_PROOF:interval
  grind
-- END_PROOF:interval

end Conversation
#print axioms Conversation.cross
#print axioms Conversation.separate
#print axioms Conversation.lower
#print axioms Conversation.evenPath
#print axioms Conversation.cycle
#print axioms Conversation.requested
#print axioms Conversation.loud
#print axioms Conversation.sameRank
#print axioms Conversation.faint
#print axioms Conversation.secondary
#print axioms Conversation.binStable
#print axioms Conversation.noPartner
#print axioms Conversation.interval
