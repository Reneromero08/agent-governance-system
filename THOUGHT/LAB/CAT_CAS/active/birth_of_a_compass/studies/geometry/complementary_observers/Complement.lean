/-
Two identical marginal experiments with different joint interventions.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Complement.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Complement

abbrev State := Prod Bool (Prod Bool (Prod Bool Bool))
abbrev Op := State -> State
theorem states {p : State -> Prop} (h : forall i j k l : Bool, p (i,j,k,l)) :
    forall x, p x := by
  intro x
  exact h x.1 x.2.1 x.2.2.1 x.2.2.2

def neg : Op := fun (a,b,c,d) => (!a,!b,!c,!d)
def plus : State := (true,true,true,true)
def agree : State -> Bool := fun (a,b,_,_) => a == b
def a : Op := fun (i,j,k,l) => (j,k,!i,l)
def b : Op := fun (i,j,k,l) => (j,k,l,!i)
def alt : Op := fun (i,j,k,l) => (j,!k,!l,!i)
def program (t : Op) : Op := fun x => t (t (a (t x)))

-- Our argument holds on any frame population closed under the explicit
-- signed coordinate changes below, including the 384 signed permutations.
structure Frame where
  f : Op
  g : Op
  left : forall x, g (f x) = x
  right : forall x, f (g x) = x
  odd : forall x, f (neg x) = neg (f x)

def post (s m : Frame) : Frame where
  f x := s.f (m.f x)
  g x := m.g (s.g x)
  left x := by rw [s.left, m.left]
  right x := by rw [m.right, s.right]
  odd x := by rw [m.odd, s.odd]

def back (s : Frame) : Frame where
  f := s.g
  g := s.f
  left := s.right
  right := s.left
  odd x := by
    have h := s.left (neg (s.g x))
    rw [s.odd, s.right] at h
    exact h

def Bijective (f : Frame -> Frame) :=
  (forall x y, f x = f y -> x = y) /\ (forall y, exists x, f x = y)

theorem permutes (s : Frame) : Bijective (post s) := by
  have cancel (p m : Frame) : post (back p) (post p m) = m := by
    cases m
    simp [post, back, p.left]
  constructor
  . intro x y h
    have hh := congrArg (post (back s)) h
    rw [cancel, cancel] at hh
    exact hh
  . intro x
    exact Exists.intro (post (back s) x) (cancel (back s) x)

def h : Frame where
  f := fun (i,j,k,l) => (i,j,!k,l)
  g := fun (i,j,k,l) => (i,j,!k,l)
  left := by apply states; decide
  right := by apply states; decide
  odd := by apply states; decide

def spin : Frame where
  f := fun (i,j,k,l) => (j,!i,!k,l)
  g := fun (i,j,k,l) => (!j,i,!k,l)
  left := by apply states; decide
  right := by apply states; decide
  odd := by apply states; decide

def label (m : Frame) := agree (m.f plus)
def reply (t : Op) (m : Frame) : Op := fun x => m.g (t (m.f x))
def trace (t : Op) (m : Frame) := (label m, reply t m)

theorem programs :
    (forall i j k l : Bool, program b (i,j,k,l) = (!j,!i,!k,!l)) /\
    (forall x, program alt x = spin.f x) := by
  constructor
  . decide
  . apply states
    decide

-- Preserve the entire response operator together with its training bit.
theorem local_match :
    Bijective (post h) /\ forall m, trace alt m = trace b (post h m) := by
-- BEGIN_PROOF:local_match
  refine And.intro (permutes h) ?_
  intro m
  have op : forall x, alt x = h.g (b (h.f x)) := by apply states; decide
  have same : forall x, agree (h.f x) = agree x := by apply states; decide
  unfold trace label reply
  simp only [post, same, op]
-- END_PROOF:local_match

def Decisive (t : Op) := forall m n, reply t m = reply t n -> label m = label n

theorem decode (m : Frame) :
    reply (program b) m plus = neg plus <-> label m = true := by
  have k : forall x, program b x = neg x <-> agree x = true := by apply states; decide
  unfold label reply
  rw [<- k]
  constructor
  . intro e
    have z := congrArg m.f e
    rw [m.right, m.odd] at z
    exact z
  . intro e
    rw [e, <- m.odd, m.left]

theorem certain : Decisive (program b) := by
  intro m n e
  have z : label m = true <-> label n = true := by rw [<- decode, <- decode, e]
  exact Bool.eq_iff_iff.mpr z

-- This permutation preserves every response class and exchanges its labels.
theorem balanced :
    Bijective (post spin) /\ forall m,
      reply (program alt) (post spin m) = reply (program alt) m /\
      label (post spin m) = !(label m) := by
  refine And.intro (permutes spin) ?_
  intro m
  constructor
  . funext x
    change m.g (spin.g (program alt (spin.f (m.f x)))) = m.g (program alt (m.f x))
    rw [programs.2, spin.left, programs.2]
  . have k : forall x, agree (spin.f x) = !(agree x) := by apply states; decide
    exact k (m.f plus)

theorem uncertain : Not (Decisive (program alt)) := by
  intro d
  have z := d (post spin h) h (balanced.2 h).1
  rw [(balanced.2 h).2] at z
  cases e : label h <;> rw [e] at z <;> contradiction

-- Any B report invariant to reindexing rows loses this distinction.
-- A is held fixed, so its entire contribution can be built into decideFrom.
theorem no_marginal_decoder {T : Type}
    (summary : (Frame -> Prod Bool Op) -> T)
    (invariant : forall log, summary (fun m => log (post h m)) = summary log)
    (decideFrom : T -> Prop) :
    Not (forall t : Op, decideFrom (summary (trace t)) <-> Decisive (program t)) := by
-- BEGIN_PROOF:no_marginal_decoder
  intro correct
  have eq : trace alt = fun m => trace b (post h m) := funext local_match.2
  have other := correct alt
  rw [eq, invariant] at other
  exact uncertain (other.mp ((correct b).mpr certain))
-- END_PROOF:no_marginal_decoder

-- Follow-up on the tesseract interpretation. True encodes a positive sign.
def pairs : State -> List Int := fun (i,j,k,l) =>
  [if i == j then 1 else -1, if i == k then 1 else -1,
   if i == l then 1 else -1, if j == k then 1 else -1,
   if j == l then 1 else -1, if k == l then 1 else -1]

def even : State -> Bool := fun (i,j,k,l) => (i == j) == (k == l)
def dot (x y : List Int) := ((x.zip y).map fun t => t.1 * t.2).sum

theorem allPairs {p : State -> State -> Prop}
    (k : forall i j l m n o r s : Bool, p (i,j,l,m) (n,o,r,s)) :
    forall x y, p x y := by
  intro x y
  exact k x.1 x.2.1 x.2.2.1 x.2.2.2 y.1 y.2.1 y.2.2.1 y.2.2.2

set_option maxHeartbeats 2000000

theorem antipodes : forall x y,
    pairs x = pairs y <-> x = y \/ x = neg y := by
  apply allPairs
  decide +kernel

theorem gram : forall x y, dot (pairs x) (pairs y) =
    (if pairs x = pairs y then 6 else if even x = even y then -2 else 0) := by
  apply allPairs
  decide +kernel

-- Fix the first sign positive. The other three can be chosen independently.
theorem cube_projection : forall i j k : Bool,
    (pairs (true,i,j,k)).take 3 =
      [if i then 1 else -1, if j then 1 else -1, if k then 1 else -1] /\
    (((pairs (true,i,j,k)).take 3).prod =
      (if even (true,i,j,k) then 1 else -1)) := by
  decide +kernel

end Complement

#print axioms Complement.permutes
#print axioms Complement.programs
#print axioms Complement.local_match
#print axioms Complement.decode
#print axioms Complement.certain
#print axioms Complement.balanced
#print axioms Complement.uncertain
#print axioms Complement.no_marginal_decoder
#print axioms Complement.antipodes
#print axioms Complement.gram
#print axioms Complement.cube_projection
