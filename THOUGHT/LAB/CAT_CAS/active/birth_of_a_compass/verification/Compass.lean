/-
The Birth of a Compass. A direct proof in Lean, independent of the simulator.
FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: information in individual and joint signed-route observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite geometry
-/
import Std
set_option autoImplicit false

namespace Compass

inductive Port where
  | b | c | d | e
  deriving DecidableEq, Repr

open Port

structure Wire where
  port : Port
  neg : Bool
  deriving DecidableEq, Repr

abbrev Route := Port -> Wire
abbrev State := Port -> Bool

def row {T : Type} (i j k l : T) : Port -> T
  | b => i
  | c => j
  | d => k
  | e => l

def pos (i : Port) : Wire := {port := i, neg := false}
def neg (i : Port) : Wire := {port := i, neg := true}
def turn (s : Bool) (z : Wire) : Wire := {z with neg := z.neg ^^ s}
def sub (m : Route) (z : Wire) : Wire := turn z.neg (m z.port)
def readSign (x : State) (z : Wire) : Bool := x z.port ^^ z.neg
def same (m : Route) (x : State) (i j : Port) : Bool :=
  readSign x (m i) == readSign x (m j)

-- Each output names a distinct input. Fits is exactly left o m = m o right.
def Valid (m : Route) : Prop :=
  forall i j, (m i).port = (m j).port -> i = j
def Fits (m left right : Route) : Prop :=
  forall i, sub m (left i) = sub right (m i)
def twist (s : State) (m : Route) : Route := fun i => turn (s i) (m i)

private theorem turn_twice (s : Bool) (z : Wire) : turn s (turn s z) = z := by
  cases z with
  | mk i k => cases k <;> cases s <;> rfl

private theorem turn_comm (s t : Bool) (z : Wire) :
    turn s (turn t z) = turn t (turn s z) := by
  cases z with
  | mk i k => cases k <;> cases s <;> cases t <;> rfl

private theorem read_turn (x : State) (s : Bool) (z : Wire) :
    readSign x (turn s z) = (readSign x z ^^ s) := by
  unfold readSign turn
  simp only [Bool.xor_assoc]

theorem twist_twice (s : State) (m : Route) : twist s (twist s m) = m := by
-- BEGIN_PROOF:twist_twice
  funext i
  exact turn_twice (s i) (m i)
-- END_PROOF:twist_twice

theorem twist_fits {m left right : Route} (s : State)
    (stable : forall i, s (left i).port = s i) (ok : Fits m left right) :
    Fits (twist s m) left right := by
-- BEGIN_PROOF:twist_fits
  intro i
  change turn (left i).neg (turn (s (left i).port) (m (left i).port)) =
    turn ((m i).neg ^^ s i) (right (m i).port)
  rw [stable, turn_comm]
  change turn (s i) (sub m (left i)) = _
  rw [ok i]
  unfold sub
  simp only [turn, Bool.xor_assoc]
-- END_PROOF:twist_fits

-- The global sign symmetry works simultaneously for ANY collection of
-- observations. Thus no distinction within such a family can fix an A sign.
theorem global_obstruction (allowed : Route -> Route -> Prop) (m : Route)
    (x : State) (valid : Valid m)
    (observed : forall l r, allowed l r -> Fits m l r) :
    exists n : Route, Valid n /\
      (forall l r, allowed l r -> Fits n l r) /\
      (forall i, readSign x (n i) = !(readSign x (m i))) /\
      (forall i j, same n x i j = same m x i j) := by
-- BEGIN_PROOF:global_obstruction
  refine Exists.intro (twist (fun _ => true) m) ?_
  refine And.intro valid (And.intro ?_ (And.intro ?_ ?_))
  . intro l r h
    exact twist_fits _ (fun _ => rfl) (observed l r h)
  . intro i
    simp [twist, read_turn]
  . intro i j
    simp [same, twist, read_turn]
    cases readSign x (m i) <;> cases readSign x (m j) <;> rfl
-- END_PROOF:global_obstruction

def comp (l r : Route) : Route := fun i => sub r (l i)

private theorem assoc (l m r : Route) :
    comp (comp l m) r = comp l (comp m r) := by
  funext i
  simp only [comp, sub, turn, Bool.xor_assoc]

private theorem changes (a b u v : Bool) (h : Not (u = v)) :
    ((a ^^ u) == (b ^^ v)) = !(a == b) := by
  cases a <;> cases b <;> cases u <;> cases v <;> first | rfl | contradiction

-- A symmetry can exchange the endpoints as well as reverse one sign.
-- This is the criterion called opposite in the finite replay.
def Reverses (g : Route) (i j : Port) : Prop :=
  (((g i).port = i /\ (g j).port = j) \/
   ((g i).port = j /\ (g j).port = i)) /\ Not ((g i).neg = (g j).neg)

theorem reverse_answer (g l r m : Route) (i j : Port) (x : State)
    (vg : Valid g) (vm : Valid m) (comm : Fits g l l)
    (obs : Fits m l r) (rev : Reverses g i j) :
    Valid (comp g m) /\ Fits (comp g m) l r /\
    same (comp g m) x i j = !(same m x i j) := by
-- BEGIN_PROOF:reverse_answer
  refine And.intro ?_ (And.intro ?_ ?_)
  . intro s t h
    exact vg _ _ (vm (g s).port (g t).port h)
  . have hg : comp l g = comp g l := funext comm
    have hm : comp l m = comp m r := funext obs
    have ht : comp l (comp g m) = comp (comp g m) r := by
      rw [<- assoc, hg, assoc, hm, assoc]
    exact congrFun ht
  . simp only [same, comp, sub, read_turn]
    rw [changes _ _ _ _ rev.2]
    rcases rev.1 with h | h
    . rw [h.1, h.2]
    . rw [h.1, h.2]
      cases readSign x (m i) <;> cases readSign x (m j) <;> rfl
-- END_PROOF:reverse_answer

-- On a finite response class, an injective sign-reversing action pairs
-- opposite counts, even if its square is not the identity.
theorem undo_left (g inverse m : Route)
    (undo : comp inverse g = pos) : comp inverse (comp g m) = m := by
-- BEGIN_PROOF:undo_left
  rw [<- assoc, undo]
  funext i
  simp [comp, sub, turn, pos]
-- END_PROOF:undo_left

namespace Case47

inductive Button where
  | one | two | three | four
  deriving DecidableEq, Repr
open Button

-- records.jsonl, zero-based menu 47. The fixture is checked against the
-- original row independently of the proof. True denotes a positive phase.
def left : Button -> Route
  | one   => row (neg d) (neg b) (pos c) (pos e)
  | two   => row (neg b) (neg c) (neg d) (pos e)
  | three => row (neg d) (pos c) (neg b) (pos e)
  | four  => row (pos c) (neg b) (pos e) (neg d)

def right : Button -> Route
  | one   => row (neg e) (pos c) (neg b) (pos d)
  | two   => row (neg b) (pos c) (neg d) (neg e)
  | three => row (neg e) (pos c) (pos d) (neg b)
  | four  => row (pos d) (pos e) (neg b) (neg c)

def x : State := row true true false false
def m49 : Route := row (pos b) (pos d) (pos e) (neg c)
def m62 : Route := row (neg b) (neg d) (neg e) (pos c)
def m48 : Route := row (pos b) (pos d) (pos e) (pos c)
def m50 : Route := row (pos b) (pos d) (neg e) (pos c)
def m324 : Route := row (pos e) (neg c) (pos b) (pos d)

def mask : Button -> State
  | four => row false false true true
  | _    => row false false false true

-- This involution is a bijection between opposite answers inside each
-- single-response class. The right-hand observation and input are arbitrary.
theorem single_balance (k : Button) (r : Route) (z : State) :
    exists f : Route -> Route,
      (forall m, f (f m) = m) /\
      (forall m, Valid m -> Fits m (left k) r ->
        Valid (f m) /\ Fits (f m) (left k) r /\
        same (f m) z b e = !(same m z b e)) := by
-- BEGIN_PROOF:single_balance
  refine Exists.intro (twist (mask k)) (And.intro (twist_twice _) ?_)
  intro m valid fit
  have stable : forall i, mask k ((left k) i).port = mask k i := by
    intro i
    cases k <;> cases i <;> rfl
  refine And.intro valid (And.intro (twist_fits _ stable fit) ?_)
  have hb : mask k b = false := by cases k <;> rfl
  have he : mask k e = true := by cases k <;> rfl
  simp only [same, twist, hb, he, read_turn]
  cases readSign z (m b) <;> cases readSign z (m e) <;> rfl
-- END_PROOF:single_balance

private theorem fixed_wire (w : Wire) (h : w = sub (right one) w) :
    w = pos c \/ w = neg c := by
  cases w with
  | mk p s => cases p <;> cases s <;> revert h <;> decide

private def reconstruct (we : Wire) : Route :=
  let wd := turn true (sub (right four) we)
  let wc := sub (right one) wd
  row (turn true (sub (right one) wc)) wc wd we

-- Necessity, for every possible route, without a trusted table of maps.
theorem pair_exhaustive (m : Route) (first : Fits m (left one) (right one))
    (fourth : Fits m (left four) (right four)) : m = m49 \/ m = m62 := by
-- BEGIN_PROOF:pair_exhaustive
  have plain (w : Wire) : turn false w = w := by
    cases w with
    | mk i k => cases k <;> rfl
  have pull {u v : Wire} (h : turn true u = v) : u = turn true v := by
    rw [<- h, turn_twice]
  have he : turn false (m e) = sub (right one) (m e) := first e
  rw [plain] at he
  have hd : m d = turn true (sub (right four) (m e)) := pull (fourth e)
  have hc : turn false (m c) = sub (right one) (m d) := first d
  rw [plain] at hc
  have hb : m b = turn true (sub (right one) (m c)) := pull (first c)
  have rebuild : m = reconstruct (m e) := by
    funext i
    cases i <;> simp only [reconstruct, row, hb, hc, hd]
  rcases fixed_wire (m e) he with h | h
  . exact Or.inr (rebuild.trans (congrArg reconstruct h))
  . exact Or.inl (rebuild.trans (congrArg reconstruct h))
-- END_PROOF:pair_exhaustive

def fitsBoth (m : Route) (i j : Button) : Prop :=
  Valid m /\ Fits m (left i) (right i) /\ Fits m (left j) (right j)

theorem survivors :
    Not (m49 = m62) /\ (forall k, Fits m49 (left k) (right k)) /\
    (forall k, Fits m62 (left k) (right k)) /\ Valid m49 /\ Valid m62 := by
-- BEGIN_PROOF:survivors
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_)))
  . intro h
    have bad : pos b = neg b := congrFun h b
    contradiction
  . intro k i
    cases k <;> cases i <;> rfl
  . intro k i
    cases k <;> cases i <;> rfl
  . intro i j
    cases i <;> cases j <;> decide
  . intro i j
    cases i <;> cases j <;> decide
-- END_PROOF:survivors

theorem joint_answer (m : Route) (h : fitsBoth m one four) :
    same m x b e = false := by
-- BEGIN_PROOF:joint_answer
  rcases pair_exhaustive m h.2.1 h.2.2 with rfl | rfl <;> rfl
-- END_PROOF:joint_answer

-- A countermodel answering yes is enough for every other pair, since m62
-- supplies the no answer to the entire panel.
theorem other_pairs :
    fitsBoth m48 one two /\ fitsBoth m48 one three /\ fitsBoth m48 two three /\
    fitsBoth m50 two four /\ fitsBoth m324 three four /\
    same m48 x b e = true /\ same m50 x b e = true /\
    same m324 x b e = true /\ same m62 x b e = false := by
-- BEGIN_PROOF:other_pairs
  have v48 : Valid m48 := by intro i j; cases i <;> cases j <;> decide
  have v50 : Valid m50 := by intro i j; cases i <;> cases j <;> decide
  have v324 : Valid m324 := by intro i j; cases i <;> cases j <;> decide
  refine And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ (And.intro ?_ ?_))))
  . exact And.intro v48 (And.intro (by intro i; cases i <;> rfl) (by intro i; cases i <;> rfl))
  . exact And.intro v48 (And.intro (by intro i; cases i <;> rfl) (by intro i; cases i <;> rfl))
  . exact And.intro v48 (And.intro (by intro i; cases i <;> rfl) (by intro i; cases i <;> rfl))
  . exact And.intro v50 (And.intro (by intro i; cases i <;> rfl) (by intro i; cases i <;> rfl))
  . exact And.intro v324 (And.intro (by intro i; cases i <;> rfl) (by intro i; cases i <;> rfl))
  . decide
-- END_PROOF:other_pairs

end Case47
end Compass

#print axioms Compass.global_obstruction
#print axioms Compass.reverse_answer
#print axioms Compass.undo_left
#print axioms Compass.Case47.single_balance
#print axioms Compass.Case47.pair_exhaustive
#print axioms Compass.Case47.survivors
#print axioms Compass.Case47.joint_answer
#print axioms Compass.Case47.other_pairs
