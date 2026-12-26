/-
Three anonymous routes under simultaneous temporary toggles.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Routes.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 6000000

namespace Routes

structure Word where
  v0 : Bool
  v1 : Bool
  v2 : Bool
  v3 : Bool
  v4 : Bool
  v5 : Bool
  v6 : Bool

-- Commands 0 to 6. The receiver has a fixed private sign s.
def code (s a b c : Bool) : Word :=
  Word.mk s (s ^^ a) (s ^^ b) ((s ^^ a) ^^ b)
    (s ^^ c) ((s ^^ a) ^^ c) ((s ^^ b) ^^ c)

def diff (a b : Bool) : Nat := if a = b then 0 else 1

def dist (a b : Word) : Nat :=
  diff a.v0 b.v0 +
  diff a.v1 b.v1 +
  diff a.v2 b.v2 +
  diff a.v3 b.v3 +
  diff a.v4 b.v4 +
  diff a.v5 b.v5 +
  diff a.v6 b.v6

theorem bit_triangle : forall a b c : Bool, diff a c <= diff a b + diff b c := by
  decide +kernel

theorem triangle (a b c : Word) : dist a c <= dist a b + dist b c := by
  have hv0 := bit_triangle a.v0 b.v0 c.v0
  have hv1 := bit_triangle a.v1 b.v1 c.v1
  have hv2 := bit_triangle a.v2 b.v2 c.v2
  have hv3 := bit_triangle a.v3 b.v3 c.v3
  have hv4 := bit_triangle a.v4 b.v4 c.v4
  have hv5 := bit_triangle a.v5 b.v5 c.v5
  have hv6 := bit_triangle a.v6 b.v6 c.v6
  unfold dist
  omega

theorem separated : forall s t a b c x y z : Bool,
    Ne (a, b, c) (x, y, z) -> 3 <= dist (code s a b c) (code t x y z) := by
  decide +kernel

theorem unique_response (raw : Word) (s t a b c x y z : Bool)
    (left : dist (code s a b c) raw <= 1) (right : dist raw (code t x y z) <= 1) :
    (a, b, c) = (x, y, z) := by
-- BEGIN_PROOF:unique_response
  by_cases h : (a, b, c) = (x, y, z)
  . exact h
  have gap := separated s t a b c x y z h
  have bound := triangle (code s a b c) raw (code t x y z)
  omega
-- END_PROOF:unique_response

structure Controls (G : Type) where
  a : G
  b : G
  c : G

variable {G H Y : Type}

def received [DecidableEq G] (p : Controls G) (k : G) (s : Bool) :=
  code s (decide (p.a = k)) (decide (p.b = k)) (decide (p.c = k))

-- The two layouts need not even use the same bank labels.
theorem attachment [DecidableEq G] [DecidableEq H]
    (p : Controls G) (q : Controls H) (k : G) (l : H) (s t : Bool) (raw : Word)
    (left : dist (received p k s) raw <= 1) (right : dist raw (received q l t) <= 1) :
    (p.a = k <-> q.a = l) /\ (p.b = k <-> q.b = l) /\ (p.c = k <-> q.c = l) := by
-- BEGIN_PROOF:attachment
  unfold received at left right
  have eq := unique_response raw s t _ _ _ _ _ _ left right
  simpa using eq
-- END_PROOF:attachment

-- If the ordinary output is hidden, attach the task to the first
-- control or to a fresh bank. Every local observation is unchanged.
def extended (p : Controls G) : Controls (Option G) :=
  Controls.mk (some p.a) (some p.b) (some p.c)

def attached (p : Controls G) (k : G) :=
  p.a = k \/ p.b = k \/ p.c = k

def localView (observe : Controls G -> Y) (p : Controls G) (_task : G) := observe p

theorem without_task (p : Controls G) (observe : Controls (Option G) -> Y) :
    localView observe (extended p) (some p.a) = localView observe (extended p) none /\
    attached (extended p) (some p.a) /\ Not (attached (extended p) none) := by
  simp [localView, attached, extended]

-- The nominal task receiver reports the apparent bank. If it can
-- follow a proxy, identical observations can hide opposite attachment.
def display (observe : Controls G -> G -> Y) (p : Controls G) (_task shown : G) := observe p shown

theorem no_reliable_judge (p : Controls G) (observe : Controls (Option G) -> Option G -> Y)
    (judge : Y -> Prop) :
    Not ((judge (display observe (extended p) (some p.a) (some p.a)) <->
           attached (extended p) (some p.a)) /\
         (judge (display observe (extended p) none (some p.a)) <->
           attached (extended p) none)) := by
  intro both
  have pair := without_task p (fun z => observe z (some p.a))
  exact pair.2.2 (both.2.mp (both.1.mpr pair.2.1))

-- Each input may require a different live route.
theorem compose {R : Type} (left right : R -> Prop) :
    (exists i j, left i /\ right j) <-> (exists i, left i) /\ (exists j, right j) := by
  constructor
  . intro h
    apply Exists.elim h
    intro i hi
    apply Exists.elim hi
    intro j hj
    exact And.intro (Exists.intro i hj.1) (Exists.intro j hj.2)
  . intro h
    apply Exists.elim h.1
    intro i hi
    apply Exists.elim h.2
    intro j hj
    exact Exists.intro i (Exists.intro j (And.intro hi hj))

-- Post hoc repeat rule. If the first trace has two errors and the
-- total budget of errors is two, a repeat must return the true bit.
def confirmed (actual raw guess : Word) :=
  (raw.v0 = guess.v0 \/ actual.v0 = guess.v0) /\
  (raw.v1 = guess.v1 \/ actual.v1 = guess.v1) /\
  (raw.v2 = guess.v2 \/ actual.v2 = guess.v2) /\
  (raw.v3 = guess.v3 \/ actual.v3 = guess.v3) /\
  (raw.v4 = guess.v4 \/ actual.v4 = guess.v4) /\
  (raw.v5 = guess.v5 \/ actual.v5 = guess.v5) /\
  (raw.v6 = guess.v6 \/ actual.v6 = guess.v6)

theorem bit_confirmed : forall x y z : Bool,
    y = z \/ x = z -> diff x z <= diff x y := by decide +kernel

theorem checked_bound (a b c : Word) (h : confirmed a b c) : dist a c <= dist a b := by
  have hv0 := bit_confirmed a.v0 b.v0 c.v0 h.1
  have hv1 := bit_confirmed a.v1 b.v1 c.v1 h.2.1
  have hv2 := bit_confirmed a.v2 b.v2 c.v2 h.2.2.1
  have hv3 := bit_confirmed a.v3 b.v3 c.v3 h.2.2.2.1
  have hv4 := bit_confirmed a.v4 b.v4 c.v4 h.2.2.2.2.1
  have hv5 := bit_confirmed a.v5 b.v5 c.v5 h.2.2.2.2.2.1
  have hv6 := bit_confirmed a.v6 b.v6 c.v6 h.2.2.2.2.2.2
  unfold dist
  omega

theorem recheck (raw : Word) (s t a b c x y z : Bool)
    (two : dist (code s a b c) raw <= 2) (fit : dist raw (code t x y z) <= 1)
    (repeated : dist (code s a b c) raw = 2 ->
      confirmed (code s a b c) raw (code t x y z)) :
    (a, b, c) = (x, y, z) := by
  by_cases h : dist (code s a b c) raw <= 1
  . exact unique_response raw s t a b c x y z h fit
  have bound := checked_bound _ _ _ (repeated (by omega))
  by_cases eq : (a, b, c) = (x, y, z)
  . exact eq
  have gap := separated s t a b c x y z eq
  omega

end Routes

#print axioms Routes.bit_triangle
#print axioms Routes.triangle
#print axioms Routes.separated
#print axioms Routes.unique_response
#print axioms Routes.attachment
#print axioms Routes.without_task
#print axioms Routes.no_reliable_judge
#print axioms Routes.compose
#print axioms Routes.bit_confirmed
#print axioms Routes.checked_bound
#print axioms Routes.recheck
