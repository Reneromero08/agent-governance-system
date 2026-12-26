/-
Counting discoveries in any finite sign space.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Discovery.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Discovery
abbrev Bits (n : Nat) := Fin n -> Bool
variable {n : Nat}

def plus (x v : Bits n) : Bits n := fun i => x i ^^ v i

theorem twice (x v : Bits n) : plus (plus x v) v = x := by
  funext i
  simp [plus]

structure Cube (n : Nat) where
  points : List (Bits n)
  distinct : points.Nodup
  full : forall x, List.Mem x points

theorem uniform (s : Cube n) (p : Bits n -> Bool) (v : Bits n) :
    s.points.countP (fun x => p (plus x v)) = s.points.countP p := by
  let f := fun x => plus x v
  have inv : forall x, f (f x) = x := fun x => twice x v
  have nd : (s.points.map f).Nodup := by
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp _ s.distinct
    intro x y h e
    exact h ((inv x).symm.trans ((congrArg f e).trans (inv y)))
  have perm : (s.points.map f).Perm s.points := by
    apply (List.perm_ext_iff_of_nodup nd s.distinct).mpr
    intro a
    exact Iff.intro (fun _ => s.full _) (fun _ =>
      List.mem_map.mpr (Exists.intro (f a) (And.intro (s.full _) (inv a))))
  have count := perm.countP_eq p
  rw [List.countP_map] at count
  exact count

structure Row (n : Nat) where
  lhs : Bits n -> Bool
  rhs : Bool
  linear : forall x y, lhs (plus x y) = (lhs x ^^ lhs y)

def sat (rs : List (Row n)) (x : Bits n) := rs.all (fun a => a.lhs x == a.rhs)
def ker (rs : List (Row n)) (x : Bits n) := rs.all (fun a => !a.lhs x)

-- Rank increases exactly when the next functional cuts the previous kernel.
def cuts (s : Cube n) (rs : List (Row n)) (a : Row n) :=
  s.points.any (fun v => ker rs v && a.lhs v)

def rank (s : Cube n) : List (Row n) -> Nat
  | [] => 0
  | a :: rs => if cuts s rs a then rank s rs + 1 else rank s rs

theorem cons_sat (a : Row n) (rs : List (Row n)) (x : Bits n) :
    sat (a :: rs) x = ((a.lhs x == a.rhs) && sat rs x) := by
  simp [sat]

theorem shift (rs : List (Row n)) (x v : Bits n) (hv : ker rs v = true) :
    sat rs (plus x v) = sat rs x := by
  simp [ker] at hv
  apply Bool.eq_iff_iff.mpr
  simp only [sat, List.all_eq_true, beq_iff_eq]
  constructor
  . intro h a ha
    simpa [a.linear, hv a ha] using h a ha
  . intro h a ha
    simp [a.linear, hv a ha, h a ha]

theorem difference (rs : List (Row n)) (x y : Bits n)
    (hx : sat rs x = true) (hy : sat rs y = true) : ker rs (plus x y) = true := by
  simp [sat] at hx hy
  simp [ker]
  intro a ha
  simp [a.linear, hx a ha, hy a ha]

theorem half (s : Cube n) (rs : List (Row n)) (a : Row n)
    (hc : cuts s rs a = true) :
    2 * s.points.countP (sat (a :: rs)) = s.points.countP (sat rs) := by
  simp only [cuts, List.any_eq_true, Bool.and_eq_true] at hc
  cases hc with | intro v h =>
  have hv := h.right.left
  have flip := h.right.right
  let p := sat (a :: rs)
  have split (xs : List (Bits n)) :
      xs.countP p + xs.countP (fun x => p (plus x v)) = xs.countP (sat rs) := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.countP_cons]
      have unit : (if p x then 1 else 0) + (if p (plus x v) then 1 else 0) =
                    (if sat rs x then 1 else 0) := by
        simp only [p, cons_sat, shift rs x v hv, a.linear, flip]
        cases sat rs x <;> cases a.lhs x <;> cases a.rhs <;> decide
      omega
  have h := split s.points
  rw [uniform s p v, <- Nat.two_mul] at h
  exact h

theorem redundant (s : Cube n) (rs : List (Row n)) (a : Row n) (w : Bits n)
    (hw : sat (a :: rs) w = true) (hc : Not (cuts s rs a = true)) :
    s.points.countP (sat (a :: rs)) = s.points.countP (sat rs) := by
  simp only [cons_sat, Bool.and_eq_true, beq_iff_eq] at hw
  apply List.countP_congr
  intro x _
  simp only [cons_sat, Bool.and_eq_true, beq_iff_eq]
  refine Iff.intro And.right (fun hx => And.intro ?_ hx)
  apply Decidable.byContradiction
  intro ne
  apply hc
  apply List.any_eq_true.mpr
  refine Exists.intro (plus x w) (And.intro (s.full _) ?_)
  rw [Bool.and_eq_true, a.linear, hw.left]
  refine And.intro (difference rs x w hx hw.right) ?_
  revert ne
  cases a.lhs x <;> cases a.rhs <;> decide

theorem consistent (s : Cube n) (rs : List (Row n)) (w : Bits n)
    (hw : sat rs w = true) : 2 ^ rank s rs * s.points.countP (sat rs) = s.points.length := by
  induction rs with
  | nil =>
    simp only [rank, Nat.pow_zero, Nat.one_mul]
    exact List.countP_eq_length.mpr (fun _ _ => rfl)
  | cons a rs ih =>
    have tail := (Bool.and_eq_true_iff.mp ((cons_sat a rs w).symm.trans hw)).right
    rw [rank]
    split
    next hc => rw [Nat.pow_succ, Nat.mul_assoc, half s rs a hc, ih tail]
    next hc => rw [redundant s rs a w hw hc, ih tail]

-- A signed permutation carries both directions of its unsigned wiring.
structure Frame (n : Nat) where
  port : Fin n -> Fin n
  undo : Fin n -> Fin n
  left : forall i, undo (port i) = i
  right : forall i, port (undo i) = i
  neg : Bits n

def act (m : Frame n) (x : Bits n) : Bits n := fun i => x (m.port i) ^^ m.neg i

def mul (a b : Frame n) : Frame n where
  port i := b.port (a.port i)
  undo i := a.undo (b.undo i)
  left i := by simp [b.left, a.left]
  right i := by simp [a.right, b.right]
  neg i := b.neg (a.port i) ^^ a.neg i

def back (a : Frame n) : Frame n where
  port := a.undo
  undo := a.port
  left := a.right
  right := a.left
  neg i := a.neg (a.undo i)

theorem compose (a b : Frame n) (x : Bits n) :
    act (mul a b) x = act a (act b x) := by
  funext i
  simp only [act, mul, Bool.xor_assoc]

theorem cancel (a : Frame n) (x : Bits n) : act (back a) (act a x) = x := by
  funext i
  simp [act, back, a.right]

theorem restore (a : Frame n) (x : Bits n) : act a (act (back a) x) = x := by
  funext i
  simp [act, back, a.left]

variable {T : Type}
def fits (a b : T -> Frame n) (m : Frame n) :=
  forall t x, act (a t) (act m x) = act m (act (b t) x)

theorem fiber (a b : T -> Frame n) (m k : Frame n) (hm : fits a b m) :
    fits a b k <-> fits a a (mul k (back m)) := by
  constructor
  . intro hk t y
    have hb : act (b t) (act (back m) y) = act (back m) (act (a t) y) := by
      rw [<- cancel m (act (b t) (act (back m) y)), <- hm t, restore]
    rw [compose, compose, hk, hb]
  . intro hh t x
    have e := hh t (act m x)
    rwa [compose, compose, hm, cancel, cancel] at e

def parity (i j : Fin n) (x : Bits n) := x i ^^ x j

private theorem interchange (a b c d : Bool) :
    ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d)) := by
  revert a b c d
  decide

def constraint (i j : Fin n) (h : Frame n) : Row n where
  lhs x := parity i j x ^^ parity (h.port i) (h.port j) x
  rhs := parity i j h.neg
  linear x y := by
    simp only [parity, plus]
    rw [interchange (x i), interchange (x (h.port i)), interchange]

def agree (i j : Fin n) (hs : List (Frame n)) (y : Bits n) :=
  hs.all (fun h => parity i j y == parity i j (act h y))

private theorem xor_test (u v p q r s : Bool) :
    ((u ^^ v ^^ (p ^^ q)) == (r ^^ s)) = ((u ^^ v) == (p ^^ r ^^ (q ^^ s))) := by
  revert u v p q r s
  decide

theorem reduction (i j : Fin n) (hs : List (Frame n)) :
    sat (hs.map (constraint i j)) = agree i j hs := by
  funext y
  simp only [sat, List.all_map, Function.comp_def, constraint, agree, parity, act, xor_test]

-- The only interface assumption is complete enumeration of the symmetries.
-- Each compatible translation then has exactly the same answer iff agree is true.
theorem license (a b : T -> Frame n) (m : Frame n) (hm : fits a b m)
    (hs : List (Frame n)) (cover : forall h, Membership.mem hs h <-> fits a a h)
    (i j : Fin n) (x : Bits n) :
    agree i j hs (act m x) = true <->
    forall k, fits a b k -> parity i j (act m x) = parity i j (act k x) := by
  simp only [agree, List.all_eq_true, beq_iff_eq]
  constructor
  . intro all k hk
    have h := all _ ((cover _).mpr ((fiber a b m k hm).mp hk))
    rwa [compose, cancel] at h
  . intro all h hh
    have comm := (cover h).mp hh
    have hk : fits a b (mul h m) := by
      intro t z
      rw [compose, compose, comm, hm]
    simpa only [compose] using all _ hk

-- For fixed x and any underlying wiring, varying all signs makes m x uniform.
-- Repeating for any nonempty list of wirings includes the full uniform prior.
def draws (s : Cube n) (ws : List (Frame n)) : List (Frame n) :=
  ws.flatMap fun w => s.points.map fun v => {w with neg := v}

theorem sample (s : Cube n) (ws : List (Frame n)) (x : Bits n) (p : Bits n -> Bool) :
    (draws s ws).countP (fun m => p (act m x)) = ws.length * s.points.countP p := by
  induction ws with
  | nil => simp [draws]
  | cons w ws ih =>
    have step (v : Bits n) : act {w with neg := v} x = plus v (fun i => x (w.port i)) := by
      funext i
      exact Bool.xor_comm _ _
    simp only [draws, List.flatMap_cons, List.countP_append, List.countP_map,
               Function.comp_def, step, uniform, List.length_cons, Nat.succ_mul] at *
    rw [ih, Nat.add_comm]

theorem law (s : Cube n) (ws : List (Frame n)) (x : Bits n)
    (hs : List (Frame n)) (i j : Fin n) :
    let rs := hs.map (constraint i j)
    let hits := (draws s ws).countP (fun m => agree i j hs (act m x))
    (s.points.any (sat rs) = false -> hits = 0) /\
    (s.points.any (sat rs) = true -> 2 ^ rank s rs * hits = ws.length * s.points.length) := by
  dsimp only
  rw [<- reduction, sample]
  constructor
  . intro h
    have none : s.points.countP (sat (hs.map (constraint i j))) = 0 := by
      apply List.countP_eq_zero.mpr
      intro y hy hy'
      have e := List.any_eq_true.mpr (Exists.intro y (And.intro hy hy'))
      simp [h] at e
    rw [none, Nat.mul_zero]
  . intro h
    cases List.any_eq_true.mp h with | intro w hw =>
    rw [Nat.mul_left_comm, consistent s _ w hw.right]

-- Why the second instrument succeeds on a cycle and can only overestimate
-- on other single-button worlds. The lag list need not have a fixed size.
def unitFrame (n : Nat) : Frame n where
  port i := i
  undo i := i
  left _ := rfl
  right _ := rfl
  neg _ := false

def power (a : Frame n) : Nat -> Frame n
  | 0 => unitFrame n
  | t+1 => mul a (power a t)

def comm (a h : Frame n) :=
  forall y, act h (act a y) = act a (act h y)

theorem through (a h : Frame n) (c : comm a h) (t : Nat) (y : Bits n) :
    act h (act (power a t) y) = act (power a t) (act h y) := by
  induction t with
  | zero =>
    have e (x : Bits n) : act (unitFrame n) x = x := by
      funext i
      simp [unitFrame, act]
    rw [power, e, e]
  | succ t ih => rw [power, compose, c, ih, compose]

theorem generated (a : Frame n) (t : Nat) : comm a (power a t) :=
  fun y => (through a a (fun _ => rfl) t y).symm

theorem subsample (a : Frame n) (hs : List (Frame n))
    (cover : forall h, Membership.mem hs h <-> comm a h)
    (ts : List Nat) (i j : Fin n) (y : Bits n) :
    agree i j hs y = true -> agree i j (ts.map (power a)) y = true := by
  simp only [agree, List.all_map, Function.comp_def, List.all_eq_true, beq_iff_eq]
  exact fun hall t _ => hall _ ((cover _).mpr (generated a t))

theorem upper_bound (a : Frame n) (hs : List (Frame n))
    (cover : forall h, Membership.mem hs h <-> comm a h)
    (ts : List Nat) (i j : Fin n) (ys : List (Bits n)) :
    ys.countP (agree i j hs) <= ys.countP (agree i j (ts.map (power a))) :=
  List.countP_mono_left (fun y _ => subsample a hs cover ts i j y)

private theorem cancel_common (x y c : Bool) :
    ((x ^^ c) ^^ (y ^^ c)) = (x ^^ y) := by
  revert x y c
  decide

-- If two commuting transformations read the same input port at i, their
-- output signs differ by a fixed bit along the whole component of i.
theorem along (a h k : Frame n) (ch : comm a h) (ck : comm a k)
    (i j : Fin n) (same : h.port i = k.port i)
    (t : Nat) (path : (power a t).port i = j) (y : Bits n) :
    parity i j (act h y) = parity i j (act k y) := by
  have offset (z : Bits n) : (act h z i ^^ act k z i) = (h.neg i ^^ k.neg i) := by
    simp only [act, same]
    rw [interchange, Bool.xor_self, Bool.false_xor]
  have e := (offset (act (power a t) y)).trans (offset y).symm
  rw [through a h ch, through a k ck] at e
  have read (x : Bits n) : act (power a t) x i = (x j ^^ (power a t).neg i) := by
    simp only [act, path]
  rw [read, read, cancel_common] at e
  have flip (p q r s : Bool) : (q ^^ s) = (p ^^ r) -> (p ^^ q) = (r ^^ s) := by
    revert p q r s
    decide
  exact flip _ _ _ _ e

theorem cycle_exact (a : Frame n) (hs : List (Frame n))
    (cover : forall h, Membership.mem hs h <-> comm a h)
    (ts : List Nat) (i j : Fin n)
    (reach : forall u, exists t, Membership.mem ts t /\ (power a t).port i = u)
    (y : Bits n) : agree i j hs y = agree i j (ts.map (power a)) y := by
  apply Bool.eq_iff_iff.mpr
  refine Iff.intro (subsample a hs cover ts i j y) ?_
  simp only [agree, List.all_map, Function.comp_def, List.all_eq_true, beq_iff_eq]
  intro obs h hh
  cases reach (h.port i) with | intro t ht =>
  cases reach j with | intro r hr =>
  have same := along a h (power a t) ((cover _).mp hh) (generated a t)
    i j ht.right.symm r hr.right y
  exact (obs t ht.left).trans same.symm

-- An invariant two-coloring supplies a counterexample in every state if
-- the requested ports have different colors. A whole cycle can be reversed.
def flipBlock (color : Bits n) : Frame n := {unitFrame n with neg := color}

theorem split_zero (a : Frame n) (hs : List (Frame n))
    (cover : forall h, Membership.mem hs h <-> comm a h)
    (i j : Fin n) (color : Bits n)
    (stable : forall k, color (a.port k) = color k) (apart : color i != color j)
    (y : Bits n) : agree i j hs y = false := by
  have c : comm a (flipBlock color) := by
    intro z
    funext k
    simp only [act, flipBlock, unitFrame, stable, Bool.xor_assoc]
    rw [Bool.xor_comm (a.neg k)]
  apply Bool.eq_false_iff.mpr
  intro h
  simp only [agree, List.all_eq_true, beq_iff_eq] at h
  have e := h _ ((cover _).mpr c)
  simp only [parity, act, flipBlock, unitFrame] at e
  have conflict (p q r s : Bool) : (r != s) ->
      (p ^^ q) = ((p ^^ r) ^^ (q ^^ s)) -> False := by
    revert p q r s
    decide
  exact conflict _ _ _ _ apart e

end Discovery

#print axioms Discovery.fiber
#print axioms Discovery.license
#print axioms Discovery.reduction
#print axioms Discovery.law
#print axioms Discovery.upper_bound
#print axioms Discovery.cycle_exact
#print axioms Discovery.split_zero
