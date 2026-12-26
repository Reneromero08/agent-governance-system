/-
Hidden channels, shared fluctuations and a certificate of non-identifiability.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Hidden.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000

namespace Hidden

variable {X G T : Type}

def profile (raw : X -> T -> Bool) (start : T) (x : X) : T -> Bool :=
  fun t => raw x t ^^ raw x start

def realized (raw : X -> T -> Bool) (group : X -> G) :=
  exists offset : X -> Bool, exists pulse : G -> T -> Bool,
    forall x t, raw x t = (offset x ^^ pulse (group x) t)

def refines {Y : Type} (g : X -> G) (p : X -> Y) :=
  forall x y, g x = g y -> p x = p y

def mixed (g : X -> G) (role : X -> Bool) :=
  exists x y, g x = g y /\ Ne (role x) (role y)

theorem cancel : forall a b c : Bool, ((a ^^ b) ^^ (a ^^ c)) = (b ^^ c) := by
  decide +kernel

theorem normalized (raw : X -> T -> Bool) (start : T) (group : X -> G)
    (offset : X -> Bool) (pulse : G -> T -> Bool)
    (h : forall x t, raw x t = (offset x ^^ pulse (group x) t)) :
    forall x, profile raw start x = profile pulse start (group x) := by
  intro x
  funext t
  unfold profile
  rw [h, h, cancel]

-- A proposed partition admits some fixed offsets and pulses exactly
-- when it only joins handles with equal normalized histories.
theorem compatible_iff (raw : X -> T -> Bool) (start : T) (group : X -> G) :
    realized raw group <-> refines group (profile raw start) := by
-- BEGIN_PROOF:compatible_iff
  constructor
  . intro h
    apply Exists.elim h
    intro b hb
    apply Exists.elim hb
    intro p hp x y same
    rw [normalized raw start group b p hp, normalized raw start group b p hp, same]
  . intro h
    classical
    let p := fun (g : G) =>
      if e : exists x, group x = g then profile raw start e.choose else fun _ => false
    refine Exists.intro (fun x => raw x start) (Exists.intro p ?_)
    intro x t
    have eq : p (group x) = profile raw start x := by
      have e : exists y, group y = group x := Exists.intro x rfl
      dsimp [p]
      rw [dite_eq_left e]
      exact h _ x e.choose_spec
    rw [eq]
    unfold profile
    dsimp only
    cases raw x t <;> cases raw x start <;> decide
-- END_PROOF:compatible_iff

-- If no surviving profile mixes the roles, no compatible grouping can.
theorem negative (raw : X -> T -> Bool) (start : T) (group : X -> G) (role : X -> Bool)
    (fits : realized raw group) (stop : Not (mixed (profile raw start) role)) :
    Not (mixed group role) := by
-- BEGIN_PROOF:negative
  intro h
  apply Exists.elim h
  intro x hx
  apply Exists.elim hx
  intro y hy
  have eq := (compatible_iff raw start group).mp fits x y hy.1
  exact stop (Exists.intro x (Exists.intro y (And.intro eq hy.2)))
-- END_PROOF:negative

-- Reversal of only the disagreement groups gives identical ordinary
-- readings. Neither orientation is fixed by a calibration pulse because
-- each handle also has an arbitrary private offset.
theorem cannot_separate (g : X -> G) (a b : X -> Bool)
    (h : Not (mixed g (fun x => a x ^^ b x))) :
    exists flip : G -> Bool, forall x, a x = (b x ^^ flip (g x)) := by
  classical
  let different := fun k => exists y, g y = k /\ (a y ^^ b y) = true
  refine Exists.intro (fun k => decide (different k)) ?_
  intro x
  have eq : decide (different (g x)) = (a x ^^ b x) := by
    cases e : a x ^^ b x with
    | true =>
      have yes : different (g x) := Exists.intro x (And.intro rfl e)
      simp [yes]
    | false =>
      have no : Not (different (g x)) := by
        intro bad
        apply Exists.elim bad
        intro y hy
        apply h
        refine Exists.intro x (Exists.intro y (And.intro hy.1.symm ?_))
        change Ne (a x ^^ b x) (a y ^^ b y)
        rw [e, hy.2]
        decide
      simp [no]
  dsimp only
  rw [eq]
  cases a x <;> cases b x <;> decide

theorem singleton (raw : X -> T -> Bool) (start : T) (role : X -> Bool) :
    realized raw (fun x => x) /\ Not (mixed (fun x => x) role) := by
  constructor
  . apply (compatible_iff raw start _).mpr
    intro x y eq
    exact congrArg _ eq
  . intro h
    apply Exists.elim h
    intro x hx
    apply Exists.elim hx
    intro y hy
    exact hy.2 (congrArg role hy.1)

theorem matched (raw : X -> T -> Bool) (start : T) (group : X -> G)
    (offset : X -> Bool) (pulse : G -> T -> Bool)
    (h : forall x t, raw x t = (offset x ^^ pulse (group x) t))
    (distinct : Function.Injective (profile pulse start)) :
    forall x y, profile raw start x = profile raw start y <-> group x = group y := by
  intro x y
  rw [normalized raw start group offset pulse h, normalized raw start group offset pulse h]
  exact Iff.intro (fun e => distinct e) (congrArg _)

theorem correct : forall target ref query : Bool,
    ((target ^^ query) ^^ ref) = target <-> query = ref := by
  decide +kernel

end Hidden

#print axioms Hidden.cancel
#print axioms Hidden.normalized
#print axioms Hidden.compatible_iff
#print axioms Hidden.negative
#print axioms Hidden.cannot_separate
#print axioms Hidden.singleton
#print axioms Hidden.matched
#print axioms Hidden.correct
