/- Future compatibility, independent column faults and a three-strip obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace Future
open Std Lean.Grind
set_option maxHeartbeats 1500000

variable {X Q : Type}

-- All pointwise constraints refer to the same underlying state.
def permits (obs : Q -> X -> Prop) (h : Q -> Prop) (x : X) : Prop :=
  ∀ q, h q -> obs q x

def possible (obs : Q -> X -> Prop) (h : Q -> Prop) (q : Q) : Prop :=
  ∃ x, permits obs h x ∧ obs q x

-- Every failed constraint has some possible answer at the offending state
-- that no state satisfying that constraint can produce.
def separating (obs : Q -> X -> Prop) : Prop :=
  ∀ q x, ¬ obs q x -> ∃ r, obs r x ∧ ∀ y, obs q y -> ¬ obs r y

theorem recover (obs : Q -> X -> Prop) (h k : Q -> Prop)
    (sep : separating obs)
    (inc : ∀ r, possible obs h r -> possible obs k r)
    (x : X) (ok : permits obs h x) : permits obs k x := by
-- BEGIN_PROOF:recover
  intro q hk
  by_cases b : obs q x
  · exact b
  · obtain ⟨r,hr,no⟩ := sep q x b
    obtain ⟨y,hy,yes⟩ := inc r ⟨x,ok,hr⟩
    exact False.elim (no y (hy q hk) yes)
-- END_PROOF:recover

theorem continuation (obs : Q -> X -> Prop) (h k : Q -> Prop)
    (sep : separating obs)
    (inc : ∀ r, possible obs h r -> possible obs k r)
    (suffix : X -> Prop) (a : ∃ x, permits obs h x ∧ suffix x) :
    ∃ x, permits obs k x ∧ suffix x := by
-- BEGIN_PROOF:continuation
  obtain ⟨x,hx,hs⟩ := a
  exact ⟨x,recover obs h k sep inc x hx,hs⟩
-- END_PROOF:continuation

-- On the two possible causes an observer sees the same displayed list.
theorem noDecoder {A : Type} (x y : A) (h : x = y) (f : A -> Bool) :
    ¬ (f x = true ∧ f y = false) := by
-- BEGIN_PROOF:noDecoder
  subst y
  simp
-- END_PROOF:noDecoder

variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

def admits (x z e : R) : Prop := x-e <= z ∧ z <= x+e

theorem endpoints (h : Q -> R) (i j : Q) (x e : R)
    (bounds : ∀ r, h i <= h r ∧ h r <= h j) :
    (∀ r, admits x (h r) e) ↔ x-e <= h i ∧ h j <= x+e := by
-- BEGIN_PROOF:endpoints
  constructor
  · intro ok
    exact ⟨(ok i).1,(ok j).2⟩
  · intro ok r
    have hr := bounds r
    unfold admits
    grind
-- END_PROOF:endpoints

theorem uncross (x y a b e : R) (xy : x <= y) (ab : a <= b)
    (first : admits x b e) (second : admits y a e) :
    admits x a e ∧ admits y b e := by
-- BEGIN_PROOF:uncross
  unfold admits at *
  grind
-- END_PROOF:uncross

theorem extremal (x y z e : R) (ok : admits y z e) (he : 0 <= e) :
    (z < x-e -> admits x (x+e) e ∧ ¬ admits y (x+e) e) ∧
    (x+e < z -> admits x (x-e) e ∧ ¬ admits y (x-e) e) := by
-- BEGIN_PROOF:extremal
  unfold admits at *
  grind
-- END_PROOF:extremal

theorem outward (l u a b x : R) (v : l <= x ∧ x <= u)
    (h : a <= l ∧ u <= b) : a <= x ∧ x <= b := by
-- BEGIN_PROOF:outward
  grind
-- END_PROOF:outward

theorem tag (a b x e : R) (u : admits x a e) (v : admits x b e) :
    a-b <= 2*e ∧ b-a <= 2*e := by
-- BEGIN_PROOF:tag
  unfold admits at *
  grind
-- END_PROOF:tag

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
theorem cycle (u v : R) :
    ([(u,v),(0,-v),(-u,0)] : List (R × R)) =
    ([(u,0),(0,v),(-u,-v)] : List (R × R)).reverse.map (fun w => (-w.1,-w.2)) := by
-- BEGIN_PROOF:cycle
  change [(u,v),(0,-v),(-u,0)] = [(- -u,- -v),(-0,-v),(-u,-0)]
  simp only [List.cons.injEq, Prod.mk.injEq]
  grind
-- END_PROOF:cycle

-- Three lower/upper inequalities from the sole reversed match, row zero.
-- X in unscaled units. Y is 10^12 times the second contrast.
theorem impossible (x y : R)
    (a : -58662522924 <= y - 864501850484*x)
    (b : y + 1100263886242*x <= 56562518074)
    (c : y - 17666335250709*x <= -1063060648366) : False := by
-- BEGIN_PROOF:impossible
  grind
-- END_PROOF:impossible

-- Integer milliticks for explicit pair witnesses.
def box (x y : Int) : Prop :=
  57832448918 <= x*1000000000 ∧ x*1000000000 <= 79980232240 ∧
  -62928871692 <= y*1000000000 ∧ y*1000000000 <= 63071128308
def s1 (x y : Int) : Prop :=
  -58662522924000 <= y*1000000000000-864501850484*x ∧
  y*1000000000000-864501850484*x <= 173969098104000
def s2 (x y : Int) : Prop :=
  -218119712154000 <= y*1000000000000+1100263886242*x ∧
  y*1000000000000+1100263886242*x <= 56562518074000
def s6 (x y : Int) : Prop :=
  -1386912214904000 <= y*1000000000000-17666335250709*x ∧
  y*1000000000000-17666335250709*x <= -1063060648366000

theorem pairs :
    (box 58 (-8) ∧ s1 58 (-8) ∧ s2 58 (-8)) ∧
    (box 70 10 ∧ s1 70 10 ∧ s6 70 10) ∧
    (box 60 (-50) ∧ s2 60 (-50) ∧ s6 60 (-50)) := by
-- BEGIN_PROOF:pairs
  unfold box s1 s2 s6
  decide
-- END_PROOF:pairs

end Future

#print axioms Future.recover
#print axioms Future.continuation
#print axioms Future.noDecoder
#print axioms Future.endpoints
#print axioms Future.uncross
#print axioms Future.extremal
#print axioms Future.outward
#print axioms Future.tag
#print axioms Future.cycle
#print axioms Future.impossible
#print axioms Future.pairs
