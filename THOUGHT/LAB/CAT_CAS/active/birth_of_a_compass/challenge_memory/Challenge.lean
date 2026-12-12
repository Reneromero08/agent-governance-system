/-
A single site can contradict a stored rule under every compatible alternative.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Challenge.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000

namespace Challenge

-- Keep the earlier site on a tie.
def best (f : Nat -> Nat) (a : Nat) : List Nat -> Nat
  | [] => a
  | x :: xs => best f (if f a < f x then x else a) xs

theorem optimum (f : Nat -> Nat) (a : Nat) (xs : List Nat) :
    Membership.mem (a :: xs) (best f a xs) /\ (forall j, Membership.mem (a :: xs) j -> f j <= f (best f a xs)) := by
  induction xs generalizing a with
  | nil => simp [best]
  | cons b tail ih =>
    let c := if f a < f b then b else a
    have left : f a <= f c := by unfold c; split <;> omega
    have right : f b <= f c := by unfold c; split <;> omega
    have hc : c = a \/ c = b := by unfold c; split <;> simp
    have h := (ih c).1
    have top := (ih c).2
    have key := top c (by simp)
    rw [best]
    change Membership.mem (a :: b :: tail) (best f c tail) /\ _
    constructor
    . simp only [List.mem_cons] at h |-
      grind
    . intro j hj
      simp only [List.mem_cons] at hj
      rcases hj with h | h | h
      . subst j
        exact Nat.le_trans left key
      . subst j
        exact Nat.le_trans right key
      . exact top j (List.mem_cons_of_mem c h)

def count (rivals : List Nat) (conflict : Nat -> Nat -> Bool) (site : Nat) : Nat :=
  (rivals.filter (conflict site)).length

-- If one question separates every rival, maximizing the disagreement
-- count finds such a question. This is conditional on the supplied list.
theorem separate (rivals : List Nat) (conflict : Nat -> Nat -> Bool) (q : Nat)
    (sites : List Nat) (j : Nat) (available : Membership.mem (q :: sites) j)
    (allDiffer : forall h, Membership.mem rivals h -> conflict j h = true) :
    forall h, Membership.mem rivals h -> conflict (best (count rivals conflict) q sites) h = true := by
-- BEGIN_PROOF:separate
  have top := (optimum (count rivals conflict) q sites).2 j available
  have full : count rivals conflict j = rivals.length :=
    List.length_filter_eq_length_iff.mpr allDiffer
  rw [full] at top
  exact List.length_filter_eq_length_iff.mp (Nat.le_antisymm (List.length_filter_le _ _) top)
-- END_PROOF:separate

def predict (h x j : Nat) : Nat :=
  Nat.xor ((Nat.shiftRight x (16*(h/32)+Nat.xor j ((h/2)%16)))%2) (h%2)

-- Stream 1503, uniform purchases on the changed-shift branch at indices 86..90.
def window : List (Prod Nat (Prod Nat Nat)) :=
  [(272856893744409, 3, 1),
    (218009162074315, 1, 1),
    (198552937428116, 0, 0),
    (181750541780715, 6, 1),
    (63004725611323, 12, 0)]

def fits (h : Nat) : Bool :=
  window.all (fun p => predict h p.1 p.2.1 == p.2.2)

def candidates := (List.range 96).filter fits

theorem compatible : candidates = [0, 9, 85] := by decide

def run (n : Nat) (hit : Bool) := if hit then n+1 else 0

theorem before : (window.map (fun p => predict 2 p.1 p.2.1 == p.2.2)).foldl run 0 = 4 := by
  decide

def current (h j : Nat) := predict h 273987884950990 j
def conflict (j h : Nat) : Bool := current h j != current 2 j
def rest := (List.range 15).map (fun k => (4+k)%16)
def selected := best (count candidates conflict) 3 rest

theorem measured : selected = 8 /\ count candidates conflict 3 = 1 /\
    count candidates conflict 8 = 3 := by
  unfold selected
  rw [compatible]
  decide

-- A fifth apparent match at site 3 versus an immediate reset at site 8.
-- Rule 0 is the true replacement. Only site 3 was actually bought in this history.
theorem disproof1503 : (forall h, Membership.mem candidates h -> conflict selected h = true) /\
    run 4 (!conflict 3 0) = 5 /\ run 4 (!conflict selected 0) = 0 := by
-- BEGIN_PROOF:disproof1503
  constructor
  . apply separate candidates conflict 3 rest 8 (by decide)
    rw [compatible]
    intro h hh
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hh
    rcases hh with rfl | rfl | rfl <;> decide
  . rw [measured.1]
    decide
-- END_PROOF:disproof1503

end Challenge

#print axioms Challenge.optimum
#print axioms Challenge.separate
#print axioms Challenge.compatible
#print axioms Challenge.before
#print axioms Challenge.measured
#print axioms Challenge.disproof1503
