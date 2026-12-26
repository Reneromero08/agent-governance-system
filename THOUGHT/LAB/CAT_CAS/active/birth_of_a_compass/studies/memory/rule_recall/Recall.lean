/-
A dormant rule can match five readings while the readings still admit other rules.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Recall.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 3000000
set_option maxRecDepth 8000

namespace Recall

def count (n : Nat) (hit : Bool) : Nat := if hit then n+1 else 0

theorem five_hits (n : Nat) :
    5 <= [true, true, true, true, true].foldl count n := by
-- BEGIN_PROOF:five_hits
  simp [count]
-- END_PROOF:five_hits

theorem cleared (n : Nat) : count n false = 0 := by rfl

theorem fewer (xs : List Bool) (h : xs.length < 5) : xs.foldl count 0 < 5 := by
  have upper : forall (ys : List Bool) (n : Nat), ys.foldl count n <= n+ys.length := by
    intro ys
    induction ys with
    | nil => intro n; simp
    | cons x ys ih =>
      intro n
      simp only [List.foldl_cons, List.length_cons]
      have h1 := ih (count n x)
      have h2 : count n x <= n+1 := by cases x <;> simp [count]
      omega
  have ok := upper xs 0
  omega

-- Sampled panel, purchased site and observed bit. All indices are zero-based.
def checks : List (Prod Nat (Prod Nat Nat)) :=
  [(226814088685907, 10, 0),
    (189218448246195, 0, 1),
    (248150970938519, 1, 1),
    (136067228387958, 5, 0),
    (21674924585175, 6, 1)]

def predict (h x j : Nat) : Nat :=
  Nat.xor ((Nat.shiftRight x (16*(h/32)+Nat.xor j ((h/2)%16)))%2) (h%2)

def fits (h : Nat) : Bool :=
  checks.all (fun p => predict h p.1 p.2.1 == p.2.2)

-- Full enumeration of the supplied signed family on stream 1303, indices 63..67.
theorem compatible1303 : (List.range 96).filter fits = [29, 42, 94] := by
-- BEGIN_PROOF:compatible1303
  decide
-- END_PROOF:compatible1303

-- The sixth public panel is new. The vector is the evaluator's complete face,
-- read from site 0 to 15, prior to accepting its paid answer.
def nextFace (h : Nat) : List Nat :=
  (List.range 16).map (predict h 167596981874256)

theorem forecast1303 :
    nextFace 42 = [0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1] /\
    Not (nextFace 29 = nextFace 42) /\ Not (nextFace 94 = nextFace 42) := by
  decide

def distance (h : Nat) : Nat :=
  (((nextFace h).zip (nextFace 42)).filter (fun p => p.1 != p.2)).length

theorem disagreement1303 : distance 29 = 8 /\ distance 94 = 8 := by decide

theorem use1303 :
    (checks.map (fun p => predict 42 p.1 p.2.1 == p.2.2)).foldl count 0 = 5 := by
  decide

theorem no_single_id (choose : List (Prod Nat (Prod Nat Nat)) -> Nat) :
    Not (forall h : Nat, h < 96 -> fits h = true -> choose checks = h) := by
  intro unique
  have p := unique 29 (by decide) (by decide)
  have q := unique 42 (by decide) (by decide)
  omega

theorem same_observations {S X Y : Type} (step : S -> X -> S) (init : S)
    (report : S -> Y) (xs ys : List X) (h : xs = ys) :
    report (xs.foldl step init) = report (ys.foldl step init) := by
  rw [h]

-- For a location on which the two hidden faces disagree, each deterministic
-- observer seeing the same history must use the same probability p/d.
theorem alias_bound (p d : Int) :
    2*(p*p+(d-p)*(d-p)) = d*d+(2*p-d)*(2*p-d) := by
  grind

-- Sum the bound over all disagreeing locations without assuming independence.
theorem alias_floor (ps : List Int) (d : Int) :
    (ps.length : Int)*d*d <= 2*(ps.map (fun p => p*p+(d-p)*(d-p))).sum := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    simp only [List.length_cons, List.map_cons, List.sum_cons, Int.natCast_add, Int.natCast_one]
    have id := alias_bound p d
    have sq : 0 <= (2*p-d)*(2*p-d) := by
      by_cases h : 0 <= 2*p-d
      { exact Int.mul_nonneg h h }
      { have hn : 0 <= -(2*p-d) := by omega
        have hn2 := Int.mul_nonneg hn hn
        grind }
    grind

end Recall

#print axioms Recall.five_hits
#print axioms Recall.cleared
#print axioms Recall.fewer
#print axioms Recall.compatible1303
#print axioms Recall.forecast1303
#print axioms Recall.no_single_id
#print axioms Recall.same_observations
#print axioms Recall.alias_bound
#print axioms Recall.disagreement1303
#print axioms Recall.use1303
#print axioms Recall.alias_floor
