/-
When a single answer can activate a stored rule.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Timing.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000

namespace Timing

def step (r : Nat) (hit : Bool) : Nat := if hit then r+1 else 0

-- For any positive threshold, the only inactive state where a hit can
-- activate the archive on the following panel is one below the threshold.
theorem boundary (r threshold : Nat) (positive : 0 < threshold) :
    (r < threshold /\ threshold <= step r true /\ step r false < threshold) <->
    r+1 = threshold := by
  simp [step]
  omega

theorem pivotal (r : Nat) :
    (r < 5 /\ 5 <= step r true /\ step r false < 5) <-> r = 4 := by
-- BEGIN_PROOF:pivotal
  rw [boundary r 5 (by decide)]
  omega
-- END_PROOF:pivotal

theorem release_after_miss (r t : Nat) (positive : 0 < t) :
    step r false < t := by
  exact positive

-- A policy waiting until activation cannot change the impending fifth hit.
def ask (t r split test : Nat) := if r >= t then test else split

theorem before_activation (u v : Nat) :
    ask 4 4 u v = v /\ ask 5 4 u v = u /\ ask 3 3 u v = v /\ ask 4 3 u v = u := by
  simp [ask]

def predict (h x j : Nat) : Nat :=
  Nat.xor ((Nat.shiftRight x (16*(h/32)+Nat.xor j ((h/2)%16)))%2) (h%2)

-- Stream 1710. Both readers paid for the same sites and saw the same
-- answers through panel 79. These are the last five of those purchases.
def previous : List (Prod Nat (Prod Nat Nat)) :=
  [(220165542478695, 14, 0),
    (190429011412889, 15, 1),
    (33204488324159, 10, 0),
    (16957328011900, 6, 1),
    (176726488553690, 14, 0)]

def hits (h : Nat) := previous.map (fun p => predict h p.1 p.2.1 == p.2.2)
def candidates := (List.range 96).filter (fun h => (hits h).all id)

theorem history1710 : candidates = [51, 53, 67, 72] /\
    hits 74 = [false, true, true, true, true] := by decide

theorem streak1710 (start : Nat) : (hits 74).foldl step start = 4 := by
  rw [history1710.2]
  rfl

def bit (h j : Nat) := predict h 150588838560236 j
def count (rules : List Nat) (j : Nat) :=
  (rules.filter (fun h => bit h j != bit 74 j)).length

def choose (f : Nat -> Nat) :=
  ((List.range 16).map (fun k => (11+k)%16)).foldl
    (fun a j => if f a < f j then j else a) 11

def splitSite := choose (fun j => min (count candidates j) (candidates.length-count candidates j))
def testSite := choose (count candidates)

theorem questions1710 : splitSite = 12 /\ testSite = 5 /\
    count candidates 12 = 2 /\ count candidates 5 = 4 := by
  unfold splitSite testSite
  rw [history1710.1]
  decide

def after (j : Nat) := step 4 (bit 72 j == bit 74 j)

theorem fork1710 : bit 72 splitSite = 0 /\ bit 72 testSite = 0 /\
    after splitSite = 5 /\ after testSite = 0 := by
-- BEGIN_PROOF:fork1710
  rw [questions1710.1, questions1710.2.1]
  decide
-- END_PROOF:fork1710

theorem next_panel :
    ((List.range 16).filter (fun j =>
        predict 74 201385751073372 j != predict 72 201385751073372 j)).length = 8 := by
  decide

end Timing

#print axioms Timing.boundary
#print axioms Timing.pivotal
#print axioms Timing.release_after_miss
#print axioms Timing.before_activation
#print axioms Timing.history1710
#print axioms Timing.streak1710
#print axioms Timing.questions1710
#print axioms Timing.fork1710
#print axioms Timing.next_panel
