/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
-/
import Std
set_option autoImplicit false
namespace Ticks

-- The proposed four-neighbor set overlaps the true one on r
-- ordered pairs out of 48. The complement has d = 48 - r.
theorem neighborMiss (r d : Nat) (n : r + d = 48) :
    4 * 12 = r + d := by omega

theorem hitHigh (r d : Nat) (n : r + d = 48) :
    15*r + d = 48 + 14*r := by omega

theorem hitLow (r d : Nat) (n : r + d = 48) :
    r + 9*d + 8*r = 432 := by omega

theorem price (h l : Nat) (n : h + l = 88) :
    4*(15*h + l) + 7*(h + 9*l) = 88*67 := by omega

-- Every prefix is assigned three masses with a common scale.
-- The true null and predictive alternative each conserve mass.
-- The composite upper bound need not conserve mass.
structure Mass where
  truth : Nat
  cap : Nat
  alt : Nat

inductive Trial where
  | leaf : Mass → Trial
  | node : Mass → Trial → Trial → Trial

def here : Trial → Mass
  | .leaf m => m
  | .node m _ _ => m

def valid : Trial → Prop
  | .leaf m => m.truth ≤ m.cap
  | .node m a b =>
    m.truth ≤ m.cap ∧ (here a).alt + (here b).alt ≤ m.alt ∧
    (here a).truth + (here b).truth = m.truth ∧ valid a ∧ valid b

def rejected (k : Nat) : Trial → Nat
  | .leaf m => if k*m.cap ≤ m.alt then m.truth else 0
  | .node m a b => if k*m.cap ≤ m.alt then m.truth else rejected k a + rejected k b

theorem overhang (m : Mass) (k : Nat) (ok : m.truth ≤ m.cap)
    (alarm : k*m.cap ≤ m.alt) : k*m.truth ≤ m.alt :=
  Nat.le_trans (Nat.mul_le_mul_left k ok) alarm

theorem sound (k : Nat) (t : Trial) (ok : valid t) :
    k * rejected k t ≤ (here t).alt := by
  induction t with
  | leaf m =>
    simp only [here, rejected]
    split
    · exact overhang m k ok (by assumption)
    · simp
  | node m a b ha hb =>
    obtain ⟨truth, budget, _, va, vb⟩ := ok
    simp only [here, rejected]
    split
    · exact overhang m k truth (by assumption)
    · rw [Nat.mul_add]
      exact Nat.le_trans (Nat.add_le_add (ha va) (hb vb)) budget

theorem rejection (m : Mass) (k actual upper : Nat)
    (lo : actual ≤ m.alt) (hi : m.cap ≤ upper)
    (signal : k*upper ≤ actual) : k*m.cap ≤ m.alt :=
  Nat.le_trans (Nat.mul_le_mul_left k hi) (Nat.le_trans signal lo)

theorem onePercent (t : Trial) (ok : valid t)
    (same : (here t).alt = (here t).truth) : 100 * rejected 100 t ≤ (here t).truth := by
  rw [← same]
  exact sound 100 t ok

def observation (x : Nat → Nat) (g t : Nat) := if g ≤ t then x (t+1) else x t

theorem merged (x : Nat → Nat) (g : Nat) (flat : x g = x (g+1)) :
    observation x g = observation x (g+1) := by
  funext t
  by_cases ht : g = t
  · subst t
    simp [observation, flat]
  · unfold observation
    split <;> split <;> first | rfl | omega

def testWord (t : Nat) : Nat :=
  if (96+t)%11 = 0 ∨ (96+t)%11 = 1 ∨ (96+t)%11 = 4 ∨ (96+t)%11 = 10 then 1 else 0

theorem caseOne : observation testWord 27 = observation testWord 28 := by
  exact merged testWord 27 (by decide)

theorem cannotDate (f : (Nat → Nat) → Nat) :
    ¬ (f (observation testWord 27) = 27 ∧ f (observation testWord 28) = 28) := by
  rw [caseOne]
  omega

-- The best previous split takes the changed weight. The new
-- split at the end keeps the entire no-change likelihood.
theorem likelihoodStep (a b c d : Nat) :
    max (max a b * c) d = max (max (a*c) (b*c)) d := by
  rcases Nat.le_total a b with h|h
  · rw [Nat.max_eq_right h, Nat.max_eq_right (Nat.mul_le_mul_right c h)]
  · rw [Nat.max_eq_left h, Nat.max_eq_left (Nat.mul_le_mul_right c h)]

def A (t : Nat) := if (t/2)%11 < 4 then 1 else 0
def B (t : Nat) := A (t+10*(t%2))
def change (t : Nat) := (t+10*(t%2))%22
def origins := List.range 22

theorem permute :
    (origins.map change).Nodup ∧ (origins.map change).length = 22 ∧
    (∀ t : Nat, change t < 22) := by
  exact ⟨by decide +kernel, by decide, fun t => Nat.mod_lt _ (by decide)⟩

theorem periodA (t : Nat) : A (t%22) = A t := by
  unfold A
  split <;> split <;> first | rfl | omega

theorem aliasEvery (t i : Nat) : B (t+2*i) = A (change t+2*i) := by
  rw [B, ← periodA (change t+2*i), ← periodA (t+2*i+10*((t+2*i)%2))]
  unfold change
  congr 1
  have same : (t+2*i)%2 = t%2 := by simp [Nat.add_mod]
  rw [same, Nat.mod_add_mod, Nat.add_right_comm t (2*i) (10*(t%2))]

def paths (x : Nat → Nat) :=
  origins.map fun i => origins.map fun j => x (i+j)

set_option maxHeartbeats 2000000 in
theorem aliasPrimitive : (paths A).Nodup ∧ (paths B).Nodup ∧
    (origins.map A).sum = 8 ∧ (origins.map B).sum = 8 := by decide +kernel

def single (x : Nat → Nat) :=
  (origins.map fun i => (1+14*x i)*(1+14*x (i+1))).sum

theorem differentIntervention :
    single A = 1618 ∧ single B = 246 ∧
    11*single B < 2*67^2 ∧ 2*67^2 < 11*single A := by decide +kernel

end Ticks
#print axioms Ticks.neighborMiss
#print axioms Ticks.hitHigh
#print axioms Ticks.hitLow
#print axioms Ticks.price
#print axioms Ticks.overhang
#print axioms Ticks.sound
#print axioms Ticks.rejection
#print axioms Ticks.onePercent
#print axioms Ticks.merged
#print axioms Ticks.caseOne
#print axioms Ticks.cannotDate
#print axioms Ticks.likelihoodStep
#print axioms Ticks.permute
#print axioms Ticks.periodA
#print axioms Ticks.aliasEvery
#print axioms Ticks.aliasPrimitive
#print axioms Ticks.differentIntervention
