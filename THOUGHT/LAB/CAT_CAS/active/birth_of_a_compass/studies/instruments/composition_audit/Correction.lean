/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_faults.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
Correct a single bad peer in the adaptive tree.
-/
import Composition

namespace Correction
open Composition

abbrev Reports := State → Nat → Bool

def ideal (eff : Nat → Nat) (s : State) : Bool := raw s (eff s.start)

-- Any two errors must belong to one physical copy of one pivot.
def one (eff : Nat → Nat) (rep : Reports) : Prop :=
  ∀ s j t k, rep s j ≠ ideal eff s → rep t k ≠ ideal eff t →
    s.start = t.start ∧ j = k

def safe (eff : Nat → Nat) (rep : Reports) (s : State) (used : Bool) : Prop :=
  used = true → ∀ t, s.start ≤ t.start → ∀ j, rep t j = ideal eff t

structure Round where
  answer : Bool
  spent : Bool
  cost : Nat

def poll (rep : Reports) (s : State) (used : Bool) : Round :=
  if used then ⟨rep s 0,true,1⟩
  else if rep s 0 = rep s 1 then ⟨rep s 0,false,2⟩
  else ⟨rep s 2,true,3⟩

theorem disagreement (eff : Nat → Nat) (rep : Reports) (s : State)
    (budget : one eff rep) (disagree : rep s 0 ≠ rep s 1) :
    rep s 2 = ideal eff s ∧ ∀ t : State, s.start < t.start → ∀ j, rep t j = ideal eff t := by
  have witness : ∃ j, j < 2 ∧ rep s j ≠ ideal eff s := by
    by_cases h : rep s 0 = ideal eff s
    · exact ⟨1,by decide,fun bad => disagree (h.trans bad.symm)⟩
    exact ⟨0,by decide,h⟩
  obtain ⟨j,h,err⟩ := witness
  constructor
  · apply Classical.byContradiction
    intro bad
    have := (budget _ _ _ _ err bad).2
    omega
  intro t ht k
  apply Classical.byContradiction
  intro bad
  have := (budget _ _ _ _ err bad).1
  omega

theorem step (eff : Nat → Nat) (rep : Reports) (s : State) (used : Bool)
    (budget : one eff rep) (ok : safe eff rep s used) (pos : 0 < s.step) :
    (poll rep s used).answer = ideal eff s ∧
    safe eff rep (advance s (ideal eff s)) (poll rep s used).spent ∧
    (poll rep s used).cost + (if (poll rep s used).spent then 0 else 1) ≤
      2 + (if used then 0 else 1) := by
  have increasing : s.start < (advance s (ideal eff s)).start := by
    unfold advance
    split <;> simp only <;> omega
  unfold poll
  split
  · rename_i charged
    refine ⟨ok charged s (Nat.le_refl _) 0, ?_, by simp⟩
    exact fun _ t h j => ok charged t (Nat.le_trans (Nat.le_of_lt increasing) h) j
  split
  · rename_i same
    have good : rep s 0 = ideal eff s := by
      apply Classical.byContradiction
      intro bad
      have := (budget s 0 s 1 bad (fun wrong => bad (same.trans wrong))).2
      omega
    exact ⟨good, by simp [safe], by simp⟩
  rename_i diff
  obtain ⟨good,rest⟩ := disagreement eff rep s budget diff
  exact ⟨good, fun _ t h j => rest t (Nat.lt_of_lt_of_le increasing h) j, by simp⟩

def repaired (rep : Reports) : Nat → State → Bool → Bool × Nat
  | 0, s, _ => (s.carry, 0)
  | fuel+1, s, used =>
    if s.count = 0 then (s.carry, 0)
    else
      let p := poll rep s used
      let result := repaired rep fuel (advance s p.answer) p.spent
      (result.1, p.cost + result.2)

theorem simulate (eff : Nat → Nat) (rep : Reports) (fuel : Nat)
    (s : State) (used : Bool) (budget : one eff rep)
    (ok : safe eff rep s used) (pos : 0 < s.step) :
    (repaired rep fuel s used).1 = askTree eff fuel s ∧
    (repaired rep fuel s used).2 ≤ 2*fuel + (if used then 0 else 1) := by
  induction fuel generalizing s used with
  | zero => simp [repaired,askTree]
  | succ f ih =>
    simp only [repaired,askTree]
    by_cases done : s.count = 0
    · simp [done]
    simp only [done, ite_false]
    obtain ⟨good,ready,price⟩ := step eff rep s used budget ok pos
    have next : 0 < (advance s (ideal eff s)).step := by
      unfold advance
      split <;> simp only <;> omega
    obtain ⟨agree,cost⟩ := ih _ _ ready next
    rw [good]
    exact ⟨agree,by omega⟩

theorem eleven (eff : Nat → Nat) (i : Nat) (truth : Bool) (idx : i < 31)
    (design : ∀ t' < 31, (eff t'+t')%64 = (i+(if truth then 0 else 32))%64)
    (rep : Reports) (budget : one eff rep) :
    (repaired rep 5 ⟨0,1,31,true⟩ false).1 = truth ∧
    (repaired rep 5 ⟨0,1,31,true⟩ false).2 ≤ 11 := by
  obtain ⟨h,price⟩ := simulate eff rep 5 ⟨0,1,31,true⟩ false budget (by simp [safe]) (by decide)
  exact ⟨h.trans (transfer eff i truth idx design), price⟩

#print axioms disagreement
#print axioms step
#print axioms simulate
#print axioms eleven

end Correction
