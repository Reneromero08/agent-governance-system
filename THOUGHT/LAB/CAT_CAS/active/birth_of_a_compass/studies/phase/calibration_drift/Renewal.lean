/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
Finite independent calibration changes and renewal budgets.
-/
import Measurement

namespace Renewal
open Measurement
variable {m a b d x w k c n : Nat}

-- A good reference fixes the intended meaning on every task.
theorem reference (co : m.Coprime a) :
    m ∣ b+x*a ↔ ∀ d, (m ∣ b+d*a+x*a ↔ m ∣ d) := by
  constructor
  · exact fun h _ => compareRoot co h
  intro h
  simpa using (h 0).mpr (Nat.dvd_zero m)

-- A group of lower-level tests can be certified by a verified gate.
theorem backward (f : Bool → Bool → Bool) (u v u' v' : Bool)
    (force : ∀ i j, f i j = f u v → i = u)
    (tested : f u' v' = f u v) : u' = u := force _ _ tested

-- With at most one altered site, a reference on the disputed purchase
-- or a second response at a distinct site suffices for that alternative.
theorem oneFault {I : Type} (paid test ref bad : I → Prop)
    (actual guess : I → Bool)
    (single : ∀ i j, bad i → bad j → i = j)
    (trusted : ∀ i, (paid i ∨ test i) → ¬ bad i → actual i = guess i)
    (secure : ∀ i, ref i → ¬ bad i)
    (determines : (∀ i, paid i → actual i = guess i) → actual = guess)
    (covers : ∀ i, paid i → actual i ≠ guess i →
        ref i ∨ ∃ j, test j ∧ i ≠ j ∧ actual j ≠ guess j) :
    actual = guess := by
  apply determines
  intro i h
  by_cases broken : bad i
  · apply Classical.byContradiction
    intro neq
    rcases covers i h neq with r | ⟨j,t,e,diff⟩
    · exact secure i r broken
    exact diff (trusted j (.inr t) (fun b => e (single i j broken b)))
  exact trusted i (.inl h) broken

-- For arbitrary changes, a proof from verified readings carries through
-- every component, even if the remaining detectors all changed.
theorem certificate {I K : Type} (actual guess : I → Bool)
    (verified pivot : I → Prop) (component : I → K)
    (valid : ∀ i, verified i → actual i = guess i)
    (back : ∀ i, pivot i → ∃ j, verified j ∧ (actual j = guess j → actual i = guess i))
    (unique : ∀ group, (∀ i, component i = group → pivot i → actual i = guess i) →
      ∀ i, component i = group → actual i = guess i) :
    actual = guess := by
  funext i
  apply unique (component i) _ i rfl
  intro h _ p
  obtain ⟨j,v,f⟩ := back h p
  exact f (valid j v)

-- Remaining work due now through h ticks from now, after compulsory
-- checks. Every prefix must fit the current and remaining slots.
def Fits (due : Nat → Nat) (b w : Nat) : Prop :=
  ∀ h, h < w → due h ≤ b*(h+1)

def quota (due : Nat → Nat) (b : Nat) : Nat → Nat
  | 0 => 0
  | h+1 => max (quota due b h) (due h - b*h)

-- The maximum deficit is the minimum number needed now if no further
-- free checks are assumed for any of the current obligations.
theorem exactQuota (due : Nat → Nat) (b w k : Nat) :
    quota due b w ≤ k ↔ ∀ h, h < w → due h - k ≤ b*h := by
  induction w with
  | zero => simp [quota]
  | succ h ih =>
    rw [quota, Nat.max_le, ih]
    constructor
    · rintro ⟨a,z⟩ i hi
      by_cases e : i = h
      · subst i; omega
      exact a i (by omega)
    intro z
    have := z h (by omega)
    exact ⟨fun i hi => z i (by omega), by omega⟩

variable {due next : Nat → Nat}

theorem withinBudget (fit : Fits due b w) : quota due b w ≤ b := by
  apply (exactQuota _ _ _ _).mpr
  intro h small
  have bound := fit h small
  rw [Nat.mul_succ] at bound
  omega

theorem noneOverdue (pos : 0 < w) : due 0 ≤ quota due b w := by
  have h := (exactQuota due b w _).mp (Nat.le_refl _) 0 pos
  simp at h
  omega

-- Earliest-deadline service removes the selected quota from every
-- prefix, truncated at zero. Free checks can only lower the next count.
theorem nextFits (advance : ∀ h, h+1 < w →
      next h ≤ due (h+1) - quota due b w)
    (last : next (w-1) ≤ n-c) (capacity : n-c ≤ b*w) :
    Fits next b w := by
  intro h small
  by_cases e : h+1 = w
  · have index : h = w-1 := by omega
    rw [e, index]
    exact Nat.le_trans last capacity
  have lt : h+1 < w := by omega
  exact Nat.le_trans (advance h lt)
    ((exactQuota due b w _).mp (Nat.le_refl _) (h+1) lt)

theorem stream (D : Nat → Nat → Nat) (pos : 0 < w) (init : Fits (D 0) b w)
    (advance : ∀ t h, h+1 < w → D (t+1) h ≤ D t (h+1) - quota (D t) b w)
    (last : ∀ t, D (t+1) (w-1) ≤ n-c) (capacity : n-c ≤ b*w) (t : Nat) :
    D t 0 ≤ quota (D t) b w ∧ quota (D t) b w ≤ b := by
  refine ⟨noneOverdue pos, withinBudget ?_⟩
  cases t with
  | zero => exact init
  | succ i => exact nextFits (advance i) (last i) capacity

-- The dual lower bound counts distinct handles even when a scheduler
-- wastes slots on duplicates.
def rounds (n c b : Nat) : Nat := (n-c+b-1)/b

theorem capacityIff (pos : 0 < b) :
    rounds n c b ≤ w ↔ n-c ≤ b*w := by
  rw [rounds, Nat.le_iff_lt_add_one, Nat.div_lt_iff_lt_mul pos, Nat.add_mul,
      Nat.one_mul, Nat.mul_comm w b]
  omega

theorem tallies {I : Type} (log : List (List I))
    (cap : ∀ row ∈ log, row.length ≤ b) :
    log.flatten.length ≤ b * log.length := by
  induction log with
  | nil => simp
  | cons row rest ih =>
    simp only [List.forall_mem_cons] at cap
    simp only [List.flatten_cons,List.length_append,List.length_cons,Nat.mul_succ]
    have := ih cap.2
    omega

theorem uncovered {I : Type} (items : List I) (distinct : items.Nodup)
    (size : items.length = n-c) (log : List (List I))
    (cap : ∀ row ∈ log, row.length ≤ b) (pos : 0 < b)
    (early : log.length < rounds n c b) :
    ∃ i ∈ items, i ∉ log.flatten := by
  apply Classical.byContradiction
  intro no
  have all : items ⊆ log.flatten := by
    intro i member
    exact Classical.byContradiction (fun miss => no ⟨i,member,miss⟩)
  have le := Nat.le_trans (distinct.length_le_of_subset all) (tallies log cap)
  rw [size] at le
  exact Nat.not_le_of_lt early ((capacityIff pos).mpr le)

theorem fullPanel : rounds 96 25 4 = 18 := by decide

-- Realize the abstract demand update by dropping the earliest checks
-- on a sorted list of time remaining, aging survivors, adding reset
-- deadlines and taking a sublist for the next decision's free checks.
def demand (xs : List Nat) (h : Nat) := xs.countP (fun a => decide (a ≤ h))

theorem earliest (xs : List Nat) (sorted : xs.Pairwise (· ≤ ·)) (k h : Nat) :
    demand (xs.drop k) h = demand xs h - k := by
  unfold demand
  induction xs generalizing k with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨small,tail⟩ := List.pairwise_cons.mp sorted
    cases k with
    | zero => simp
    | succ k =>
      rw [List.drop_succ_cons, ih tail, List.countP_cons]
      by_cases a : x ≤ h
      · simp [a]
      have zero : xs.countP (fun t => decide (t ≤ h)) = 0 := by
        apply List.countP_eq_zero.mpr
        intro t ht
        have := small t ht
        simp only [decide_eq_true_eq]
        omega
      simp [zero, a]

theorem age (xs : List Nat) (h : Nat) :
    demand (xs.map (fun t => t-1)) h = demand xs (h+1) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [demand,List.map_cons,List.countP_cons,decide_eq_true_eq] at *
    rw [ih]
    by_cases e : x ≤ h+1
    · simp [e, show x-1 ≤ h by omega]
    simp [e,show ¬ x-1 ≤ h by omega]

theorem renewStep (xs ys : List Nat) (sorted : xs.Pairwise (· ≤ ·)) (k r : Nat)
    (update : ys.Sublist (((xs.drop k).map (fun t => t-1)) ++ List.replicate r (w-1)))
    (h : Nat) (early : h+1 < w) :
    demand ys h ≤ demand xs (h+1) - k := by
  have late : (List.replicate r (w-1)).countP (fun i => decide (i ≤ h)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro i member
    have eq := (List.mem_replicate.mp member).2
    simp only [decide_eq_true_eq]
    omega
  have bound := List.Sublist.countP_le (p := fun i => decide (i ≤ h)) update
  rw [List.countP_append,late,Nat.add_zero] at bound
  rw [← earliest xs sorted k, ← age]
  exact bound

theorem renewalSchedule (X : Nat → List Nat) (pos : 0 < w)
    (capacity : n-c ≤ b*w) (count : ∀ t, (X t).length ≤ n-c)
    (init : ∀ i ∈ X 0, i = w-1) (ordered : ∀ t, (X t).Pairwise (· ≤ ·))
    (step : ∀ t, ∃ r, (X (t+1)).Sublist
      ((((X t).drop (quota (demand (X t)) b w)).map (fun i => i-1)) ++
        List.replicate r (w-1))) (t : Nat) :
    let q := quota (demand (X t)) b w
    q ≤ b ∧ demand ((X t).drop q) 0 = 0 := by
  have start : Fits (demand (X 0)) b w := by
    intro h small
    by_cases e : h+1 = w
    · rw [e]
      exact Nat.le_trans List.countP_le_length (Nat.le_trans (count 0) capacity)
    have z : demand (X 0) h = 0 := by
      apply List.countP_eq_zero.mpr
      intro i mem
      have := init i mem
      simp only [decide_eq_true_eq]
      omega
    omega
  have adv : ∀ j h, h+1 < w → demand (X (j+1)) h ≤
      demand (X j) (h+1) - quota (demand (X j)) b w := by
    intro j
    obtain ⟨r,change⟩ := step j
    exact renewStep _ _ (ordered j) _ r change
  have last (j : Nat) : demand (X (j+1)) (w-1) ≤ n-c :=
    Nat.le_trans List.countP_le_length (count _)
  obtain ⟨floor,ceiling⟩ := stream (fun i => demand (X i)) pos start adv last capacity t
  dsimp only
  rw [earliest _ (ordered t)]
  exact ⟨ceiling,Nat.sub_eq_zero_of_le floor⟩

#print axioms reference
#print axioms backward
#print axioms oneFault
#print axioms certificate
#print axioms exactQuota
#print axioms withinBudget
#print axioms noneOverdue
#print axioms nextFits
#print axioms stream
#print axioms capacityIff
#print axioms tallies
#print axioms uncovered
#print axioms fullPanel
#print axioms earliest
#print axioms age
#print axioms renewStep
#print axioms renewalSchedule

end Renewal
