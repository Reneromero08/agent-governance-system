/-
An arbitrary deterministic question policy can depend on all previous
answers. The index can encode time and all public panels. A reset makes
the earliest activation impossible even if every subsequent answer hits.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
-/
import Std
set_option autoImplicit false

namespace Horizon

abbrev Policy := List Bool -> Nat
abbrev Rule := Nat -> Nat -> Bool

-- Time, policy, and public inputs are identical for both readers.
def streak (q : Policy) (memory rival : Rule) : Nat -> Nat -> List Bool -> Nat -> Nat
  | 0, _, _, r => r
  | d+1, t, hist, r =>
    let y := rival t (q hist)
    streak q memory rival d (t+1) (y :: hist)
      (if y = memory t (q hist) then r+1 else 0)

-- Only the memory trajectory is required to compute this predicate.
def hiddenOn (q : Policy) (memory rival : Rule) : Nat -> Nat -> List Bool -> Prop
  | 0, _, _ => True
  | d+1, t, hist =>
    let b := memory t (q hist)
    rival t (q hist) = b /\ hiddenOn q memory rival d (t+1) (b :: hist)

variable (q : Policy) (m v : Rule)

theorem upper (d t : Nat) (hist : List Bool) (r : Nat) :
    streak q m v d t hist r <= r+d := by
  induction d generalizing r t hist with
  | zero => simp [streak]
  | succ d ih =>
    simp only [streak]
    split
    · exact Nat.le_trans (ih _ _ _) (by omega)
    · exact Nat.le_trans (ih _ _ _) (by omega)

theorem earliest (d t : Nat) (hist : List Bool) (r : Nat) :
    r+d <= streak q m v d t hist r <-> hiddenOn q m v d t hist := by
  induction d generalizing r t hist with
  | zero => simp [streak, hiddenOn]
  | succ d ih =>
    by_cases h : v t (q hist) = m t (q hist)
    · simp only [streak, hiddenOn, h, ite_true, true_and]
      rw [show r+(d+1) = r+1+d by omega, ih]
    · have b := upper q m v d (t+1) (v t (q hist) :: hist) 0
      simp only [streak, hiddenOn, h, ite_false, false_and, iff_false]
      omega

theorem included (a b : List Bool -> Nat) (d t : Nat) (hist : List Bool)
    (r : Nat) (less : forall u : Rule, hiddenOn a m u d t hist -> hiddenOn b m u d t hist)
    (active : r+d <= streak a m v d t hist r) :
    r+d <= streak b m v d t hist r :=
  (earliest b m v d t hist r).mpr (less v ((earliest a m v d t hist r).mp active))

-- Under retention the same surviving rivals give the same state for
-- every future split. Memory itself always matches its own answer.
theorem same_pool {R : Type} (old first second : R -> Prop) (b : R)
    (atB : first b) (also : second b)
    (same : forall x, x ≠ b -> old x -> (first x <-> second x)) :
    (fun x => old x /\ first x) = (fun x => old x /\ second x) := by
  funext x
  apply propext
  by_cases e : x = b
  · simp [e, atB, also]
  · exact ⟨fun ⟨hx, hf⟩ => ⟨hx, (same x e hx).mp hf⟩,
           fun ⟨hx, hs⟩ => ⟨hx, (same x e hx).mpr hs⟩⟩

-- Continuation is any deterministic policy depending only on that
-- pool and the common future inputs, including adaptive later choices.
theorem same_future {R W : Type} (old first second : R -> Prop) (b : R)
    (atB : first b) (also : second b)
    (same : forall x, x ≠ b -> old x -> (first x <-> second x))
    (continuation : (R -> Prop) -> W) :
    continuation (fun x => old x /\ first x) =
    continuation (fun x => old x /\ second x) :=
  congrArg continuation (same_pool old first second b atB also same)

-- With exactly two rules, balance gap zero means they disagree.
def gap (b r : Bool) : Nat := if b = r then 2 else 0

theorem two_rules (b r : Nat -> Bool) (selected : Nat)
    (distinct : Exists (fun j => b j ≠ r j))
    (best : forall j, gap (b selected) (r selected) <= gap (b j) (r j)) :
    b selected ≠ r selected := by
  obtain ⟨j, hj⟩ := distinct
  intro miss
  have h := best j
  simp [gap, hj, miss] at h

-- Each sign says whether one particular rule agrees with the purchase.
-- Evidence is oldest first. Zero means the rule is already compatible.
def waitFor : List Bool -> Nat
  | [] => 0
  | y::ys => if waitFor ys = 0 then (if y then 0 else 1) else waitFor ys + 1

theorem after_drop (xs : List Bool) (k : Nat) :
    (xs.drop k).all id = true <-> waitFor xs <= k := by
  induction xs generalizing k with
  | nil => simp [waitFor]
  | cons y ys ih =>
    cases k with
    | zero =>
      cases y <;> simp [waitFor, show ys.all id = true <-> waitFor ys <= 0 from
        (by simpa using ih 0)] <;> split <;> omega
    | succ k =>
      simp only [List.drop_succ_cons, ih, waitFor]
      split
      · cases y <;> simp <;> omega
      · omega

-- For observations through h expirations, a single truncated time per
-- rule contains exactly the information in all future old-evidence pools.
theorem release_code (xs ys : List Bool) (h : Nat) :
    min (waitFor xs) (h+1) = min (waitFor ys) (h+1) <->
    forall k, k <= h ->
      ((xs.drop k).all id = true <-> (ys.drop k).all id = true) := by
  simp only [after_drop]
  constructor
  · intro same k bounded
    omega
  · intro same
    by_cases small : waitFor xs <= h
    · have hx := (same (waitFor xs) small).mp (Nat.le_refl _)
      have hy := (same (waitFor ys) (by omega)).mpr (Nat.le_refl _)
      omega
    · by_cases other : waitFor ys <= h
      · have hy := (same (waitFor ys) other).mpr (Nat.le_refl _)
        omega
      · omega

end Horizon
#print axioms Horizon.upper
#print axioms Horizon.earliest
#print axioms Horizon.included
#print axioms Horizon.same_pool
#print axioms Horizon.same_future
#print axioms Horizon.two_rules
#print axioms Horizon.after_drop
#print axioms Horizon.release_code
