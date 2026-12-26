/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
-/
import Std
set_option autoImplicit false
namespace OrderStudy

theorem indistinguishable {X Y : Type} (f : X → Y) (u v : X)
    (same : u = v) (a b : Y) (different : a ≠ b) :
    ¬ (f u = a ∧ f v = b) := by
  rintro ⟨l,r⟩
  exact different (l.symm.trans ((congrArg f same).trans r))

-- On a 2-regular simple graph, an incident pair contributes
-- 1, 2, 19 edges touching two, one, no marked endpoints.
-- The corresponding nonedge counts are 0, 4, 18.
theorem tripleContrast (p2 p3 p4 extra : Nat) (h : p2+p4 = 2*p3+extra) :
    p2 + 2*p3 + 19*p4 = 4*p3 + 18*p4 + extra := by omega

-- Use (22)_4 as the common denominator of inclusion probabilities.
def two (k : Nat) := k*(k-1)*20*19
def three (k : Nat) := k*(k-1)*(k-2)*19
def four (k : Nat) := k*(k-1)*(k-2)*(k-3)
def excess (k : Nat) := k*(k-1)*(22-k)*(21-k)

theorem contrastCount : ∀ j : Fin 19,
    two (j.val+2) + four (j.val+2) = 2*three (j.val+2) + excess (j.val+2) ∧
    0 < excess (j.val+2) := by decide +kernel

theorem sensorGap (k : Fin 19) (delta : Nat) (useful : 0 < delta) :
    0 < 196*delta*delta*excess (k.val+2) :=
  Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide) useful) useful) (contrastCount k).2

theorem undoThree (n : Nat) : (3*(15*n))%22 = n%22 := by omega

theorem lagTwoParity (t i : Nat) : (t+2*i)%22%2 = t%2 := by omega

-- A direction on A has been chosen. Head and direction on B
-- parametrize the possible interleavings.
def choices := (List.range 11).flatMap (fun j => [(j,true), (j,false)])

def link (i j : Nat) (p : Nat × Bool) : Bool :=
  let b := (p.1 + (if p.2 then i else 11-i)) % 11
  let prev := (b + (if p.2 then 10 else 1)) % 11
  (b == j || prev == j)

set_option maxHeartbeats 3000000 in
theorem fourLinks : ∀ i j : Fin 11,
    (choices.filter (link i.val j.val)).length = 4 := by decide +kernel

theorem remaining :
    choices.length = 22 ∧
    (choices.filter (link 0 0)).length = 4 ∧
    (choices.filter (fun p => link 0 0 p && link 0 10 p)).length = 2 ∧
    (choices.filter (fun p => link 0 0 p && link 0 10 p &&
                              link 1 0 p && link 1 1 p)).length = 1 := by decide +kernel

theorem blindEvenPerfect : ∀ s : Fin 9,
    11*4*s.val*(8-s.val) + 44*((s.val-4)+(4-s.val))^2 = 32*22 := by decide +kernel

-- A menu is the set of legal continuations of one first action.
-- Branch values are on a common nonnegative integer scale.
def peak (f : Nat → Nat) : List Nat → Nat
  | [] => 0
  | j :: js => max (f j) (peak f js)

theorem dominated (f : Nat → Nat) (s : List Nat) (j : Nat) (h : j ∈ s) :
    f j ≤ peak f s := by
  induction s with
  | nil => exact False.elim (List.not_mem_nil h)
  | cons a rest ih =>
    rcases List.mem_cons.mp h with e | e
    · subst j
      exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih e) (Nat.le_max_right _ _)

theorem menuBound (s t : List Nat) (sub : s ⊆ t) (a b : Nat → Nat) :
    peak a s + peak b s ≤ peak a t + peak b t := by
  have mono (f : Nat → Nat) : peak f s ≤ peak f t := by
    induction s with
    | nil => exact Nat.zero_le _
    | cons j js ih =>
      apply Nat.max_le.mpr
      constructor
      · exact dominated f t j (sub (List.mem_cons_self))
      · exact ih (fun _ h => sub (List.mem_cons_of_mem j h))
  exact Nat.add_le_add (mono a) (mono b)

-- Conditional optimal returns, rounded down to billionths by
-- the Python certificate only after exact rational calculation.
abbrev Quote := Nat × Nat × Nat
def quotes : List Quote :=
  [(0, 211397205, 462031110),
   (2669775, 239813333, 496326436),
   (3702359, 254196387, 513685294),
   (27313735, 254196387, 513685294),
   (1874999, 251012036, 509842112),
   (24301606, 251012036, 509842112),
   (26262190, 251012036, 509842112),
   (397929, 227107686, 480992035),
   (16755964, 227107686, 480992035),
   (18549435, 227107686, 480992035),
   (0, 180815917, 425122659),
   (6500330, 180926582, 425122659),
   (7380282, 180926582, 425122659),
   (725448, 113819135, 344087406),
   (1227773, 114441531, 344087406),
   (1227773, 114735179, 344087406),
   (146263, 38163309, 245833642),
   (146263, 43498408, 245833642),
   (146263, 45811693, 245833642),
   (0, 17322188, 144356813),
   (0, 17322188, 144631576),
   (0, 17322188, 144730172),
   (0, 3274790, 56027123),
   (0, 3274790, 58010121),
   (0, 680572, 19831431),
   (0, 0, 8556613)]

set_option maxHeartbeats 2000000 in
theorem distinctQuotes : quotes.length = 26 ∧ quotes.Nodup := by decide +kernel

theorem removeOne (v : Quote) (ys : List Quote) (found : v ∈ ys) :
    ∃ zs : List Quote, zs.length + 1 = ys.length ∧
      ∀ w, w ≠ v → w ∈ ys → w ∈ zs := by
  induction ys with
  | nil => exact False.elim (List.not_mem_nil found)
  | cons a rest ih =>
    rcases List.mem_cons.mp found with e | e
    · subst a
      refine ⟨rest, rfl, ?_⟩
      intro w ne member
      exact (List.mem_cons.mp member).resolve_left ne
    · obtain ⟨zs, len, stays⟩ := ih e
      refine ⟨a :: zs, congrArg Nat.succ len, ?_⟩
      intro w ne member
      exact List.mem_cons.mpr ((List.mem_cons.mp member).imp_right (stays w ne))

theorem countDistinct (xs ys : List Quote) (uniq : xs.Nodup) (sub : xs ⊆ ys) :
    xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => exact Nat.zero_le _
  | cons a rest ih =>
    obtain ⟨missing, ok⟩ := List.nodup_cons.mp uniq
    obtain ⟨zs, len, stays⟩ := removeOne a ys (sub List.mem_cons_self)
    rw [← len, List.length_cons]
    apply Nat.succ_le_succ
    apply ih zs ok
    intro w h
    apply stays w _ (sub (List.mem_cons_of_mem a h))
    intro e
    exact missing (e ▸ h)

theorem minimumMessages {M : Type} (book : List M) (decode : M → Quote)
    (covers : quotes ⊆ book.map decode) : 26 ≤ book.length := by
  have h := countDistinct quotes (book.map decode) distinctQuotes.2 covers
  rwa [distinctQuotes.1, List.length_map] at h

end OrderStudy
#print axioms OrderStudy.indistinguishable
#print axioms OrderStudy.tripleContrast
#print axioms OrderStudy.contrastCount
#print axioms OrderStudy.sensorGap
#print axioms OrderStudy.undoThree
#print axioms OrderStudy.lagTwoParity
#print axioms OrderStudy.fourLinks
#print axioms OrderStudy.remaining
#print axioms OrderStudy.blindEvenPerfect
#print axioms OrderStudy.dominated
#print axioms OrderStudy.menuBound
#print axioms OrderStudy.distinctQuotes
#print axioms OrderStudy.removeOne
#print axioms OrderStudy.countDistinct
#print axioms OrderStudy.minimumMessages
