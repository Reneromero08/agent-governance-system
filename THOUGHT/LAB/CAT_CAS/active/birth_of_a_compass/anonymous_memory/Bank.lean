/-
A bank of filters can retain strictly fewer states than any single
lag filter covering all the same tasks. Here the index set is arbitrary.
The conclusions concern histories with no restrictions on their bits.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
-/
import Std
set_option autoImplicit false
namespace Bank

abbrev Mask := Nat → Prop
def blocked (K X : Mask) : Mask := fun t => ∃ i, X i ∧ K (i+t)
def outside (B : Mask) : Mask := fun i => ¬ B i

variable {J : Type} (F : J → Mask)
def state (X : Mask) : J → Mask := fun j => blocked (F j) X
def supported (B : Mask) : Prop :=
  ∀ X Y, state F X = state F Y → blocked B X = blocked B Y

-- Each clear future bit certifies that certain ages cannot contain a mismatch.
def excluded (S : J → Mask) : Mask := fun i =>
  ∃ j t, ¬ S j t ∧ F j (i+t)

def reachable (S : J → Mask) : Prop := ∃ X, state F X = S

theorem decode (S : J → Mask) (X : Mask) (n : Nat) :
    blocked (excluded F S) X n ↔ ∃ j t, ¬ S j t ∧ state F X j (n+t) := by
  constructor
  · rintro ⟨i,hi,j,t,ht,h⟩
    exact ⟨j,t,ht,i,hi,by rw [← Nat.add_assoc]; exact h⟩
  · rintro ⟨j,t,ht,i,hi,h⟩
    exact ⟨i,hi,j,t,ht,by rw [Nat.add_assoc]; exact h⟩

theorem supported_excluded (S : J → Mask) : supported F (excluded F S) := by
  intro X Y h
  funext n
  exact propext (by rw [decode, decode, h])

-- The complement of the excluded ages is the largest history in a class.
theorem largest (X : Mask) (i : Nat) (h : X i) :
    outside (excluded F (state F X)) i := by
  rintro ⟨j,t,hn,hf⟩
  exact hn ⟨i,h,hf⟩

theorem recover_state (S : J → Mask) (r : reachable F S) :
    state F (outside (excluded F S)) = S := by
  obtain ⟨X,rfl⟩ := r
  funext j t
  apply propext
  constructor
  · rintro ⟨i,hi,hf⟩
    exact Classical.byContradiction fun hn => hi ⟨j,t,hn,hf⟩
  · rintro ⟨i,hi,hf⟩
    exact ⟨i,largest F X i hi,hf⟩

theorem recover_mask (B : Mask) (h : supported F B) :
    excluded F (state F (outside B)) = B := by
  let X := outside B
  have r : reachable F (state F X) := ⟨X,rfl⟩
  have hb := h _ _ (recover_state F _ r)
  have clear : ¬ blocked B X 0 := by
    rintro ⟨i,hi,hm⟩
    exact hi hm
  funext i
  apply propext
  constructor
  · intro hi
    exact Classical.byContradiction fun hn => largest F X i hn hi
  · intro hi
    apply Classical.byContradiction
    intro hn
    apply clear
    rw [← hb]
    exact ⟨i,hn,hi⟩

-- Explicit maps between attainable predictive states and supported policies.
def toMask (S : {s // reachable F s}) : {b // supported F b} :=
  ⟨excluded F S.val, supported_excluded F S.val⟩

def toState (B : {b // supported F b}) : {s // reachable F s} :=
  ⟨state F (outside B.val), outside B.val, rfl⟩

theorem left_inverse (S : {s // reachable F s}) : toState F (toMask F S) = S :=
  Subtype.ext (recover_state F S.val S.property)

theorem right_inverse (B : {b // supported F b}) : toMask F (toState F B) = B :=
  Subtype.ext (recover_mask F B.val B.property)

-- Every sufficient code must distinguish different joint states.
theorem lower_bound {C : Type} (code : Mask → C)
    (answers : ∀ j, ∃ d : C → Mask, ∀ X, d (code X) = blocked (F j) X)
    (X Y : Mask) (h : code X = code Y) : state F X = state F Y := by
  funext j
  obtain ⟨d,hd⟩ := answers j
  exact (hd X).symm.trans ((congrArg d h).trans (hd Y))

#print axioms decode
#print axioms supported_excluded
#print axioms largest
#print axioms recover_state
#print axioms recover_mask
#print axioms left_inverse
#print axioms right_inverse
#print axioms lower_bound

end Bank
