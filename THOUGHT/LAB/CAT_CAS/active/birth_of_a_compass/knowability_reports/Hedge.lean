/-
FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B hedge_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Hedge

def bill (new high plus : Bool) : Nat :=
  (if high then 4 else 2) + (if new then if plus then 1 else 0 else 0)
    - (if new && !plus then 1 else 0)

theorem collision (t a b : Bool) :
    bill t a true = bill t b false ↔
    if t then a = false ∧ b = true else a = b := by
-- BEGIN_PROOF:collision
  cases t <;> cases a <;> cases b <;> decide
-- END_PROOF:collision

-- All opposite-effect collisions, with controls at the false positions.
variable {I : Type}
def lower (act h : I → Bool) := fun i => if act i then false else h i
def upper (act h : I → Bool) := fun i => if act i then true else h i

theorem corners (allow : (I → Bool) → Prop) (act : I → Bool) :
    (∃ a b, allow a ∧ allow b ∧ ∀ i, bill (act i) (a i) true = bill (act i) (b i) false)
    ↔ ∃ h, allow (lower act h) ∧ allow (upper act h) := by
-- BEGIN_PROOF:corners
  constructor
  · rintro ⟨a,b,ha,hb,h⟩
    have both : lower act a = a ∧ upper act a = b := by
      constructor
      · funext i
        have eq := (collision _ _ _).mp (h i)
        cases e : act i <;> simp [lower,e] at eq ⊢
        exact eq.1
      · funext i
        have eq := (collision _ _ _).mp (h i)
        cases e : act i <;> simp [upper,e] at eq ⊢
        · exact eq
        · exact eq.2
    exact ⟨a,both.1.symm ▸ ha,both.2.symm ▸ hb⟩
  · rintro ⟨h,l,r⟩
    refine ⟨_,_,l,r,?_⟩
    intro i
    apply (collision _ _ _).mpr
    cases e : act i <;> simp [lower,upper,e]
-- END_PROOF:corners

-- The high and low gaps are distances from the excluded layer.
def score (a b : Nat) := if a = 0 ∨ b = 0 then 0 else max a b

-- If the batch overshoots, an extreme control response skips the hole.
theorem skip (lo hole hi k : Nat) (inside : lo < hole ∧ hole < hi)
    (possible : lo+k ≤ hi) (excess : min (hole-lo) (hi-hole) < k) :
    ∃ i ≤ k, lo+i ≤ hi-(k-i) ∧ ∀ w, lo+i ≤ w → w ≤ hi-(k-i) → w ≠ hole := by
-- BEGIN_PROOF:skip
  by_cases h : hole-lo < k
  · refine ⟨k,by omega,by omega,?_⟩
    intros
    omega
  · refine ⟨0,by omega,by omega,?_⟩
    intros
    omega
-- END_PROOF:skip

theorem upperStep (a b k i : Nat) (pos : 0 < a) (pos' : 0 < b)
    (choice : k = min a b) (range : i ≤ k) :
    score (a-i) (b-(k-i)) < score a b := by
-- BEGIN_PROOF:upperStep
  unfold score
  split <;> split <;> omega
-- END_PROOF:upperStep

theorem lowerStep (a b k : Nat) (pos : 0 < a) (pos' : 0 < b)
    (safe : k ≤ min a b) :
    ∃ i ≤ k, score a b ≤ score (a-i) (b-(k-i)) + 1 := by
-- BEGIN_PROOF:lowerStep
  by_cases h : a ≤ b
  · refine ⟨min k (a-1),by omega,?_⟩
    unfold score
    split <;> split <;> omega
  · refine ⟨k-min k (b-1),by omega,?_⟩
    unfold score
    split <;> split <;> omega
-- END_PROOF:lowerStep

theorem shortBatch (a b k : Nat) (short : k < min a b) :
    ∃ i ≤ k, score a b ≤ score (a-i) (b-(k-i)) := by
-- BEGIN_PROOF:shortBatch
  by_cases h : a ≤ b
  · refine ⟨k,by omega,?_⟩
    unfold score
    split <;> split <;> omega
  · refine ⟨0,Nat.zero_le k,?_⟩
    unfold score
    split <;> split <;> omega
-- END_PROOF:shortBatch

def win : Nat → Nat → Nat → Prop
  | 0,a,b => a=0 ∨ b=0
  | r+1,a,b => a=0 ∨ b=0 ∨ ∃ k, 0<k ∧ k ≤ min a b ∧
      ∀ i ≤ k, win r (a-i) (b-(k-i))

theorem minimax (r a b : Nat) : win r a b ↔ score a b ≤ r := by
-- BEGIN_PROOF:minimax
  induction r generalizing a b with
  | zero =>
    rw [win]
    unfold score
    split <;> omega
  | succ r ih =>
    rw [win]
    by_cases endNow : a=0 ∨ b=0
    · simp [score,endNow]
      rcases endNow with h|h <;> simp [h]
    have pa : 0<a := by omega
    have pb : 0<b := by omega
    constructor
    · rintro (ha | hb | ⟨k,_,safe,all⟩)
      · omega
      · omega
      obtain ⟨i,ok,hard⟩ := lowerStep a b k pa pb safe
      have bound := (ih _ _).mp (all i ok)
      omega
    · intro h
      refine Or.inr (Or.inr ⟨min a b,by omega,by omega,?_⟩)
      intro i hi
      apply (ih _ _).mpr
      have lower := upperStep a b (min a b) i pa pb rfl hi
      omega
-- END_PROOF:minimax

end Hedge
#print axioms Hedge.collision
#print axioms Hedge.corners
#print axioms Hedge.skip
#print axioms Hedge.upperStep
#print axioms Hedge.lowerStep
#print axioms Hedge.shortBatch
#print axioms Hedge.minimax
