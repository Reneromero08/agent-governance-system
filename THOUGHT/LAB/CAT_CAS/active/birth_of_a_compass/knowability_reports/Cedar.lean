/-
FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B cedar_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Cedar

-- At fixed exterior values, the unsatisfied pivots form a conjunction.
def serve {I : Type} (need x : I → Prop) := ∀ i, need i → x i

theorem deletion {I : Type} (need x : I → Prop) :
    serve need x ↔ ∀ i, x i ∨ serve need (fun j => j ≠ i) := by
-- BEGIN_PROOF:deletion
  constructor
  · intro h i
    by_cases hi : need i
    · exact Or.inl (h i hi)
    · exact Or.inr (fun j hj eq => hi (eq ▸ hj))
  · intro h i hi
    exact (h i).resolve_right (fun r => r i hi rfl)
-- END_PROOF:deletion

theorem transplant (seen c r : Bool) :
    (r || (seen && c)) =
    (if seen then (if c then true else r) else r) := by
-- BEGIN_PROOF:transplant
  cases seen <;> cases c <;> cases r <;> rfl
-- END_PROOF:transplant

abbrev Row := Nat → Bool
def wrap (b x y : Bool) := if b then x && y else x || y

def ladder (x : Row) : List Bool → Bool → Bool
  | [], y => y
  | b :: bs, y => wrap b (x 0) (ladder (fun i => x (i+1)) bs y)

theorem passes (bs : List Bool) (y : Bool) :
    ladder (fun i => bs[i]?.getD false) bs y = y := by
-- BEGIN_PROOF:passes
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    cases b <;> simpa [ladder,wrap] using ih
-- END_PROOF:passes

theorem cost (xs : List Row) :
    (xs.filter (fun x => x 0)).length +
    (xs.filter (fun x => !(x 0))).length = xs.length := by
-- BEGIN_PROOF:cost
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases h : x 0 <;> simp [List.filter,h] <;> omega
-- END_PROOF:cost

-- One batch can be answered without deciding the remaining function.
theorem hide (k : Nat) (xs : List Row) (h : xs.length < 2^k) :
    ∃ bs : List Bool, bs.length = k ∧
      ∀ x ∈ xs, ∀ y z, ladder x bs y = ladder x bs z := by
-- BEGIN_PROOF:hide
  induction k generalizing xs with
  | zero =>
    have e : xs = [] := List.length_eq_zero_iff.mp (by simpa using h)
    exact ⟨[],rfl,by simp [e]⟩
  | succ k ih =>
    rw [Nat.pow_succ] at h
    have half : ∃ b : Bool, (xs.filter (fun x => x 0 == b)).length < 2^k := by
      have eq := cost xs
      by_cases small : (xs.filter (fun x => x 0)).length < 2^k
      · exact ⟨true,by simpa using small⟩
      · refine ⟨false,?_⟩
        simp
        omega
    obtain ⟨b,hb⟩ := half
    let rest := (xs.filter (fun x => x 0 == b)).map (fun x i => x (i+1))
    obtain ⟨bs,len,shield⟩ := ih rest (by simpa [rest] using hb)
    refine ⟨b::bs,by simp [len],?_⟩
    intro x hx y z
    by_cases matchBit : x 0 = b
    · have tail : (fun i => x (i+1)) ∈ rest :=
        List.mem_map.mpr ⟨x,List.mem_filter.mpr ⟨hx,by simp [matchBit]⟩,rfl⟩
      simp only [ladder,shield _ tail y z]
    · cases b <;> cases e : x 0 <;> simp_all [ladder,wrap]
-- END_PROOF:hide

variable {X : Type} (below : X → X → Prop)
def mono (f : X → Prop) := ∀ x y, below x y → f x → f y
def edge (f : X → Prop) (x : X) :=
  (f x ∧ ∀ y, below y x → f y → y = x) ∨
  (¬ f x ∧ ∀ y, below x y → ¬ f y → y = x)

-- A finite cube supplies a boundary representative in the right direction.
theorem sufficient (f g : X → Prop)
    (h : mono below g)
    (cover : ∀ x, ∃ y, edge below f y ∧
       (f x → f y ∧ below y x) ∧ (¬ f x → ¬ f y ∧ below x y))
    (agree : ∀ x, edge below f x → (f x ↔ g x)) :
    ∀ x, f x ↔ g x := by
-- BEGIN_PROOF:sufficient
  intro x
  obtain ⟨y,hy,pos,neg⟩ := cover x
  constructor
  · intro hx
    exact h y x (pos hx).2 ((agree y hy).mp (pos hx).1)
  · intro hx
    apply Classical.byContradiction
    intro hn
    exact (neg hn).1 ((agree y hy).mpr (h x y (neg hn).2 hx))
-- END_PROOF:sufficient

theorem necessary (f : X → Prop) (h : mono below f) (x : X) (e : edge below f x) :
    ∃ g, mono below g ∧ (∀ y, y ≠ x → (f y ↔ g y)) ∧ ¬ (f x ↔ g x) := by
-- BEGIN_PROOF:necessary
  rcases e with ⟨hx,minimal⟩ | ⟨hx,maximal⟩
  · refine ⟨fun y => f y ∧ y ≠ x,?_,by simp_all,by simp [hx]⟩
    rintro a b hab ⟨ha,ne⟩
    refine ⟨h a b hab ha,?_⟩
    intro eq
    exact ne (minimal a (eq ▸ hab) ha)
  · refine ⟨fun y => f y ∨ y = x,?_,?_,by simp [hx]⟩
    · intro a b hab ha
      rcases ha with ha | rfl
      · exact Or.inl (h a b hab ha)
      · by_cases hb : f b
        · exact Or.inl hb
        · exact Or.inr (maximal b hab hb)
    · intro y ne
      simp [ne]
-- END_PROOF:necessary

end Cedar
#print axioms Cedar.deletion
#print axioms Cedar.transplant
#print axioms Cedar.passes
#print axioms Cedar.cost
#print axioms Cedar.hide
#print axioms Cedar.sufficient
#print axioms Cedar.necessary
