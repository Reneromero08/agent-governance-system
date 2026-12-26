/-
Any number of binary coordinates and any collection of subcubes.
A population includes some fixed profiles and one free profile.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
-/
import Std
set_option autoImplicit false
namespace Faces

abbrev Point (I : Type) := I → Bool
abbrev Face (I : Type) := I → Option Bool

variable {I : Type}
def inside (f : Face I) (x : Point I) :=
  ∀ i b, f i = some b → x i = b

def common (F : Face I → Prop) :=
  ∃ x, ∀ f, F f → inside f x

def conflict (F : Face I → Prop) :=
  ∃ f g, F f ∧ F g ∧ ∃ i, f i = some true ∧ g i = some false

theorem binaryHelly (F : Face I → Prop) : common F ↔ ¬conflict F := by
  classical
  constructor
  · rintro ⟨x, hx⟩ ⟨f, g, hf, hg, i, ht, hs⟩
    have impossible := (hx f hf i true ht).symm.trans (hx g hg i false hs)
    contradiction
  · intro h
    refine ⟨fun i => decide (∃ f, F f ∧ f i = some true), ?_⟩
    intro g hg i b hb
    cases b with
    | true => exact decide_eq_true ⟨g, hg, hb⟩
    | false =>
      apply decide_eq_false
      rintro ⟨f, hf, ht⟩
      exact h ⟨f, g, hf, hg, i, ht, hb⟩

def needs (F : Face I → Prop) (S : Point I → Prop) (f : Face I) :=
  F f ∧ ¬∃ x, S x ∧ inside f x

def feasible (F : Face I → Prop) (S : Point I → Prop) :=
  ∃ z, ¬S z ∧ ∀ f, F f → ∃ x, (S x ∨ x = z) ∧ inside f x

theorem oneExtra (F : Face I → Prop) (S : Point I → Prop) (spare : ∃ z, ¬S z) :
    feasible F S ↔ ¬conflict (needs F S) := by
  classical
  rw [← binaryHelly]
  constructor
  · rintro ⟨z, _, h⟩
    refine ⟨z, ?_⟩
    rintro f ⟨hf, empty⟩
    obtain ⟨x, hx, hi⟩ := h f hf
    rcases hx with fixed | eq
    · exact False.elim (empty ⟨x, fixed, hi⟩)
    · exact eq ▸ hi
  · rintro ⟨z, hz⟩
    have pick : ∃ w, ¬S w ∧ ∀ f, needs F S f → inside f w := by
      by_cases h : S z
      · obtain ⟨w, hw⟩ := spare
        exact ⟨w, hw, fun f hf => False.elim (hf.2 ⟨z, h, hz f hf⟩)⟩
      · exact ⟨z, h, hz⟩
    obtain ⟨w, hw, useW⟩ := pick
    refine ⟨w, hw, ?_⟩
    intro f hf
    by_cases h : ∃ x, S x ∧ inside f x
    · obtain ⟨x, hx, hi⟩ := h
      exact ⟨x, Or.inl hx, hi⟩
    · exact ⟨w, Or.inr rfl, useW f ⟨hf, h⟩⟩

-- Each rival population carries a weight. A panel must cost at least
-- the weight of the rivals it excludes. This remains a lower bound
-- even when a history excludes the same rival repeatedly.
variable {A B : Type}

def total (weight : B → Nat) (bs : List B) := (bs.map weight).sum
def charge (out : A → B → Bool) (weight : B → Nat) (a : A) (bs : List B) :=
  total weight (bs.filter (out a))

theorem partition (out : A → B → Bool) (weight : B → Nat) (a : A) (bs : List B) :
    total weight bs = charge out weight a bs + total weight (bs.filter (fun b => !(out a b))) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    unfold charge total at *
    cases e : out a b <;> simp [e] at * <;> omega

theorem costBound (price : A → Nat) (out : A → B → Bool) (weight : B → Nat)
    (history : List A) (rivals : List B)
    (bound : ∀ a ∈ history, ∀ bs : List B, bs.Sublist rivals → charge out weight a bs ≤ price a)
    (covered : ∀ b ∈ rivals, ∃ a ∈ history, out a b = true) :
    total weight rivals ≤ total price history := by
  induction history generalizing rivals with
  | nil =>
    cases rivals with
    | nil => exact Nat.le_refl _
    | cons b bs => simpa using covered b (by simp)
  | cons a rest ih =>
    let left := rivals.filter (fun b => !(out a b))
    have sub : left.Sublist rivals := List.filter_sublist
    have pay := bound a (by simp) rivals (List.Sublist.refl _)
    have tail : total weight left ≤ total price rest := by
      apply ih left
      · exact fun y hy bs hs => bound y (by simp [hy]) bs (hs.trans sub)
      · intro b hb
        obtain ⟨mem, stays⟩ := List.mem_filter.mp hb
        obtain ⟨y, hy, hit⟩ := covered b mem
        rcases List.mem_cons.mp hy with eq | inside
        · subst y
          simp [hit] at stays
        · exact ⟨y, inside, hit⟩
    rw [partition out weight a rivals]
    exact Nat.add_le_add pay tail

end Faces
#print axioms Faces.binaryHelly
#print axioms Faces.oneExtra
#print axioms Faces.partition
#print axioms Faces.costBound
