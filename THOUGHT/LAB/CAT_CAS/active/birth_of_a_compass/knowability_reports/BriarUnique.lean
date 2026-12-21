/-
FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B briar_unique_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace BriarUnique

abbrev SetOf (I : Type) := I → Prop
variable {I : Type}
def sub (x y : SetOf I) := ∀ i, x i → y i
def ok (f : SetOf I → SetOf I) :=
  (∀ x, sub x (f x)) ∧ ∀ x y, sub x y → sub (f x) (f y)
def settled (f : SetOf I → SetOf I) (s z : SetOf I) :=
  sub s z ∧ sub (f z) z ∧ ∀ y, sub s y → sub (f y) y → sub z y

variable (u : SetOf I → SetOf I) (l : SetOf I)
def clip (strict : Prop) (x : SetOf I) : SetOf I :=
  fun i => u x i ∧ (sub x l → (strict → ¬ sub l x) → l i)

theorem legal (strict : Prop) (h : ok u) : ok (clip u l strict) := by
-- BEGIN_PROOF:legal
  constructor
  · intro x i p
    exact ⟨h.1 x i p,fun q _ => q i p⟩
  · intro x y p i a
    refine ⟨h.2 x y p i a.1,?_⟩
    intro yl strictY
    exact a.2 (fun j xj => yl j (p j xj))
      (fun hs lx => strictY hs (fun j lj => p j (lx j lj)))
-- END_PROOF:legal

theorem same (x : SetOf I) (ne : x ≠ l) :
    clip u l False x = clip u l True x := by
-- BEGIN_PROOF:same
  funext i
  apply propext
  constructor
  · exact fun a => ⟨a.1,fun p _ => a.2 p (fun h => False.elim h)⟩
  · intro a
    refine ⟨a.1,?_⟩
    intro p _
    apply a.2 p
    intro _ q
    apply ne
    funext j
    exact propext ⟨p j,q j⟩
-- END_PROOF:same

variable (r : SetOf I → SetOf I → Prop)
def fits (p : SetOf I → SetOf I) := ∀ x y, r x y → p x = y

theorem retain (strict : Prop) (a : fits r u)
    (closed : ∀ x y, r x y → sub x l → sub y l) :
    fits r (clip u l strict) := by
-- BEGIN_PROOF:retain
  intro x y h
  funext i
  apply propext
  constructor
  · intro b
    rw [← a x y h]
    exact b.1
  · intro b
    exact ⟨by rw [a x y h]; exact b,fun p _ => closed x y h p i b⟩
-- END_PROOF:retain

theorem stopHere (s : SetOf I) (hs : sub s l)
    (force : ∀ z, sub s z → sub (clip u l False z) z → sub l z) :
    settled (clip u l False) s l := by
-- BEGIN_PROOF:stopHere
  exact ⟨hs,fun _ h => h.2 (fun _ v => v) (fun h => False.elim h),force⟩
-- END_PROOF:stopHere

theorem passHere (s : SetOf I) (extra : ¬ sub (u l) l) :
    ¬ settled (clip u l True) s l := by
-- BEGIN_PROOF:passHere
  intro h
  apply extra
  intro i p
  exact h.2.1 i ⟨p,fun _ q => False.elim (q True.intro (fun _ v => v))⟩
-- END_PROOF:passHere

end BriarUnique
#print axioms BriarUnique.legal
#print axioms BriarUnique.same
#print axioms BriarUnique.retain
#print axioms BriarUnique.stopHere
#print axioms BriarUnique.passHere
