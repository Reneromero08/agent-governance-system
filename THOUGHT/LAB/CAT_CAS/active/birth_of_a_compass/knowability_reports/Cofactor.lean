/-
FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B cofactor_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false

namespace Cofactor

variable {X : Type}

theorem plateau (f : X → Int) (join : X → X → X) (a b : X)
    (mono : ∀ t, f (join a t) ≤ f (join b t))
    (dr : ∀ t, f (join b t) - f (join a t) ≤ f b - f a)
    (zero : f a = f b) : ∀ t, f (join a t) = f (join b t) := by
-- BEGIN_PROOF:plateau
  intro t
  have h := mono t
  have k := dr t
  omega
-- END_PROOF:plateau

def gap (f : X → Int) (join : X → X → X) (x y : X) :=
  f x + f y - f (join x y)

theorem group (f : X → Int) (j : X → X → X) (le : X → X → Prop)
    (refl : ∀ x, le x x) (a b t : X)
    (old : f (j a b) = f a + f b)
    (assoc : j (j a b) t = j a (j b t))
    (sub : ∀ x y, 0 ≤ gap f j x y)
    (inc : ∀ x y u v, le x u → le y v → gap f j x y ≤ gap f j u v) :
    f (j b t) - f b = f (j (j a b) t) - f (j a b) ↔
    ∀ x y, le x a → le y (j b t) → f (j x y) = f x + f y := by
-- BEGIN_PROOF:group
  rw [assoc, old]
  constructor
  · intro h x y u v
    have l := sub x y
    have k := inc x y a (j b t) u v
    unfold gap at l k
    omega
  · intro h
    have k := h a (j b t) (refl _) (refl _)
    omega
-- END_PROOF:group

def agrees (s : X → Prop) (f g : X → Int) := ∀ x, s x → g x = f x

theorem bracket (le : X → X → Prop) (s : X → Prop) (f g : X → Int)
    (mono : ∀ a b, le a b → g a ≤ g b) (matchS : agrees s f g)
    (bounds : ∀ x, ∃ a b, s a ∧ s b ∧ le a x ∧ le x b ∧ f a = f x ∧ f b = f x) :
    g = f := by
-- BEGIN_PROOF:bracket
  funext x
  obtain ⟨a,b,u,v,h,k,p,q⟩ := bounds x
  have l := mono a x h
  have r := mono x b k
  rw [matchS a u, p] at l
  rw [matchS b v, q] at r
  omega
-- END_PROOF:bracket

theorem perturb [DecidableEq X] (le : X → X → Prop) (s : X → Prop)
    (f : X → Int) (mono : ∀ a b, le a b → f a ≤ f b)
    (x : X) (v : Int) (missing : ¬s x) (change : v ≠ f x)
    (lower : ∀ a, le a x → a ≠ x → f a ≤ v)
    (upper : ∀ b, le x b → b ≠ x → v ≤ f b) :
    ∃ g, agrees s f g ∧ g x ≠ f x ∧ (∀ a, a ≠ x → g a = f a) ∧
      ∀ a b, le a b → g a ≤ g b := by
-- BEGIN_PROOF:perturb
  refine ⟨fun a => if a = x then v else f a, ?_, ?_, ?_, ?_⟩
  · intro a ha
    exact ite_eq_right (fun (e : a = x) => missing (e ▸ ha))
  · simpa using change
  · intro a h
    exact ite_eq_right h
  · intro a b h
    by_cases p : a = x
    · subst a
      by_cases q : b = x
      · subst b
        exact Int.le_refl _
      · simpa [q] using upper b h q
    · by_cases q : b = x
      · subst b
        simpa [p] using lower a h p
      · simpa [p,q] using mono a b h
-- END_PROOF:perturb

theorem law (fits law : (X → Int) → Prop) (f : X → Int)
    (trueLaw : law f) (conditional : ∀ g, fits g → law g → g = f) :
    (∀ g, fits g → law g) ↔ (∀ g, fits g → g = f) := by
-- BEGIN_PROOF:law
  constructor
  · exact fun h g fit => conditional g fit (h g fit)
  · intro h g fit
    rw [h g fit]
    exact trueLaw
-- END_PROOF:law

end Cofactor
#print axioms Cofactor.plateau
#print axioms Cofactor.group
#print axioms Cofactor.bracket
#print axioms Cofactor.perturb
#print axioms Cofactor.law
