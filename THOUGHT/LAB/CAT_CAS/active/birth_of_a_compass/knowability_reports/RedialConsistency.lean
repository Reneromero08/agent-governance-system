-- Post-trial check on model consistency, independent of numerical execution.
set_option autoImplicit false
namespace RedialConsistency
universe u v w

def Fits {H : Type u} {Q : Type v} {R : Type w}
    (predict : H -> Q -> R) (reply : Q -> R) (h : H) : Prop :=
  ∀ q, predict h q = reply q

theorem reject {H : Type u} {Q : Type v} {R : Type w}
    (predict : H -> Q -> R) (reply : Q -> R)
    (exclusion : ∀ h, ∃ q, predict h q ≠ reply q) :
    ¬ ∃ h, Fits predict reply h := by
  rintro ⟨h, works⟩
  obtain ⟨q, disagree⟩ := exclusion h
  exact disagree (works q)

theorem twoQuestions {H : Type u} {Q : Type v} {R : Type w}
    (predict : H -> Q -> R) (reply : Q -> R) (x y : Q)
    (disjoint : ∀ h, predict h x = reply x -> predict h y ≠ reply y) :
    ¬ ∃ h, Fits predict reply h := by
  rintro ⟨h, works⟩
  exact disjoint h (works x) (works y)

theorem familiarAlone :
    let predict := fun (h : Bool) (_ : Bool) => h
    let reply := fun (q : Bool) => q
    (∀ q, ∃ h, predict h q = reply q) ∧ ¬ ∃ h, Fits predict reply h := by
  constructor
  · intro q
    exact ⟨q, rfl⟩
  · rintro ⟨h, matching⟩
    have h0 : h = false := matching false
    have h1 : h = true := matching true
    cases h0.symm.trans h1

end RedialConsistency
