-- A single experiment partitions candidate authors by their response.
set_option autoImplicit false
namespace Redial
universe u v w
def Determines {A : Type u} {R : Type v} {T : Type w}
    (reply : A -> R) (origin : A -> T) (a : A) : Prop :=
  ∀ b, reply b = reply a -> origin b = origin a

theorem sound {A : Type u} {R : Type v} {T : Type w}
    {reply : A -> R} {origin : A -> T} {a b : A}
    (h : Determines reply origin a) (answer : reply b = reply a) :
    origin a = origin b := (h b answer).symm

theorem conflict {A : Type u} {R : Type v} {T : Type w}
    {reply : A -> R} {origin : A -> T} {a b : A}
    (answer : reply a = reply b) (bad : origin a ≠ origin b)
    (dec : R -> T) : ¬ (dec (reply a) = origin a ∧ dec (reply b) = origin b) := by
  intro both
  exact bad (both.1.symm.trans ((congrArg dec answer).trans both.2))

theorem complete {A : Type u} {R : Type v} {T : Type w}
    (reply : A -> R) (origin : A -> T) (dec : R -> T)
    (works : ∀ a, dec (reply a) = origin a) (a : A) :
    Determines reply origin a := by
  intro b h
  exact (works b).symm.trans ((congrArg dec h).trans (works a))

end Redial
