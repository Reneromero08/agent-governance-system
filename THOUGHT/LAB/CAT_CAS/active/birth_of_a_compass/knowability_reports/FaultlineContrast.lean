-- Post-trial interpretation of the emitted sum comparison.
set_option autoImplicit false
namespace FaultlineContrast
universe u v
variable {A : Type u} {B : Type v} [DecidableEq B]

def reduce (f : A -> B) (l m r : A) : A × A :=
  if f l = f m then (m,r) else (l,m)

theorem preserves (f : A -> B) (l m r : A) (h : f l ≠ f r) :
    f (reduce f l m r).1 ≠ f (reduce f l m r).2 := by
  by_cases e : f l = f m
  · simp [reduce,e]
    exact fun b => h (e.trans b)
  · simp [reduce,e]

theorem enough (f : A -> B) (l m r : A) (h : f l ≠ f r) :
    (reduce f l m r).1 ≠ (reduce f l m r).2 :=
  fun q => preserves f l m r h (congrArg f q)

def total (p : Int × Int) := p.1 + p.2
theorem cancellation :
    ((0,1) : Int × Int) ≠ (1,0) ∧
    reduce total (0,1) (1,0) (1,0) = ((1,0),(1,0)) := by decide

end FaultlineContrast
