-- Conditional logic for exact observable contradictions and a reversible edit.
set_option autoImplicit false
namespace Chisel
universe u v
variable {T : Type u} {I : Type v}

theorem excludes (errors : I → T) (p : T → Int) (zero : T) (k : Int)
    (fit : ∀ i, p (errors i) = k) (atZero : p zero = 0) (nz : k ≠ 0) :
    ∀ i, errors i ≠ zero := by
  intro i eq
  exact nz (((fit i).symm.trans (congrArg p eq)).trans atZero)

theorem needsNewLaw (p q : T → Int) (e : T) (k : Int)
    (violates : p e ≠ k) (updated : q e = k) : p ≠ q := by
  intro eq
  rw [eq] at violates
  exact violates updated

theorem linearStable (p : T → Int) (op : T → T → T → T)
    (law : ∀ a b c, p (op a b c) = p a + p b - p c)
    (a b c : T) (k : Int) (ha : p a = k) (hb : p b = k) (hc : p c = k) :
    p (op a b c) = k := by
  rw [law,ha,hb,hc]
  omega

-- Squares can distinguish the origin from two opposite errors.
-- The raw midpoint of those errors is the origin.
theorem squareCounterexample :
    (1:Int)*1 = (-1)*(-1) ∧ (0:Int)*0 ≠ 1 ∧ (1:Int)+(-1)=2*0 := by decide

theorem shearUndo (f : T → Int) (x : T) (w : Int) :
    (w + f x) - f x = w ∧ (w - f x) + f x = w := by omega

theorem accepted (a inv : T → T) (left : ∀ x, inv (a x) = x) (r w : T)
    (ok : a r = a w) : r = w :=
  (left r).symm.trans ((congrArg inv ok).trans (left w))

end Chisel
