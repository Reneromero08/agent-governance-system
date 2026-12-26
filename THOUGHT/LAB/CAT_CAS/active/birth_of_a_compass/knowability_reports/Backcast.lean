-- Independent of how the controller ranks or proposes corrections.
set_option autoImplicit false
namespace Backcast
universe u
variable {T : Type u}

theorem exactWhenChecked (a inv : T -> T)
    (undo : ∀ x, inv (a x) = x) (w z : T) (ok : a z = a w) : z = w :=
  (undo z).symm.trans ((congrArg inv ok).trans (undo w))

theorem syntheticLabel (a inv : T -> T)
    (undo : ∀ x, inv (a x) = x) (z y : T) (answer : a z = y) :
    inv y = z := by rw [← answer, undo]

theorem twoCycle (a c d : T -> T) (left : ∀ x, d (c x) = x)
    (right : ∀ y, c (d y) = y) (z : T) :
    a (d (a z)) = c z ↔ d (a (d (a z))) = z := by
  constructor
  · intro h
    rw [h,left]
  · intro h
    have step := congrArg c h
    rw [right] at step
    exact step

-- At a single changed shear the current conditioning coordinate survives.
-- A's displacement relative to C is an integer function of that coordinate.
def discrepancy (f : T -> Int) (p : T × Int) : T × Int :=
  (p.1,p.2 + f p.1)

def reflectAt (p q : T × Int) : T × Int :=
  (p.1, 2*p.2-q.2)

theorem localReflection (p : T × Int) (f : T -> Int) :
    discrepancy f (reflectAt p (discrepancy f p)) = p := by
  apply Prod.ext
  · rfl
  · simp only [discrepancy, reflectAt]
    omega

theorem replayAtCut (p : T × Int) (f : T -> Int)
    (pre back post : T × Int -> T × Int)
    (undo : ∀ q, pre (back q) = q) :
    post (discrepancy f (pre (back (reflectAt p (discrepancy f p))))) = post p := by
  rw [undo,localReflection]

theorem reversibleIsInsufficient :
    (∀ z : Int, -(-z) = z) ∧ (-(2*(1:Int)-(-1)) ≠ 1) := by
  constructor
  · intro z
    omega
  · decide

end Backcast
