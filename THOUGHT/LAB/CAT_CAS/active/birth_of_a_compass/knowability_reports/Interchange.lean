-- Local reversibility at one input is not enough. Also require right
-- cancellation on the foreign output, verified by the numerical harness.
set_option autoImplicit false
namespace Interchange
universe u
variable {X : Type u}

theorem crossed (a b inv : X -> X) (w : X)
    (localUndo : inv (b w) = w) (foreignRedo : b (inv (a w)) = a w) :
    inv (a w) = w <-> a w = b w := by
  constructor
  case mp =>
    intro h
    rw [h] at foreignRedo
    exact foreignRedo.symm
  case mpr =>
    intro h
    rw [h]
    exact localUndo

theorem blind : (fun _ : Bool => false) true = false
    /\ (fun _ : Bool => false) false = false /\ Not (true = false) := by decide

end Interchange
