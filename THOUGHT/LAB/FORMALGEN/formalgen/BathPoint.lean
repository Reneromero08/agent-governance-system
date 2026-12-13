import Std
set_option autoImplicit false
namespace FormalGen.Point

-- On the full-control branch of EH-06 there are no unmonitored modes.
-- The state type can include entangled kets. Unitarity supplies the left inverse.
def bathEcho {State : Type} (bath tracked : Nat) (u adj mismatch : State → State)
    (ket : State) : State :=
  adj (if bath - tracked = 0 then u ket else mismatch (u ket))

theorem check_bath_echo : ∀ (State : Type) (bath tracked : Nat) (u adj mismatch : State → State),
    tracked = bath → (∀ v, adj (u v) = v) → ∀ ket, bathEcho bath tracked u adj mismatch ket = ket := by
  intro State bath tracked u adj mismatch full inverse ket
  simp [bathEcho, full, inverse]
#print axioms check_bath_echo

-- Choose a system basis with the original pure state first. In that
-- basis the restored product ket has just one occupied coordinate.
def restoredKet (i b : Nat) : Nat :=
  if i = 0 ∧ b = 0 then 1 else 0

def restoredSystem (i j : Nat) : Nat :=
  ((List.range 64).map fun b => restoredKet i b * restoredKet j b).sum

def eh06Point (globalBits control fidelity sysBits postBits sys bath tracked : Rat) : Prop :=
  sys = 2 ∧ bath = 6 ∧ control = 1 ∧ tracked = control * bath ∧ tracked = bath ∧
  globalBits = 0 ∧ postBits = globalBits ∧
  (∀ i j : Fin 4, restoredSystem i.val j.val = (if i.val = 0 ∧ j.val = 0 then 1 else 0)) ∧
  fidelity = (restoredSystem 0 0 : Rat) ∧
  -- A uniform spectrum on its occupied support has entropy log₂(rank).
  let rank := ((List.range 4).filter fun i => restoredSystem i i != 0).length
  rank = 1 ∧ 0 ≤ sysBits ∧ sysBits.den = 1 ∧ 2 ^ sysBits.num.toNat = rank

end FormalGen.Point
