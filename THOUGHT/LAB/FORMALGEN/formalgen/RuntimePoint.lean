import Std
set_option autoImplicit false
namespace FormalGen.Point

-- EH-10. The controls a and x are unchanged throughout. The first CNOT
-- borrows c. The second restores it. Each Toffoli sees the current c.
def eh10Half (a x b c : Bool) : Bool × Bool :=
  let next := c ^^ a
  (b ^^ (next && x), next)

def eh10Cycle (a x b c : Bool) : Bool × Bool :=
  let mid := eh10Half a x b c
  eh10Half a x mid.1 mid.2

def eh10Reference (a x b : Bool) : Bool := b ^^ (a && x)

-- Equality on all permutation columns. Additional tape bits are untouched.
theorem check_eh10_tape : ∀ (n : Nat) (rest : BitVec n) (a x b c : Bool),
    (eh10Cycle a x b c, rest) = ((eh10Reference a x b, c), rest) := by
  intro n rest a x b c
  have h : ∀ i j k l, eh10Cycle i j k l = (eh10Reference i j k, l) := by decide +kernel
  rw [h]
#print axioms check_eh10_tape

-- One parity bit represents the sign of the Z_a Z_b readout on a basis
-- state. Its payload length is independent of the size of the tape.
def eh10Readout (a b : Bool) : List Bool := [a ^^ b]

def eh10Standalone (h fidelity bits : Rat) : Prop :=
  0 ≤ h ∧ h ≤ 16 ∧ fidelity = 1 ∧
  ∀ a x b : Bool, ((eh10Readout a (eh10Reference a x b)).length : Rat) = bits

-- The record specifies four mixed tape qubits on the borrowed route.
-- The source circuit acts on one, leaving three spectator qubits.
def eh10Borrowed (h fidelity bits : Rat) : Prop :=
  h = 4 ∧ fidelity = 1 ∧
  ∀ a x b c : Bool, eh10Cycle a x b c = (eh10Reference a x b, c) ∧
    ((eh10Readout a (eh10Cycle a x b c).1).length : Rat) = bits

def eh10Query (fine payload fidelity bits : Rat) : Prop :=
  fidelity = fine ∧ bits = payload ∧ bits = 1 ∧ bits < 2 ^ 3

end FormalGen.Point
