# The computational frame

- **Date:** 2026-12-01
- **Status:** correction. The hardware-as-path framing is withdrawn.
- **Reason:** a nested simulation is the same computational object. The mission never
  required a physical substrate. The criteria are provenance and computational
  structure, not physicality.

---

## 1. What is withdrawn

```text
1  "the hardware cell is the next step"                      WITHDRAWN
2  "S3 is empty because there is no physical state"          WITHDRAWN
3  "the board is on the path to the quadrature sign"         WITHDRAWN
```

`HARDWARE_CELL_SPEC.md` remains in the record as an **optional instantiation**, not the
programme. The board's energy is the public graph, which is S5: fold-symmetric, sign
absent. It was never S3 and it cannot carry the sign.

## 2. The corrected frame

The mission is the 50.14 re-encoding and the catalytic restoration, both computational:

```text
question   can a phase-resolving substrate reach the quadrature channel in
           poly(log N) shots, with provenance {solver, public_instance}, and
           restore itself after the read?
success    a candidate re-encoding with poly(log N) synthesis that survives the
           even-only perceptron control
failure    a proof that every candidate is >= 2^Omega(sqrt n)
```

The source enumeration (E20) has seven rows. Under the computational frame:

```text
S0 nothing                          sign 0, infinite
S1 public function of k             sign 0, infinite
S2 computed from d                  sign 1, REFUSED (smuggle)
S3 carrier correlated with d        sign 1, ADMISSIBLE, and it can be simulated
S4 carrier uncorrelated             sign 0, infinite
S5 function of the public data      sign 0, fold-symmetric
S6 many copies of the instance      sieve, 2^O(sqrt n)
```

S3 is not empty. E39 is an S3 carrier: a simulated unitary built from `(N, a)` whose
readout carries the order. The question is not whether it is physical. It is whether it
scales and whether it restores.

## 3. The actual next cell: E41, is the class-5 carrier catalytic?

The E39 carrier measures the control register. Conditioned on the outcome `x`, the work
register is a pure state `|psi_x>`. The question is whether a restoring unitary
conditioned on `x`, computable from `(N, a, x)`, returns the work register to `|1>`,
and at what cost.

```text
hypothesis   the state restores, but the restoring unitary costs at least the QPE
             itself. the read is consumptive, not free.
falsifier    a restoring unitary of cost o(QPE) exists for every outcome x
decision     cheap restoration  -> catalytic; the class-5 carrier can be reused
             cost ~ QPE         -> consumptive; class 5 carries d but is not
                                   a catalytic substrate
measure      restoration fidelity with |1>, and the gate count of the restoring unitary
ceiling      exact small-N statevector simulation, L5
```

This is simulation only. No board, no device, no new hardware.

## 4. Why this is the mission and not a detour

E23 showed the tape restores bit-exactly and the winding read costs `O(L)`. E14 says
restoration is free exactly when the loop commutes with the readout. The E39 carrier
reads by measurement, which does not commute with the phase evolution. So E41 is the
precise test of whether the class-5 carrier can satisfy the catalytic condition at all.
If it cannot, the catalytic mission and the class-5 mechanism are different objects, and
the record should say so.

That is a computational result either way. It does not need a physical oscillator.
