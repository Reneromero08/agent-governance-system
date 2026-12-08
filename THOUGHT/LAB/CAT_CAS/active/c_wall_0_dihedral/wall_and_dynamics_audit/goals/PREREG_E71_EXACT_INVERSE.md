# PREREG E71 - the bounded reversible lift / exact inverse on the E39 QPE

**Status:** declared before the E71 computation.

**Claim ceiling:** the four-property ledger of the exact-inverse variant. Not a new
algorithm, not a compute advantage.

## The object

The E39 QPE at T=6, w=4 or 5, built from public data only. The forward state
`V|0>|1> = sum_x c_x |x>|psi_x>`, the exact inverse `V^dagger`, the norm
`||V psi|| = ||psi||` (the conserved quadratic invariant), and the branch restoration
`<0,1|V^dagger|x,psi_x> = c_x` (E43).

## Tests

```text
T1  the full-state V^dagger V restores the initial state to < 1e-12.
T2  the norm is conserved; the amplitudes are bounded by 1 (the quadratic invariant).
T3  the branch restoration fidelity is p_x = |c_x|^2 = 1/order (E43).
T4  the exact-inverse classical state is 2^(t+w) complex amplitudes; the quantum
    logical count is t+w qubits.
T5  the four-property ledger:
      exact-inverse classical: poly logical T, poly physical F, exact restore T,
                               no momentum T
      QPE hardware:            poly logical T, poly physical T, exact restore F,
                               no momentum T
      catalytic V17:           poly logical F, poly physical F, exact restore T,
                               no momentum F
    no variant has all four.
```

## Predictions

```text
P1  T1 holds at every pair; the exact inverse is exact in the state vector.
P2  T2 holds; the norm is conserved, so the exact-inverse lift has no exponential
    momentum.
P3  T3 holds; the branch read is consumptive at 1/order.
P4  T4 holds; the classical state is 2^(t+w), so the exact-inverse variant fails the
    poly(log N) physical property.
P5  no variant has all four. The general poly(log N) jackpot is hardware-blocked at
    the 1.8e6x QPE physical gap.
```

## Falsifier

A variant with all four properties, measured on the E39 QPE or a new object.
