# PREREG E73 - the gate-level QPE on the catalytic tape

**Status:** declared before the E73 run.

**Claim ceiling:** the E39 QPE gate sequence run on the tape state, with the round trip,
the order, and Gamma. The tape is the substrate.

## The object

The E39 QPE gates at `N = 15, 21, 255`:

```text
Hadamard on the T control qubits
controlled-U^(2^j) for j = 0..T-1 (the modular multiplication permutation)
inverse QFT on the T control qubits
```

The tape is the state vector (the `2^(T+w)` complex amplitudes). The forward gates are
applied, the control is measured, the order is read by the continued fraction and the
`pow(a, q, N) == 1` check, the inverse gates are applied, and the tape state returns to
`|0>|1>`.

## Tests

```text
T1  the forward gates recover the order at every case.
T2  the inverse restores the initial state to < 1e-12.
T3  the round-trip tape digest and norm.
T4  Gamma = (N/2) / (T^2 + T), the tape gate work against the fixed-point scan;
    Gamma > 1 at the largest N and grows.
```

## Predictions

```text
P1  the gates run on the tape; the order is recovered.
P2  the inverse restores the tape state; the round trip is exact to float precision.
P3  the gate-level Gamma is below 1 at the small N and above 1 at N = 255; the gate
    work is the resource, not a gate-model qubit count.
```

## Falsifier

A gate sequence that does not recover the order, an inverse that does not restore, or a
Gamma that does not grow with N.
