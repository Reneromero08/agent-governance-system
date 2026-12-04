# PREREG E84 - the 25-bit retry, the 27-31 bit RAM window, the compression test

**Status:** declared before the E84 run.

**Claim ceiling:** the 25-bit retry factor, the RAM window beyond 26 bits, and the
2048-bit phase-oracle compression test. The quantum QPE is the remaining route.

## The object

```text
retry      N=8423809 (the E83 25-bit case); a=3,5,7; the order; the factor.
RAM        N ~ 2^27, 2^28 (the 27-28 bit semiprimes); the Kitaev rungs; the state
           2^(w+1) on RAM; the order; the factor.
compression  the 2048-bit phase-oracle state 2^2048; the classical candidates: the
           Gauss r-coefficients (E69) and the QPE phase sequence (E78); the quantum
           QPE needs 2048 qubits.
```

## Tests

```text
T1  the 25-bit retry factors N=8423809 with a new base.
T2  the 27-28 bit oracle recovers the order and factor; the state 2^28-2^29 (4-8 GB).
T3  the 2048-bit state 2^2048; the r-coefficient representation has r ~ 2^2048; the
    quantum QPE has 2048 qubits. No classical compression below 2^2048 is found.
```

## Predictions

```text
P1  the 25-bit retry succeeds; the standard -1 case is cleared.
P2  the RAM window extends to 27-28 bits; the state fits the machine's RAM.
P3  the 2048-bit state is 2^2048; the r-coefficient and phase-sequence representations
    are not below 2^2048. The remaining route is the quantum QPE.
```

## Falsifier

A 25-bit retry miss, a 27-28 bit order/factor miss, or a classical 2048-bit
representation below 2^2048.
