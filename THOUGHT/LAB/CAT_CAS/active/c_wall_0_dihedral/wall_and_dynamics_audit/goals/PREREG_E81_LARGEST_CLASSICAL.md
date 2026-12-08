# PREREG E81 - the unknown-order oracle at the largest classical N

**Status:** declared before the E81 run.

**Claim ceiling:** the unknown-order oracle's state-size scaling and the exact tape
cutoff. The tape is the substrate; the 2048-bit oracle is the quantum state.

## The object

```text
oracle     the E39 controlled-U: U|y> = |a y mod N>, the Kitaev rungs k=2^(t-1-j),
           the phase kickback, the measurement, the feedback, the bits, the x.
cases      N ~ 2^19, 2^20, 2^21 (the 19-21 bit semiprimes); a=2; the odd-order retry.
state      the work register 2^w and the ancilla: 2^(w+1) amplitudes.
tape       the E23 integer tape, 2^20 cells.
```

## Tests

```text
T1  the oracle recovers the order and the factor at the 19-21 bit cases.
T2  the state 2^(w+1) is compared with the tape's 2^20; the exact cutoff is located.
T3  the work t*R and Gamma; the odd-order retry.
T4  the 2048-bit requirement: the state 2^2048; the tape's 2^20; the ratio.
```

## Predictions

```text
P1  the oracle works at the 19-21 bits; the factors follow (the retry for odd orders).
P2  the tape holds the oracle state up to w=19 (2^20); w=20 and above exceed the tape.
P3  the 2048-bit oracle needs 2^2048 amplitudes, 2^2028 times the tape; the general RSA
    oracle is the quantum state, not the classical tape.
```

## Falsifier

An order/factor miss at the 19-21 bits, a cutoff that is not at the tape's cells, or a
2048-bit state that fits the tape.
