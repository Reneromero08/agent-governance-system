# PREREG E83 - the 24-31 bit RAM window

**Status:** declared before the E83 run.

**Claim ceiling:** the unknown-order oracle at the 24-26 bit classical window on RAM,
the order and factor, and the tape/RAM cutoff. The 2048-bit oracle is the quantum state.

## The object

```text
oracle     the E39 controlled-U (no r, no c); the Kitaev rungs k=2^(t-1-j).
cases      N ~ 2^24, 2^25, 2^26 (24-26 bit semiprimes); a=2; the odd-order retry.
state      the work register 2^w plus the ancilla: 2^(w+1) amplitudes on RAM.
tape       the E23 tape, 2^20 cells; the cutoff is w=19 (E81).
```

## Tests

```text
T1  the oracle recovers the order and the factor at the 24-26 bit cases.
T2  the odd-order retry is exercised if needed.
T3  the state 2^(w+1) is on RAM; the tape cutoff w=19 is exceeded.
T4  the 2048-bit requirement: the state 2^2048; the tape's 2^20; the ratio 2^2028.
```

## Predictions

```text
P1  the oracle works at 24-26 bits on RAM; the factors follow.
P2  the state is 2^25-2^27 (512 MB-2 GB); the RAM holds it; the tape does not.
P3  the classical window extends beyond w=19; the 24-31 bit window is RAM-bound.
P4  the 2048-bit oracle is 2^2048, 2^2028 times the tape; the quantum state or a new
    compression is the remaining route.
```

## Falsifier

An order/factor miss at 24-26 bits, a state that does not fit the RAM, or a 2048-bit
state that fits the tape.
