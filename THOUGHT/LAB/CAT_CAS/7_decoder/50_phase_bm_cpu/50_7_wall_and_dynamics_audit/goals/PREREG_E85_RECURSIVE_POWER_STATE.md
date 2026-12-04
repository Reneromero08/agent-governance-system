# PREREG E85 - the recursive power state and the QPE measurement

**Status:** declared before the E85 run.

**Claim ceiling:** the recursive `T`-cell generation of the `2^T` QPE state, the order and
factor, and the measurement wall. The tape is the substrate.

## The object

```text
tape       T cells hold the powers a^(2^j) mod N, j=0..T-1, bit-exact.
state      the 2^T amplitudes are generated from the T powers: for each x,
           a^x = the product of the powers at the set bits; the amplitude
           exp(2 pi i (a^x mod N)/N).
QPE        the FFT of the 2^T amplitudes; the peak j; recover_order(n,a,j,T).
cases      N ~ 2^16, 2^20, 2^24; a=2; the odd-order retry.
```

## Tests

```text
T1  the T-cell tape restores bit-exactly.
T2  the 2^T amplitudes generated from the T powers recover the order and factor.
T3  the state generation is T cells; the FFT/measurement is 2^T. The recursion
    compresses the generation, not the measurement.
```

## Predictions

```text
P1  the T-cell recursive state generates the 2^T amplitudes; the order/factor follow.
P2  the tape is bit-exact; the entropy is unchanged.
P3  the measurement remains 2^T: the classical FFT is the wall; the quantum QFT is the
    O(T) measurement. The recursion compresses the state, not the readout.
```

## Falsifier

A generation miss, a non-bit-exact tape, or a measurement that is below 2^T classically.
