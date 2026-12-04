# PREREG E91 - the Shor orbit state entanglement scaling

**Status:** declared before the formal E91 run. Scratch probes at n=10..18 fixed the
construction (large `lcm(p-1,q-1)/N`, maximal-order base) but are not the run; the run
uses a fixed seed and the checks below.

**Frame:** readout, OFF-FRAME. This measures the Schmidt spectrum of a resolved state.
It is a wall measurement, not a forward bridge.

**Claim ceiling:** the entanglement/bond-dimension scaling of
`|psi> = (1/sqrt Q) sum_j |j>|a^j mod N>` at n=10..16. No claim about factoring or about
any classical algorithm other than state compression.

## The object

```text
n        10..16.
N        a semiprime with a large lcm(p-1,q-1)/N.
a        a base of maximal order r.
Q        2^(2n); the exponent register has 2n qubits.
state    sum_j |j>|a^j mod N> / sqrt Q.
```

## Tests

```text
T1  the exponent/work Schmidt rank is r; the entropy is log2 r.
T2  the cut after n-m work bits (low m work bits on the right) has entropy S(m);
    S(m) = m for m <= n-4 (volume law before saturation).
T3  the middle cut m = n//2 has rank 2^(n//2) and entropy n//2.
T4  the scaling: log2 r vs n has slope in [0.9, 1.1]; S_mid vs n has slope in
    [0.45, 0.55].
```

## Predictions

```text
P1  S_exp = log2 r ~ n-1; rank r ~ 2^(n-1).
P2  S(m) ~ m for m up to n-4, then saturates at log2 r.
P3  the middle cut bond dimension is 2^(n/2); the exponent/work cut is r.
P4  no area law: the state is volume-law entangled at both cuts.
```

## Falsifier

An area law (S(m) bounded as m grows), a rank below r at the exponent/work cut, or a
slope outside the ranges above. A pass rules out exact MPS compression below r at the
exponent/work cut; it does not rule out non-state-compression classical algorithms.
