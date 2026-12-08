# PREREG E65 - can the 20.x tools supply the ACZ tunable-frequency oracle?

**Status:** declared before the E65 run.

**Claim ceiling:** a substrate-interface calibration. Not a new algorithm, not a wall
crossing.

## The oracle the ACZ needs

`O(k) -> b`, with a secret `d`, `P(b = +1) = (1 + cos(2 pi k d / N))/2`; `k` chosen per
query; fresh independent bits; the phase is the 50.14 coset phase `d`, not the modular
exponentiation sequence `a^x mod N`.

## Criteria

```text
C1  a callable whose signature accepts both k and d (or the secret phase).
C2  a per-query frequency parameter or setter, not a fixed mode set.
C3  fresh stochastic bits at the same (k, d), not a deterministic coefficient.
C4  the phase is d, not the mod-exp sequence a^x mod N.
```

## Prediction

All three tools fail C1-C4:

```text
20.5   one FFT of exp(i 2 pi (a^x mod N)/N); fixed grating, all bins at once.
20.9   fixed log-spaced heads f_h = 2^h / 2^H; no per-query k.
20.11  the covariance eigenbasis of the same fixed grating; no per-query k.
```

The ACZ oracle is therefore not supplied by the current 20.x stack; a reconfigurable
tunable-frequency source is a new requirement.

## Falsifier

Any tool that exposes `oracle(k, d)` with fresh bits at a chosen `k` falsifies the
prediction.
