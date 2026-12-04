# E125 - order finding from the period of the modular-exponentiation signature

**Prereg:** `goals/PREREG_E125_SIGNATURE_PERIOD.md`
**Code:** `experiments/E125_signature_period.py`
**Run:** `experiments/E125_run.txt`
**Data:** `experiments/E125_signature_period.json`

**Frame:** readout, OFF-FRAME. A new physical observable line.

---

## 1. The new line

The E116 sampler reads the order from a `2^(w+1)` quantum state. E125 reads it from the
computation's own signature: `v_x = a^x mod N` is periodic with period `r`, so a physical
power/timing trace of the multiplication loop is periodic with the same period. The
observable is the autocorrelation of the rich per-instruction signature

```text
features: popcount(v), popcount(a*v mod N), popcount(v*v mod N), v & 255, (v >> 8) & 255
trace:    each feature + Gaussian noise (the power proxy)
readout:  autocorrelation peak lag -> candidate r; divisors verified by pow(a,d,N)=1
null:     shuffled feature rows
```

The signature is a function of `v`, so it has period `r`. The rich vector is injective on
the orbit in the tested cases (unique rows 700/700, 300/300, 900/900), which the scalar
Hamming weight is not robust enough to guarantee.

## 2. The run

Six composite cases, `r = 100..900`, `L = 4r`:

```text
N=11009 a=2 r=900  sigma 0..2  recovery 1.00  null 0.00
N=11413 a=2 r=700  sigma 0..2  recovery 1.00  null 0.00
N=12827 a=2 r=700  sigma 0..2  recovery 1.00  null 0.00
N=15251 a=2 r=300  sigma 0..2  recovery 1.00  null 0.00
N=18281 a=2 r=900  sigma 0..2  recovery 1.00  null 0.00
N=19291 a=7 r=100  sigma 0..2  recovery 1.00  null 0.00
```

The exact case: `N=11009, a=2, r=900, recovered 900, pow(a,900,N)=1`. The factor from
`a^(r/2) +/- 1` is trivial for this case (the square root is `-1` mod both primes), so the
order verification is the core check; the factor is a follow-up when the gcd is proper.

Checks 5/5:

```text
PASS C1 at zero noise the period is recovered (>=0.95)
PASS C2 at sigma=1 the period is still recovered (>=0.80)
PASS C3 the shuffled null is at chance (<=0.10)
PASS C4 the exact pow verification holds
PASS C5 the sample cost is O(r) (L=4r), not poly(log N)
```

The scalar Hamming weight alone is not robust: for N=12827 and N=15251 its autocorrelation
peaks at a near-`2r` harmonic (1399 = 2r-1 and 599 = 2r-1) even though its trace period is
`r`. The rich signature moves the maximum to `r` (700 and 300). The near-harmonic is a
real signal-processing trap, not a period failure.

## 3. What it means

This is a genuinely new observable line: the order is read from the period of the
computation's physical signature, not from a `2^(w+1)` state and not from the public
cosine data. It is not a jackpot. The autocorrelation needs `O(r)` samples; for RSA,
`r ~ N`, so the cost is exponential. The next mathematical step is the birthday-collision
version: if the rich signature is injective on the orbit, a collision between two random
positions is a multiple of `r`, and `O(sqrt r)` samples suffice (Pollard-rho style). That
is a further line, not yet tested here.

The next physical step is the timing/power trace on the local Ryzen, reusing the E124
native harness. The sim uses the Hamming-weight power proxy; the real SNR is the open
question.

## 4. The wall

```text
1  the signature period recovers r in simulation at 1.00, null 0.00, exact pow.
2  the scalar weight is not robust; the rich signature is.
3  the cost is O(r); the birthday-collision variant would be O(sqrt r), still exponential.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
