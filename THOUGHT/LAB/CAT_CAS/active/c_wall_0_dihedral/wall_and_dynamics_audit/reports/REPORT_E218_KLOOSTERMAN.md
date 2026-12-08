# E218 - the Kloosterman pre-fold phase channel

**Prereg:** `goals/PREREG_E218_KLOOSTERMAN.md`
**Code:** `experiments/E218_kloosterman.py`
**Run:** `experiments/E218_run.txt`
**Data:** `experiments/E218_kloosterman.json`
**Consultation:** `reports/REPORT_AGY_NEON_CONSULT.md`

**Frame:** readout

**OFF-FRAME:** a statistical channel test. It resolves a matched-filter statistic at the true
order; it does not carry a family.

**Carrier:** software_orbit
**Hardware dependency:** none (host CPU)

---

## 1. Why this run exists

The Gemini 4 Neon consultation proposed a public phase that breaks the `d <-> N-d` symmetry
before the projection: `z = exp(2 pi i (k y + c y^-1)/N)` with `y = a^x mod N`. The inverse
term populates the quadrature directly, which the E199/E200 even lifts did not. E218 tests the
channel at small N and at 24-bit semiprimes with `M = (log2 N)^3`.

## 2. The test

For each N: draw `M` public exponents `x`, form `y = a^x mod N`, `y^-1 mod N`, and the phase
`z`; compute the matched filter at the true order `r`:

```text
S = mean_j z_j exp(-2 pi i x_j / r)
```

The null shuffles the `z` values across the fixed `x` (the same permutation null as a random
permutation on `Z_N^*`), 2000 draws at small N and 1000 at 24 bits. The z-score and p-value
are against that null. The construction contains no order; `inspect.getsource(construct)`
checks it.

## 3. The measurement

```text
N        r        M      M/r     |S|      null             z      p       ImVar  even
15       4        64     16.00   0.6939   0.1165+-0.0585   +9.87  0.0005  0.861  0.832
21       6        125    20.83   0.1181   0.0851+-0.0447   +0.74  0.2339  0.633  1.154
35       12       216    18.00   0.2346   0.0594+-0.0317   +5.52  0.0005  0.314  1.199
77       30       343    11.43   0.1377   0.0482+-0.0248   +3.61  0.0015  0.370  1.387
143      60       512    8.53    0.1591   0.0394+-0.0213   +5.63  0.0005  0.479  1.319
323      72       729    10.12   0.1714   0.0325+-0.0172   +8.06  0.0005  0.528  1.285
16777207 2794836  13824  0.0049  0.00468  0.00752+-0.00384 -0.74  0.7463  0.497  1.271
16744463 8368140  13824  0.0017  0.00238  0.00753+-0.00406 -1.27  0.9151  0.498  1.268
```

The small-N channel is live in 5 of 6 cases: `N=15,35,77,143,323` at `z` 3.61 to 9.87 and
`p <= 0.0015`; `N=21` is null at `z=0.74`. The 24-bit semiprimes `16777207 = 4093x4099` and
`16744463 = 4091x4093` are null at `z=-0.74` and `z=-1.27`, `p=0.746` and `p=0.915`. The phase
is not even (mean `|z-zneg|` 0.83 to 1.39); the quadrature is populated (ImVar 0.31 to 0.86).

## 4. What it means

The Kloosterman phase is a new public quadrature channel. Unlike the E199/E200 even lifts, it
carries a matched-filter signal at the true order when `M > r`. The signal is the finite-sample
estimator of the `1/r` coefficient: its SNR scales as `sqrt(M/r)`. At 24 bits with
`M = (log2 N)^3` and `M/r < 0.01`, the channel is null. The 24-bit null is the scaling
falsifier: the channel does not cross the access wall.

The channel is the `O(r)` readout, not a `poly(log N)` route. The matching filter uses the true
`r`; a blind scan over `r` costs `O(N)`, and the signal needs `M > r` samples. The Neon
representation/access argument is confirmed by the data: the parity is repairable, the access
is not.

Verdict: `KLOOSTERMAN_SMALL_N_LIVE_24BIT_NULL`.

## 5. Checks

```text
PASS  7/7
```

The checks cover the no-order construction, the non-even phase, the populated quadrature, the
small-N live channel, the 24-bit null, the `M/r` scaling split, and the no-jackpot clause.

## Next step

The blind readout: scan candidate orders `r'` for the Kloosterman peak without the true `r`,
and measure the scan cost against N. The small-N scan is trivial; the 24-bit scan is
`O(N M)`.

```text
carrier: software_orbit
geometry: the Kloosterman matched filter scanned over candidate orders; the peak at the true r; the scan cost O(N M)
tape-native loop: (N,a,M) -> z -> scan r' -> peak -> null
repro: python3 experiments/E219_kloosterman_blind.py (planned)
hardware dependency: none
```

No jackpot.
