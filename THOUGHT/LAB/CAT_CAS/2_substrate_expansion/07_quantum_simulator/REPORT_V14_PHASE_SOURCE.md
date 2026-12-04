# V14: The Random Phase Source Is a Candidate Generator

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** thirteenth pass; the random phase-gradient source, the V1/V11
  readout, and the desktop/open-source test
- **Claim ceiling:** measured hit rates and cost models. No claim that the
  random source beats the classical `O(sqrt(N))` search; no `P = BQP`, no
  `P = NP`.

## 0. The proposal

Build a virtual phase-gradient source in QEMU V14:

1. Initialize the N-mode Gaussian state with a random phase ramp.
2. Apply the V1 cross-Kerr parity readout and the V11 dual-rail restoration.
3. Run a Monte Carlo over many random phases.
4. Measure the hit rate and compare to the classical `O(sqrt(N))` fallback.

Two sources were tested:

- **S1. Structured linear ramp:** `theta_m = 2*pi*m*k/N` for a random slope
  `k`.
- **S2. General random ramp:** `theta_m ~ Uniform(0, 2*pi)`.

The readout is `p_m = sin(theta_m)`, a Fourier transform, and a peak at `j`
or `N-j`; the candidate factor test is `gcd(a^j - 1, N)`.

## 1. The hit rate

Ten thousand trials per size:

```text
N    p   q  r_p  r_q  hits   frac  E[trials]  struct hit  rand hit
15   3   5    2    4     4 0.2857       3.50      0.5707    0.5706
21   3   7    2    3    10 0.5000       2.00      1.0000    1.0000
35   5   7    4    3    15 0.4412       2.27      0.7065    0.7092
55   5  11    4   10    14 0.2593       3.86      0.5240    0.5158
77   7  11    3   10    28 0.3684       2.71      0.6827    0.6806
91   7  13    3   12    23 0.2556       3.91      0.5083    0.5135
143 11  13   10   12    21 0.1479       6.76      0.2906    0.2886
```

The structured and random sources have the same hit rate. The Fourier peak is
a random candidate; the factor test succeeds at the density of successful
lags. The "hits" column is the number of lags `j` in `[1,N-1]` with
`1 < gcd(a^j - 1, N) < N`. The fraction decreases roughly like `1/sqrt(N)` for
large `N`.

The hit rate is polynomial. The number of trials to the first hit is
`~1/frac`, which is `2-7` for the tested sizes, and `~sqrt(N)` asymptotically.

## 2. The cost

Each trial holds the Gaussian state in `O(N^2)` numbers and reads the peak in
`O(N log N)`. The total cost to first hit is:

```text
N    state O(N^2)  readout O(N logN)  E[trials]  total  classical O(sqrtN)
15            225               58.6       3.50    993                3.9
21            441               92.2       2.00  1,067                4.6
35          1,225              179.5       2.27  3,184                5.9
55          3,025              318.0       3.86 12,894                7.4
77          5,929              482.5       2.71 17,403                8.8
91          8,281              592.2       3.91 34,721                9.5
143        20,449            1,023.9       6.76 145,197               12.0
```

The QEMU total cost is `O(N^2.5)`, worse than the classical `O(sqrt(N))`
sample search by a factor of `N^2`. The Gaussian representation is polynomial,
but each trial is expensive, and the number of trials is still `O(sqrt(N))`.

## 3. Phase noise

For `N=35`, `k=d=3`, the peak is robust to phase noise up to `sigma=0.5`:

```text
sigma   hit rate  peak
0.00      1.0000     3
0.01      1.0000     3
0.05      1.0000     3
0.10      1.0000     3
0.20      1.0000     3
0.50      1.0000     3
```

The peak is robust because the signal is a linear ramp and the noise is
zero-mean. The hit rate is not the bottleneck; the candidate density is.

## 4. The V1/V11 readout

The V1 cross-Kerr parity readout and the V11 dual-rail restoration are
verification steps. They do not change the candidate distribution. The
cross-Kerr is non-Gaussian, so each trial needs a local Fock representation;
the dual-rail restoration is exact algebraically but adds `O(N^2)` state and
`O(N log N)` readout per trial. The factor test is the same `gcd` test.

The QEMU observer is polynomial. The phase source is a candidate generator.
The two are not the same resource.

## 5. The verdict

The user's criterion was: "If the hit rate is polynomial in N, then the
desktop is the lab, and open source is the observer network."

The hit rate is polynomial. The desktop is the lab for the observer. The
open-source network can run the code everywhere. But the algorithm is the
classical random search over lags, and the QEMU representation does not change
the candidate density. The total cost is `O(N^2.5)`, worse than the classical
`O(sqrt(N))` samples.

The random phase source does not create the answer. It samples the same lags
the classical fallback samples. To beat `O(sqrt(N))`, the source must be
biased toward the successful lags, which requires knowing the factors. That is
the data-processing bound.

The frontier is not a bigger QEMU. It is a source that is correlated with `d`
without being given `d`. The random source is not that source.

## 6. Reproduction

```text
python3 exp_v14_phase_source.py
```

NumPy only. Results in `exp_v14_phase_source_results.json`.
