# E119 - the orientation-bit no-go and the quadrature re-encoding test

**Prereg:** `goals/PREREG_E119_ORIENTATION_NO_GO.md`
**Code:** `experiments/E119_orientation.py`
**Run:** `experiments/E119_run.txt`
**Data:** `experiments/E119_orientation.json`

**Frame:** readout, OFF-FRAME. Measures the 50.14 encoding wall.

---

## 1. The run

```text
n=8   N=256   M=384  llr_max 2.8e-12  sym_max 1.4e-13  even_sign 0.500  sine_sign 1.000  complex 1.000
n=10  N=1024  M=480  llr_max 1.2e-11  sym_max 5.7e-13  even_sign 0.495  sine_sign 1.000  complex 1.000
n=12  N=4096  M=576  llr_max 4.3e-11  sym_max 2.3e-12  even_sign 0.495  sine_sign 1.000  complex 1.000

even-feature classifiers, held-out accuracy:
  linear 0.555 / 0.555 / 0.475
  poly2 0.510 / 0.455 / 0.540
  rff   0.535 / 0.450 / 0.485
```

Checks 6/6:

```text
PASS C1 the cosine likelihood ratio d vs N-d is zero (<1e-9)
PASS C2 the per-sample cosine symmetry is exact (<1e-9)
PASS C3 the even-feature classifiers are at chance (0.40-0.60)
PASS C4 the even-data quadrature at the ideal peak is at chance (0.40-0.60)
PASS C5 the sine-channel quadrature at the ideal peak orients (>0.90)
PASS C6 the complex phase oracle recovers d exactly
```

## 2. The no-go

The 50.14 oracle returns `b = +1` with `p = (1 + cos(2 pi k d / N))/2`, else `-1`. Since

```text
cos(2 pi k (N-d)/N) = cos(2 pi k d / N),
```

the likelihood is exactly invariant under `d -> N-d`. The orientation bit is therefore
information-absent: the posterior is symmetric, and any estimator of the bit, any
feature map, any lift, and any adaptive policy has Bayes accuracy 1/2. The measured
`llr_max` is `4e-11` (float roundoff of an analytic zero) and the even-feature
classifiers sit at 0.45-0.56. The even data's quadrature statistic at the ideal peak is
also at chance (0.495-0.500). Products of even functions are even, so no re-encoding of
the even data can synthesize the odd component.

## 3. The quadrature control

The same statistic on the sine channel (`p = (1 + sin(2 pi k d / N))/2`) orients at
1.000, and the complex phase oracle `e^{2 pi i k d / N}` recovers `d` exactly (1.000).
The information is in the odd channel; it is simply not in the public cosine data.

## 4. The answer to the AGENTS.md question

> Can the 50.14 construction be re-encoded so a phase-resolving substrate reaches the
> quadrature channel in polynomial shots, or is the dihedral fold genuine bedrock?

No re-encoding of the public even data can reach the quadrature: the orientation bit is
not merely non-separable, it is information-absent (E119, exact likelihood invariance).
The success criterion (a candidate re-encoding with poly(log N) quadrature synthesis
that survives the even-only perceptron control) is not met, and cannot be met by any
function of the even data. The failure is stronger than the `2^Omega(sqrt n)` branch for
the orientation bit: that bit costs nothing to compute once the odd channel is present,
and is impossible without it.

The magnitude `d` is a different matter. E63/E64 recover the 50.14 fixed point
`d` up to reflection in `O(log N)` queries on a tunable-frequency cosine oracle; E119
does not change that. The reflection (orientation) is the only part that needs the
quadrature. So the fold is bedrock for the orientation bit of the even encoding; a
phase-resolving substrate crosses it only by supplying a new observable (the sine or the
complex phase), not by re-encoding the public data.

## 5. The r-free sampler lower bound (conditional)

For the E116 order-finding line, let `A_q(y)` be the work-state amplitude after `q`
steps. The state is supported on the orbit `O = {a^j mod N}`, and `A_q(y)` is the
coefficient of the subset-sum generating function at the exponent
`j = log_a y mod N`. Evaluating `A_q(y)` for arbitrary `y` in `poly(log N)` time yields
the discrete log of `y`. Under the standard dlog hardness assumption for `(Z/N)^*`, no
`poly(log N)`-size circuit evaluates `A_q` on `O`. Hence an r-free exact statevector
sampler with `poly(log N)` resources would break dlog. This is a conditional reduction,
not an unconditional lower bound.

The numerical evidence is E116-E118: the r-free sampler is `O(N)`; the compact
eigenbasis form needs `r` and its observable is `Theta(r)`; the CRT factorization fails.
The two results line up: the missing object in both cases is the phase, and the public
even data does not contain it.

## 6. The wall

```text
1  the 50.14 orientation bit is information-absent from the even data (exact).
2  the quadrature channel orients, but it is a new physical observable, not a re-encoding.
3  the r-free order sampler is O(N); a poly(log N) one would break dlog (conditional).
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
