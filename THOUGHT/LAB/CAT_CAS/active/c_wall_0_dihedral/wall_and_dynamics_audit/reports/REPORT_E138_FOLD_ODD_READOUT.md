# E138 - the half-frequency fold-odd readout

**Prereg:** `goals/PREREG_E138_FOLD_ODD_READOUT.md` (amended in place 2026-12-02)
**Code:** `experiments/E138_fold_odd.py`
**Run:** `experiments/E138_run.txt`
**Data:** `experiments/E138_fold_odd.json`

**Frame:** readout, OFF-FRAME. Closes a re-encoding candidate; wall measurement.

---

## 1. The candidate

The even cosine `cos(2 pi d/N)` is invariant under the dihedral fold `d -> N-d`. The
half-frequency cosine `cos(pi d/N)` is odd under the same fold:

```text
cos(pi (N-d)/N) = cos(pi - pi d/N) = -cos(pi d/N).
```

So the orientation bit is present in a *real-valued* half-frequency observable. The
question: does that oddness give a different or cheaper period signal?

## 2. The measurement

Four toy orders, `M = 4r` samples, autocorrelation and DFT:

```text
N=413   r=174  M=696   even_C_r=0.750 half_C_r=0.750 half_peak=174 spread=1.14 null=-0.025
N=901   r=104  M=416   even_C_r=0.750 half_C_r=0.750 half_peak=104 spread=1.20 null=-0.025
N=1717  r=200  M=800   even_C_r=0.750 half_C_r=0.750 half_peak=200 spread=1.60 null=-0.024
N=10403 r=5100 M=20400 even_C_r=0.750 half_C_r=0.750 half_peak=5100 spread=1.03 null=-0.001
```

Checks 6/6:

```text
PASS C1 the even cosine is invariant under the fold
PASS C2 the half cosine is odd under the fold
PASS C3 both signals are r-periodic in x
PASS C4 both autocorrelations peak at lag r
PASS C5 the half cosine peaks at multiples of M/r but is not an equal-magnitude comb
PASS C6 the sample cost is M = 4r (O(r), not poly)
```

The shuffled null has no peak at `r` (|C| <= 0.025).

## 3. The correction

The prereg predicted the half DFT would be DC-dominated. **That is wrong as stated.**
The complex half signal `e^{i pi d/N}` has a DC ratio of 3.7-19.8, not uniformly above
4, and the real cosine splits into conjugate frequencies. The prereg is amended in
place: the measured statement is that the half cosine is `r`-periodic (peaks at
multiples of `M/r`) but not an equal-magnitude comb.

## 4. Why the bit does not help

The fold `d -> N-d` is a **value** symmetry, not a time shift. The period `r` is a
**time** symmetry of `x -> a^x mod N`. An observable that is odd under the value fold
need not have a different time period, and it does not: the half cosine is still
`r`-periodic, and its autocorrelation peaks at exactly the same lag `r` as the even
cosine.

The orientation bit is real: the half cosine flips sign under `d -> N-d`. But it is not
order-bearing. Reading it costs `M = 4r` samples, the same `O(r)` scale as the even
signal. The half-frequency re-encoding does not cross the wall.

The bit lives in the **amplitude phase** of the standard signal. A probability-only
substrate cannot read it (the probabilities are even), and a phase-resolving substrate
can read the standard amplitude without any half-frequency doubling. That is the open
hardware question (E119, E121-E124), not a classical re-encoding.

## 5. The wall

```text
1  the half cosine is odd under the fold but still r-periodic.
2  both autocorrelations peak at lag r; the null is flat.
3  the half signal is not a clean equal-magnitude comb; the DC prediction is withdrawn.
4  the fold is a value symmetry, not a time shift; the bit is not order-bearing.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
