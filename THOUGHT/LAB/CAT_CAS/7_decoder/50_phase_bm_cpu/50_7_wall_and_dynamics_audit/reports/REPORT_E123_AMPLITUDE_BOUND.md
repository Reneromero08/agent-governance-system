# E123 - the amplitude-corrected sieve bound (pairing vs first-label)

**Prereg:** `goals/PREREG_E123_AMPLITUDE_BOUND.md`
**Code:** `experiments/E123_amplitude_bound.py`
**Run:** `experiments/E123_run.txt`
**Data:** `experiments/E123_amplitude_bound.json`

**Frame:** readout, OFF-FRAME. Measures the sieve's amplitude correction.

---

## 1. The run

The standard collimation **pairing rule** (partition each low-bit group into pairs, keep
one difference per pair) with per-copy coefficients and normalization:

```text
n=12 b=2: M=128 label 0.30 amp 7.19e-13 | M=256 label 0.81 amp 2.69e-14
n=12 b=4: M=64  label 0.88 amp 3.66e-07 | M=128 label 1.00 amp 1.38e-07 | M=256 amp 4.85e-08
n=16 b=4: M=64  label 0.13 amp 6.26e-10 | M=128 label 0.85 amp 8.29e-10 | M=256 amp 1.60e-10
n=16 b=7: M=64  label 0.01 amp 0.00e+00 | M=128 label 0.60 amp 5.10e-08 | M=256 amp 2.89e-08
```

Checks 14/14:

```text
PASS the pairing label reaches 0.5 at the label M (all four configs)
PASS the amplitude at that M is <1e-5 (all four configs)
PASS the pairing amplitude decreases from M=128 to 256 (all four configs)
PASS the pairing amplitude at n=16 beats the first-label b=2 by >1e3
PASS the target readout (2^(n-1) -> (-1)^d) is exact
```

## 2. What it means

The pairing rule is the actual collimation pairing, and it is far better than the
first-label rule: at n=16, b=7, M=128 the amplitude is `5.1e-8` versus the first-label
b=2 value `2.6e-18`. But at the label `M_needed` (50% production) the amplitude is still
`1e-7..1e-14`, and it **decreases** as M grows. The label count is the probability that
the target label is present; the amplitude is the post-selected transition probability.
They are not the same object for either rule.

The cited Kuperberg `2^{O(sqrt n)}` is the standard result, and E123 does not re-prove or
overturn it. It corrects the lab's label simulation: the 50.2d `M_needed` and the E121
standard-b extension are combinatorial proxies, not amplitude-1 costs. A full amplitude
verification would need the true Kuperberg combination with the phase kickback and the
repetition count, which this harness does not implement.

## 3. The wall

```text
1  the first-label b=2 anomaly is closed (E122).
2  the pairing rule is better but still amplitude-suppressed at its label M (E123).
3  the label count is a combinatorial proxy, not the quantum probability.
4  the cited Kuperberg 2^O(sqrt n) is not re-proven by the label simulation.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
