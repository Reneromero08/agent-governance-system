# PREREG E157 - the blind control-size and phase-source sampling null

**Status:** declared before the first E157 run. E156 compressed the orbit state for a
small-order public base but used the known `r` as the continued-fraction bound. E157
removes that shortcut.

**Frame:** bridge. It carries the family `r=64/256/1024`, the control-size and
control-sample curves, and the random-base null.
**Carrier:** catalytic_tape
**Geometry:** the phase-source control prefix and the K>=r threshold
**Repro:** python3 experiments/E157_phase_source_null.py
**Hardware dependency:** none

**Hypothesis:** the QPE phase source needs a control register or a phase-source sample
at least as large as the order `r`. With the blind bound `limit_denominator(M)` for a
control prefix of size `M`, or `limit_denominator(K)` for a control sample of size `K`:

```text
M < r     recovery fails
M >= r    recovery passes
K < r     recovery fails
K >= r    recovery passes
M = 2r    the E156 full-orbit case passes
```

The random base has `r ~ lambda ~ 2^2038`, so the required control/sample size is
exponential; the small-order cases need at most `M=4096` or `K=2048`.

## The object

```text
N:          2048-bit semiprime, p = q = 1 mod 1024 (the E156 instance)
lambda:     lcm(p-1, q-1), 2038 bits
r:          64, 256, 1024; a has exact order r
control:    prefix M = 2^T, T = 4..12
            or a random sample K of the full M = 2r control register
state:      psi[x, x mod r] = 1/sqrt(M) on the prefix, or 1/sqrt(K) on the sample
recovery:   blind continued fraction with bound M (prefix) or K (sample),
            minimal-order reduction; no known-r denominator
null:       the random-base orbit is lambda ~ 2^2038; the required M/K is exponential
```

The sample is the **phase-source control register**, not the work-register orbit values.
Sampling only the orbit values while keeping the full control register does not remove
the phase source; it was the prototype confound and is not the E157 test.

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  each base has exact order r.
T3  control-size prefix recovery fails for every M < r.
T4  control-size prefix recovery passes for every M >= r.
T5  the E156 full-orbit case M=2r passes.
T6  control-sample recovery fails for every K < r (at most 1/20).
T7  control-sample recovery passes for every K >= r (at least 18/20).
T8  the blind recovery uses limit_denominator(M) or (K), not r.
T9  the random-base null is 2038 bits; the required control/sample is ~2^2038.
T10 the small-order state cap is at most 2^22 amplitudes.
```

## Kill controls

The prefix and sample below `r` are the nulls; the E156 full orbit is the positive
control; the random-base `lambda` is the work-scaling null. A pass means the phase
source is not compressible below the order with the blind bound. It does not break a
random RSA instance.
