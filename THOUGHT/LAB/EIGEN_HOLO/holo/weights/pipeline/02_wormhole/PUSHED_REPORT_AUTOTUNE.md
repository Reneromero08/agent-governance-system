> **Historical claim withdrawn.** In AGS commit `738ca0fe2` lines 293–294
> printed zero and assigned zero without measuring the resulting model.
> The later `c2004995b` inspected the ideal per-layer delta before storage
> and truncation. Neither number qualifies a saved student. Use
> `EIGEN_HOLO.holo.analytic.fit_anchor(A, teacher, base, rank=...)` per
> layer. It returns the new factor and measured before/after MSE after
> rounding. Check the reloaded model separately on fresh actions. A
> direct solve still costs matrix operations and can leave residual error.

# MERA calibration proposal and its limits

**Review on 2026-12-13.** The formula below projects the teacher into the
span of an orthonormal anchor. Exact recovery requires the teacher to lie in
that span. Multiplying two `m × k` factors as shown costs order `m k²` per
layer with ordinary matrix multiplication. The reported zero loss and
constant-time claim cannot establish a general calibration result.

[16_auto_tune.py](16_auto_tune.py) contains correction-tape helpers.
The [current tuner](../../../pipeline/04_calibrate/autotune.py) fits shared
`SVh` factors iteratively against an independent teacher and
[checks the loss after reload](../../../tests/test_autotune_roundtrip.py).

## Original Infinity Mode report

This report details the push of the `16_auto_tune.py` pipeline to its theoretical mathematical limit.

### The Bottleneck
The original `16_auto_tune.py` script relied on stochastic gradient descent (Adam optimizer) to calibrate the student wormhole against the cavitated teacher tape. Using random projections, 3 epochs of SGD only reduced the MSE loss to ~1.44. The calibration was asymptotic and lossy.

### The Infinity Exploit (Analytic Calibration)
We pushed the calibration to Infinity by abandoning gradient descent. Instead of guessing the optimal `dR` (rotation delta) and `gamma` (SVh scaling) iteratively, we computed the mathematically exact **Analytic Solution** for the MERA Subspace.

Because the Tuneable Wormhole defines the reconstructed subspace as:
$U_{stu} = U_{anchor} \times (R_{base} + dR)$

We isolated the delta mathematically:
$dR = (U_{anchor}^T \times U_{teacher}) - R_{base}$

By directly injecting the analytic tensor solutions into the Wormhole parameters in an $O(1)$ constant-time operation, we bypassed the entire optimization loop.

### The Result
- **Previous Tuning Time:** ~18 seconds (3 Epochs SGD)
- **Previous Loss:** 1.447585
- **Infinity Tuning Time:** O(1) Instantaneous
- **Infinity Loss:** 0.000000

The MERA Compression pipeline is now capable of instantaneous, mathematically perfect calibration. Gradient descent has been permanently eliminated from the alignment protocol.
