# Primon 252 · A smaller stencil exists

**Verification addendum · 2026-12-16 · source revision `3d3d4794f`**

The [Wave 35B study](compass_primon252_planck_l1_stencil_and_norm37_transfer.py)
overstates the minimum noise amplification for its local calibration.
The [original record](compass_primon252_planck_l1_stencil_and_norm37_transfer_results.json)
still describes the run. **Whether levels 48 and 57 can pass with zero added
precision bits remains open.**

| Channel | Original 30-step IRLS, reproduced | Local minimum, rounded | Nonzero sites |
|---|---:|---:|---:|
| 5 | 74.330200 | 73.167568 | 3 |
| 25 | 674.556479 | 663.750815 | 5 |

The introduction also says 676.6. The calculation reproduces the JSON
figure of 674.56 after rounding. Neither figure is a lower bound.

## What the witnesses establish

Use the same 1,535 sites, local support mask and signed target gain as
[the original calibration](compass_primon252_planck_l1_stencil_and_norm37_transfer.py#L263).
Let $H$ be the local cosine matrix and $b$ the gain times the target unit
vector. We minimize $\|w\|_1$ subject to $H^T w=b$. Iteratively reweighted
least squares (IRLS) supplies a candidate. A feasible candidate alone gives
an upper bound on the minimum.

A numerical linear program identified a small set of signed sites. The
[checker](verify_primon252_l1.py) reconstructs their weights and a dual vector
$y$ by exact rational elimination. It checks the equalities above, all
1,535 inequalities $|(Hy)_i|\leq1$, and $b^T y=\|w\|_1$. For any feasible
$u$, $b^T y=u^T Hy\leq\|u\|_1$, so equality proves optimality. Exactness
applies to the binary64 (double-precision) matrix and gain generated on replay. This does not
certify ideal real-valued trigonometry. Library and CPU rounding may vary.
Replay checks both table columns to six decimal places and stops on drift.

Run `python -B verify_primon252_l1.py` from this directory with NumPy.
The checker reads no grading labels and writes no measurements.

## What would decide the two levels

The local objective omits off-band leakage, quantization and the coupled
gap calculation. The [scorer](compass_primon252_planck_l1_stencil_and_norm37_transfer.py#L179)
combines two stencils before bounding error. Optimizing one norm cannot
settle that joint problem. Test a frozen design under the original 9.5 ppm
budget and full scoring rules. A passing design would demonstrate feasibility.
An impossibility result would need a bound covering the whole admissible
family. No change to the archived Planck-taper measurements follows from
this check.
