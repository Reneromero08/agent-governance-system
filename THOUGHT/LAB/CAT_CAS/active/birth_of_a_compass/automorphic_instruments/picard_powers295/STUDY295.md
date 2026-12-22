# Study 295. From square-free products to the prime-power tower

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation

Research-Gate: diagnostic fixed arithmetic forecast, conditional random controls and a post-trial numerical Mellin check

**All 120 withheld even coefficients matched the square-free odd forecasts** on 15 new numerical Picard candidates. Worst error 2.24 × 10⁻⁹ against a frozen 10⁻⁵ tolerance. A constrained random rotation broke agreement. Random local weights satisfying the Hecke law also passed. The result distinguishes a recurrence from random orientation. It leaves the distribution of the weights open.

![Held-out power predictions, random controls and the spatial transform](POWERS295.png)

## Protocol and provenance

[Protocol](PLAN295.md) committed at `a3e238e89`. [Odd predictions](odd295.json), [locations](centers295.json) and reader code committed at `73690f631` before any even computation. [Even data](even295.json) and [score](score295.json) at `e80dfaea6`. The later spatial Hecke check below is separate from the frozen forecast. This study uses new data only, with no added gains, digitization or level mixtures.

The sine search found 15 minima on 54.15 ≤ r < 56.15. All passed both refinements. The endpoints found were 54.2582126178 and 56.0012642008. The largest odd check was 8.35 × 10⁻¹², even solve residual 1.67 × 10⁻¹², and even target spread between resolutions 2.30 × 10⁻⁹. These are consistency checks. The grid does not certify spectral completeness or existence.

Only the centers and public conventions cross to the [cosine reader](cosine295.py). It fits two continuous wave expansions with no Hecke recurrence. It measures five targets per level in the fitted basis and three beyond both radii by quadrature of the folded wave. The latter 45 checks include the cube at norm 17 whose frequency radius exceeds 70. The two parity sectors share spectral locations and mathematical hypotheses. No old coefficient table was loaded.

## The invariant

The [294 predictor](../picard_transfer294/STUDY294.md) used prime squares and one cube. Here the [Compass predictor](predict295.py) takes 11 odd coefficients only. They are the three primes a = 2+i, b = 3+2i, c = 4+i, four products of two different primes and four products of three different primes. Bars denote conjugation. All inputs are square-free. The underlying eigenfunction solve uses a full truncated odd basis. Its internal coefficients are distinct from the held-out even targets. This is a test of supplied formulas, with no learned weights.

Write the two local branch values as m_p ± d_p and normalize W(p) = d_p/d_a. In the paired Hecke model of [273](../one_digit/STUDY273.md) and [286](../one_digit/STUDY286.md), let b+ = b and b− = conjugate(b), likewise for c. For signs u,v the odd coefficient is

    W(a b_u c_v) = m_b m_c + u W(b) m_a m_c + v W(c) m_a m_b + uv d_b d_c.

Taking the mixed difference eliminates every term except the last one. This recovers the scale left undetermined by the three normalized prime amplitudes.

    d_a² = (W(++ ) − W(+-) − W(-+) + W(--)) / (4 W(b) W(c))
    m_b = (W(ab) + W(a conjugate(b))) / 2
    m_a = (W(ab) − W(a conjugate(b))) / (2 W(b))

Use c for the third mean and as a check on m_a. The two estimates of m_a agree within 1.87 × 10⁻¹². No singular denominator occurred. A common reversal of all d leaves every even prediction intact. Once the scale and means are known, a single recurrence supplies each tower.

    H_0(x) = 1, H_1(x) = x, H_{k+1}(x) = x H_k(x) − H_{k−1}(x)
    C(p^k) = (H_k(m_p + d_p) + H_k(m_p − d_p)) / 2

| Prime norm | Exponent | Passed | Maximum absolute error across both resolutions on each side |
|---:|---:|---:|---:|
| 5 | 2 | 15/15 | 6.29 × 10⁻¹⁰ |
| 13 | 2 | 15/15 | 9.06 × 10⁻¹² |
| 17 | 2 | 15/15 | 7.38 × 10⁻¹² |
| 5 | 3 | 15/15 | 2.47 × 10⁻¹⁰ |
| 13 | 3 | 15/15 | 2.69 × 10⁻¹¹ |
| 17 | 3 | 15/15 | 1.90 × 10⁻¹¹ |
| 5 | 4 | 15/15 | 2.24 × 10⁻⁹ |
| 5 | 5 | 15/15 | 7.70 × 10⁻¹⁰ |

## Which random model fails?

The [Compass board observation](../../../../../_refactor/handoffs/COMPASS-20261222013552.md) about simple interpolation motivated explicit baselines. On the primary fits, plain powers without Hecke subtraction, the recurrence on the mean alone, the recurrence on the measured even prime alone, and the zero predictor each scored 0/120. Direct expansion of the paired polynomials also achieved 120/120. It is mathematically equivalent. The experiment gives no competitive advantage over that direct calculation.

[Random controls](controls295.py) use seed 295 and the six square and cube targets per candidate. The statistic is the sum of squared errors over one panel of 90 values. The 15 levels are the sampling units.

* **Conditional rotation.** Freeze odd inputs and predictions. Apply the same random orthogonal map to the square and cube vectors at each level, fixing its measured prime vector. This preserves the Gram matrix of all three vectors within 4.45 × 10⁻¹⁵. The actual loss was 4.54 × 10⁻¹⁹. The smallest of 9,999 rotation losses was 16.04 and the median was 59.25. The one-sided Monte Carlo rank with the observed panel included is 1/10,000. Thus lower-order alignments and lengths alone do not explain the coordinate-specific match.
* **Random weights with arithmetic.** Draw independent Haar SU(2) traces as twice the first coordinate of a uniform unit quaternion. Multiply branch values to obtain the square-free signals. Separately build squares and cubes by their branch polynomials. All 9,999 panels also obeyed the forecast (maximum loss 3.96 × 10⁻¹⁸). This is a positive algebra control. The observed second moment of the 90 inferred local traces was 1.127. The simulated central 95% range was 0.797 to 1.212, with upper-tail fraction 0.1203. This statistic does not distinguish the observed weights from that local ensemble.

The rotation test addresses alignment conditional on a particular Gram matrix. Neither control tests eigenvalue spacings. A random law for prime values can coexist with exact arithmetic constraints on powers. The five powers at a single prime are not five independent draws.

## Toward an infinite L-function

**Local.** At s = 0.55+i put z = N(p)^(−s). Each of the 90 inferred branch weights x was inside [−2,2]. The two roots of t²−xt+1 then have modulus one. Expanding the two geometric series bounds |H_k| by k+1. The local sum is 1/(1−xz+z²). After k = 0 through 31 the tail is bounded by |z|³²(33−32|z|)/(1−|z|)². All 90 finite checks agreed within this bound plus 2 × 10⁻¹⁴ floating allowance. This controls the infinite power tower at each modeled prime. The product over all primes is a separate question.

**Global.** The [even reader](cosine295.py) also integrates the wave on its inversion axis. With unit Fourier coefficient one, write F(y) for the even wave at horizontal coordinate zero including the numerical scale exp(πr/2). Under the automorphic inversion F(y)=F(1/y) and cusp decay, define

    M(s) = integral from 1 to infinity of F(y) [y^(2s−1)+y^(1−2s)] dy/y.
    L(s) = M(s) π^(2s) exp(−πr/2) / [Γ(s+ir/2) Γ(s−ir/2)].

In the absolute convergence region, integrating y K_ir(2π|m|y) term by term gives the two gamma factors and a factor 1/4 per nonzero Gaussian integer. Four associates represent one ideal. In the paired model the two branches give the same untwisted sum after conjugation. The folded integral supplies the conditional continuation without multiplying primes in the critical strip.

Both numerical fits used height through 20, 256 or 384 log-height nodes and the inherited scaled Bessel approximation with argument cutoff 120. At s = 4 the two values differed by at most 9.28 × 10⁻¹³ and the radius-16 direct Dirichlet partial sum differed by at most 3.21 × 10⁻⁹. For comparison, assuming |C(m)| ≤ |m|³, omitted max-coordinate shells j ≥ 12 have at most 8j lattice points each, giving an absolute tail at most 2 Σ j⁻⁴ ≤ 2/(3·11³). This loose conditional estimate is not a numerical error bar. At s = 1/2+i the two Mellin values differed by at most 4.73 × 10⁻¹¹. Agreement of two truncations does not rigorously enclose the infinite function.

### Post-trial spatial check at s = 1/2+i

We [applied the square Hecke operator](bridge295.py) directly to the spatial field. With p = 2+i, the axis sum for T_p²−I is

    [F(5y) + Σ_{u mod p} ψ(u/p,y) + Σ_{v mod p²} ψ(v/p²,y/5)] / 5.

There are 1 + 5 + 25 terms per height. The representatives are ordinary integers 0 to 4 and 0 to 24. Expanding the two prime operations produces an extra identity term which the subtraction cancels. On the inversion axis the odd component vanishes, so this sum should be C(p²) F(y). The implementation never uses that prediction to construct the sum. It uses 224 log-height nodes and a fresh evaluation of the second even fit. Only after integration does it open the forecasts. Across all 15 cases the resulting normalized Mellin value differed from the predicted C(p²)L(s) by at most 7.17 × 10⁻¹⁰. Omitting the five middle terms gave errors from 0.00374 to 1.31. [Numerical evidence](bridge295.json).

This is a check within the same inversion model. It is neither an independent proof of the functional equation nor a test of zeros. The strongest next check would withhold an entire prime and its multiples. The present square-free inputs already contain each of the three primes.

## Replay

From this directory with managed disk Scratch and the Lab Python environment (NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0 and Pillow), run `bash ../compass_cpu.sh -O -W error SCRIPT --check` separately for `predict295.py`, `cosine295.py`, `verify295.py`, `bridge295.py` and `plot295.py`. Single low-priority CPU thread. The first two steps regenerate the data. No external wave files or synthetic archive experiment are needed.

Carrier: software_orbit
Geometry: odd and even Fourier sectors of the same spectral candidate
Tape-native loop: read the sealed square-free forecasts and check the input digest after independent even fitting
Repro: bash ../compass_cpu.sh verify295.py --check
Hardware dependency: none
