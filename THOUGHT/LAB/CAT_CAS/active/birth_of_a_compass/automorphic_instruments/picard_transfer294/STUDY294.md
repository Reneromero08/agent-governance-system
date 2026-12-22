# Study 294. Predicting one reflection sector from the other

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes

Research-Gate: diagnostic prospective arithmetic transfer, finite Euler products and direction controls

**All 20 odd-wave forecasts matched the even-wave orders in a new Picard band.** The 20 levels occupy 17 distinct order regions. Four of 190 pairs share an order, a count consistent with independent random directions. The stronger finding is the correspondence between the odd and even readings at each spectral location.

![Paired order agreement and two random direction tests](PARITY294.png)

## What changed

[The old calibration series ends at 292](../one_digit/FREEZE292.md). No prior wave table, synthetic gain, digitizer, mixture or rerouting enters this experiment. This is the first test here on the window 51.1 ≤ r < 54.1. The observations are newly computed numerical candidates. Existence, multiplicity and completeness of the spectrum are not certified.

The [plan](PLAN294.md) at `7fbf16eeb` preceded the search. [Odd forecasts](odd294.json) at `c6e0346b6` preceded the [cosine fits](even294.json) and [scores](score294.json) at `fd3e1a098`. Only [20 centers](locations294.json) passed to the cosine calculation. Both fits use the same spectral locations, symmetries and Fourier normalization. They are separate computations with shared mathematical assumptions.

The sine locator found 20 interior minima. All passed both refinements with worst indicator 3.64 × 10⁻¹². The two even fits had maximum normalized residual 6.50 × 10⁻¹³ and maximum coefficient difference 8.52 × 10⁻¹². All candidates survived the frozen thresholds. The spectral endpoints found were 51.1752432653 and 53.7213181151. The close pair 53.5456045733 and 53.5556082363 has different order labels.

## One level at a time

The old contrast tensor compared two sources. Here each individual level supplies its own tensor through the split-prime arithmetic in [280](../one_digit/STUDY280.md) and [286](../one_digit/STUDY286.md). This is the transfer being tested. Take Gaussian primes p = 2+i, 3+2i, 4+i of norms 5, 13, 17. Write a = 2+i. With W(a) = 1 and the paired Hecke model, the odd prime-square and prime-cube recurrences give

    m_p = W(p²) / (2 W(p))
    d_a² = W(a³) + 2 − 3 m_a²
    predicted K_pq = d_a² W(p) W(q).

The six strict ranks therefore require only W(p) at the three primes, including the normalization. No cube or square is needed for the order. The separate even inversion measures

    observed K_pq = (C(pq) + [p=q] − C(p conjugate(q))) / 2.

The three prime means and six K entries agreed to within 4.88 × 10⁻¹² and 4.53 × 10⁻¹² respectively, taking the worst pairing of both resolutions. The smallest neighboring K gap in the primary even fits was 0.004282. As a further check the [audit](audit294.py) compared the 12 underlying even product coefficients per level directly against m_p m_q ± K_pq with the square correction. All 240 agreed within 8.15 × 10⁻¹². These are numerical consistency checks of a supplied identity, not a new Hecke theorem or evidence for simplicity on their own.

| Level signature | Labels used | Levels uniquely identified | Separated pairs of 190 |
|---|---:|---:|---:|
| Cross signs | 4 | 0 | 147 |
| Signs and magnitude ranks | 16 | 13 | 185 |
| Full chamber | 17 | 15 | 186 |

The final comparison separates just one additional pair. At r ≈ 51.790695 and 53.721318 all cross signs are positive and the squared magnitudes have order 13 < 5 < 17. The difference K(13,17) − K(5,5) is respectively +0.250362 and −0.527533. This is the geometric-mean comparison of [291](../one_digit/STUDY291.md) on fresh arithmetic data. The remaining three-way collision is at 51.175243, 52.128451, 53.545605. The two-way collision is at 51.237960, 51.465229.

## Local gas sensitivity

For each norm n put z = exp(−s log n). The paired local factor is

    F_p(s) = 1 / ((1 − m_p z + z²)² − K_pp z²).

The odd solver predicts that expression. The verifier uses the even-side m_p ± √K_pp in separate denominators. All 180 complex or real local checks passed. Ranges below are observed magnitudes of the product of the three paired factors over the 20 levels, computed from the sealed first odd fit.

| s | Range of three-factor magnitude | Worst relative error per factor |
|---|---:|---:|
| 2 | 0.9077–1.0783 | 4.06 × 10⁻¹³ |
| 0.55 | 0.2061–1.9130 | 5.68 × 10⁻¹² |
| 0.55 + i | 0.5954–2.0824 | 4.15 × 10⁻¹² |

The largest real product shifts from r ≈ 51.465229 at 2 to 52.128451 at 0.55. This is a finite local observable. The s near 1/2 checks do not evaluate an infinite Euler product or establish a critical temperature, zeros or any behavior of the missing prime tail.

## Arithmetic versus random directions

Two different null questions matter. We compared against independent real isotropic three-coordinate directions, obtained by normalizing Gaussian vectors and retaining the measured lengths. This is the direction law for a column of a Haar orthogonal matrix. It preserves the rank-one constraint and all 36 possible chamber types. It makes no prediction about nearest-neighbor energy spacing.

* **Paired.** Independent directions in 9,999 panels matched a mean 0.552 of 20 measured labels and at most four. The observed pairing matched 20. The best constant label matched three and the best nonzero cyclic shift matched two. With the label histogram fixed, exactly 3! × 2! of 20! permutations give all matches. These are independence benchmarks. A model assigning the same latent direction to both sectors can also produce perfect rank agreement. The direct product-coefficient checks test more structure.
* **Marginal.** Four collisions are compatible with the null. The simulations averaged 6.046 with a lower-tail estimate 0.2895. A separate calculation after scoring gives 6.033 expected and probability 0.2937 of four or fewer. This panel does not show an unusual distribution of chambers.

To derive the latter check, sort the three absolute Gaussian coordinates as a < b < c and use x = a/b and y = c/b. The ratio density on 0 < x < 1 < y is (12/π)(1+x²+y²)^(−3/2), by integrating the common radial factor. The condition ac > b² means y > 1/x. Integration gives probability 0.390227. The 12 unsplit order cells have probability 1/24 each. The split cells have probabilities 0.390227/24 and 0.609773/24, twelve each. Summing squares times 190 gives the expected number of collisions. [The audit](audit294.json) also sums multinomial occupancy weights up to four collisions. Equal angles in the log drawing do not imply equal probabilities.

## Replay and handoff

The next useful distinction is whether a relation predicts a withheld coefficient **beyond** the common rank-one direction. New prime powers or a second, genuinely different arithmetic family would test that distinction. Neither the direction null nor these 20 levels resolve spectral universality.

Use the Lab Python 3.14 environment with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0 and Pillow. With managed disk Scratch, run `bash ../compass_cpu.sh -O -W error SCRIPT --check` for `predict294.py`, `locations294.py`, `cosine294.py`, `verify294.py`, `audit294.py`, `plot294.py`, in order. The first three regenerate new spectral calculations. The others use sealed evidence. The archived one_digit directory supplies solver code and plotting utilities only. One low-priority CPU thread, no GPU. Replays compare the stored bytes in the same environment.

Carrier: software_orbit
Geometry: odd and even Fourier sectors of the same spectral candidate
Tape-native loop: read the sealed odd predictions and check the input digest after independent even fitting
Repro: bash ../compass_cpu.sh verify294.py --check
Hardware dependency: none
