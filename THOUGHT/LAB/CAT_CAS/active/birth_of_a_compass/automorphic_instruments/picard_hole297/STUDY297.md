# Study 297. An interior prime from a wave with a hole

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify297.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries

Research-Gate: diagnostic single frozen test of projected automorphy and linear recovery. No optimization or second band.

**17 of 17 numerical Picard candidates passed all registered checks.** Two separate searches found the same 17 locations on 58.25 ≤ r < 60.25. The masked search received no spectral seeds or measured coefficients. It excluded both primes over 29 and all their multiples as fitted variables and as Fourier test rows. From the remaining wave the reader predicted both weights at p = 5 + 2i. The largest absolute error was 1.732 × 10⁻⁸ against 10⁻⁵. Reversal, shifting levels and guessing zero each got 0/17.

![Forecast accuracy and controls](HOLE297.png)

## What changed

[Study 296](../picard_missing296/STUDY296.md) put the prime beyond the fitted basis. Its deleted residue was already zero. Here the omitted prime sits at radius √29 ≈ 5.39 inside radii 26, 27 and 29. Every omitted amplitude is unknown. The public geometry of each omitted basis function remains available. This distinction matters. It lets the reader cancel a known signal shape without knowing how loud it is.

| Stage | Radius | Retained coordinates | Omitted coordinates | Equations after projection |
|---|---:|---:|---:|---:|
| Locate | 26 | 226 | 17 | 550 |
| Refine A | 27 | 243 | 20 | 601 |
| Refine B | 29 | 281 | 23 | 715 |

A nonzero Gaussian frequency is divisible by p or its conjugate precisely when 29 divides its norm. We check both integer divisibility formulas against the norm mask. Reflections and unit rotations cannot reintroduce the omitted modes. Axes and diagonals vanish in this odd sector.

## How information survives

Write x for the retained odd coefficients and u for the missing ones. Testing the inversion equation only at retained frequencies gives

    A(r) x = H(r) u.

A includes the direct and folded terms of retained modes. H contains only folded shapes of the omitted modes. The direct omitted terms are orthogonal to all retained rows on the midpoint grid. The code never fits u during the search. Unknown times a nonzero template cannot simply be set to zero. That naive refit left relative residuals from 0.02238 to 0.42721 across 34 fits.

**First remove dependence on u.** At each height, [geometry297.py](geometry297.py) builds a fixed left projection Q from the public folded templates at 16 Chebyshev nodes spanning the band. It annihilates the sampled span to numerical tolerance, independently at each height. [fit297.py](fit297.py) locates and refines using Q A x ≈ 0 with W(2+i)=1. At the fitted centers the largest entry of Q H was 2.803 × 10⁻¹² across all three designs. The worst relative projected residual was 5.028 × 10⁻¹¹. These residuals concern different equations from the naive refit. Their ratio is not an efficiency metric.

**Then ask a narrower question.** After sealing x and r, [decode297.py](decode297.py) evaluates b = A x at three different heights. Let S select the three oriented odd coordinates at p, pa and p conjugate(a), with a = 2+i. Choose D from the public geometry so D H ≈ S. The forecast is D b. No measurement of u enters this calculation. The three predicted coordinates are outputs.

For an unrestricted finite linear model, S u is determined by H u exactly when every vector killed by H is also killed by S. If this fails, adding that vector to u supplies a counterexample with the same observations. If it holds, S factors through H on its image, so some D satisfies D H = S. This is the usual row-space criterion. It explains why the rank of H alone cannot answer the question.

At radius 29, the [fresh equations](checks297.json) retained **nine singular directions for 23 omitted coordinates** using the frozen absolute cutoff 10⁻¹⁰. All three selected coordinates were recoverable to numerical precision. Across the 102 design and center combinations the largest entrywise error in D H − S was below 1.20 × 10⁻¹⁰ and the largest row norm of D was below 139. The corresponding conditional error bound for b = H u + e is

    max |D b − S u| ≤ max_row_norm(D) ‖e‖₂ + max_entry_abs(D H − S) ‖u‖₁.

This bound does not certify the unknown truncation error. The numerical rank is specific to the chosen threshold. We did not demonstrate exact nonuniqueness among genuine automorphic forms.

## Recovering the pair

Use the paired Hecke convention of [Study 295](../picard_powers295/STUDY295.md) and [Hartnoll and Yang, appendices B and C](https://arxiv.org/pdf/2507.08788#page=33). For a local pair m_q ± d_q, conjugation exchanges the two branches. Fix their global sign by d_a > 0. Then

    m_a = W(a²)/2
    d_a² = W(a³) + 2 − 3m_a²
    m_p = [W(pa) − W(p conjugate(a))]/2
    d_p = d_a W(p).

The anchor and its powers are coprime to 29. W(pa) and W(p conjugate(a)) have a shared offset W(p)m_a and opposite m_p contributions. The mixed mean check missed by at most 1.040 × 10⁻⁸. The reader predicts m_p ± d_p and the three even values m_p and m_p m_a ± d_p d_a.

## Independent grade and controls

[grade297.py](grade297.py) starts again from the interval with an unrestricted contour locator, its own odd refinement and two cosine grids. No center files cross. The largest center difference was 1.017 × 10⁻¹². The full odd solve directly checks the missing coefficients. The cosine reader measures the three even values independently of the recurrence and recovers d_a from C(a²)+1−C(a)² and d_p from the mixed difference. All tests use the common orientation convention.

| Frozen check | Result | Decisive error |
|---|---:|---:|
| Two relative branch weights | 17/17 | worst 1.732 × 10⁻⁸ |
| Three missing odd coefficients | 17/17 | worst 2.656 × 10⁻⁸ |
| Three even predictions | 17/17 | worst 1.630 × 10⁻⁸ |
| Reverse residual rows within each height | 0/17 | best 0.14360 |
| Pair each prediction with the next level | 0/17 | best 0.13043 |
| Zero weights | 0/17 | best 0.12995 |

The full method must pass the worst resolution pairing. Each negative control must miss even on its best pairing. Reversal holds D fixed. It preserves the residual norm while breaking the assignment to test frequencies. Reversing D as well would undo that intervention. Before search, the minimum unit-response change across nine public probes and three designs was 0.8974. At the actual centers it was 0.8995. The least change to either predicted pair in max norm across the 34 fits was 0.14360. See [preflight](geometry297.json), [forecasts](forecast297.json), [answers](answers297.json) and [scores](score297.json).

At the hardest level r ≈ 59.303171892, the higher resolution forecast was (−1.982111730, 1.459563023). The higher resolution even reference gave (−1.982111712, 1.459563038). At s = 1/2+i, z = 29^(−s), the induced product of the two factors 1/(1−xz+z²) differed by at most 7.91 × 10⁻⁹ across the panel. This uses the same weights. It gives no independent measurement of the infinite L-function.

## Provenance and scope

* [Plan](PLAN297.md), public control checks, guard and masked solver at 23174c64f before spectral search. The first Git check rejected punctuation in the research declaration. Public geometry checks ran before the corrected commit and replayed unchanged apart from the plan fingerprint. No spectral objective ran before that commit.
* [Masked coefficients](wave297.json), decoder and independent reference code at 586eb3b09 before decoding. The two fits carry only the 243 or 281 retained addresses.
* Predictions and control evidence at 88e85eb93 before the unmasked solver ran. The [guard](guard297.py) tests a forbidden open in each process. It permits only named Lab files, serializes before allowing output access and records source and data digests. The search reads public geometry data, the decoder reads the sealed wave, and the grader reads no Lab data files. This checks Python file access in the Lab. It is not an OS sandbox.
* OpenCode Go DeepSeek Flash gave text-only protocol and control reviews. I rejected the proposed identification of the two mixed odd products up to sign and checked the branch equations directly. Reversing only the residual was necessary for a live control.

The two searches use distinct methods and no shared answers. They do share the group, conventions, band, grid spacing and some numerical code. Both could miss the same level. This is evidence for a supplied numerical reconstruction on a fresh band. It does not establish spectral completeness, a unique infinite continuation from arbitrary finite data, superiority over a full solve, or autonomous discovery of the Hecke law.

## Replay

Use the repository Python with NumPy 2.5.1, SciPy 1.18.0, python-flint 0.9.0, Pillow 13.0.0 and DejaVu fonts. From this folder with managed disk Scratch, run in order on one low-priority CPU thread.

    bash ../compass_cpu.sh -O -W error geometry297.py --check
    bash ../compass_cpu.sh -O -W error guard297.py fit --check
    bash ../compass_cpu.sh -O -W error guard297.py decode --check
    bash ../compass_cpu.sh -O -W error checks297.py --check
    bash ../compass_cpu.sh -O -W error guard297.py grade --check
    bash ../compass_cpu.sh -O -W error verify297.py --check
    bash ../compass_cpu.sh -O -W error plot297.py --check

Initial wall times were 7.33 s for public geometry, 27.76 s for location and two masked fits including naive refits, 44.49 s for decoding including reversal, 12.75 s for all fitted-point geometry checks, 59.50 s for unrestricted search and grading and 0.51 s for scoring and plotting. Peak reported resident memory was 812108 KiB for the independent search. All seven replay steps matched byte for byte, taking 98.99 s in total. The timings include process launch under shared load and exclude installation, review, Git and replay.

Carrier: software_orbit
Geometry: annihilating projections and coprime Fourier equations
Tape-native loop: check the sealed prediction digest across separate grading
Repro: bash ../compass_cpu.sh verify297.py --check
Hardware dependency: none
