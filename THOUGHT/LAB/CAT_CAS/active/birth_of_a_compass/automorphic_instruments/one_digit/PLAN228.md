# Can a shorter grid separate neighboring prime frequencies?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Lock before production

The last [post hoc diagnostic](PEEL227.md) used seven familiar
spectra. Use the next five odd level-one entries of the same
[LMFDB release](https://zenodo.org/records/15490636), IDs 11, 13,
14, 16, 17. Use only the six-place spectral parameters and symmetry
in [seeds228.json](seeds228.json) before predicting. Use all five
in this fixed order. No substitutions. Missing or unresolved forms
count as failures. The new measurements and high-precision grades
are held out procedurally. The source archive is locally available.
No externally attested isolation is claimed.

Recover the spectrum by modular collocation, then the waves from
the odd modular symmetry, normalized to first Fourier coefficient
one. Reuse the Gaussian integral with $r<24$. Each full packet
contains $31,678$ normalized log magnitudes, $t_j=2\pi j/132$,
$\sigma=1.4$, denominator at $2.5$, absolute log error below
$10^{-12}$. The observer receives only these readings. No
precomputed weights reach the producer or the observer.

## Prespecified scores

1. **Transfer.** Remove the four small-prime overtones with
   [the registered observer](peel227.py). Apply the old
   [single simultaneous subtraction](neighbors227.py) unchanged
   to those 38 values. Predict a peak clean error below $10^{-7}$
   and at least a 500-fold reduction of the peak over all 190
   post-peel estimates. Separately test whether the earlier
   $3.4\cdot10^{-8}$ maximum holds up. Report regressions too.
2. **Joint estimator.** Treat the constant and all 47 prime
   fundamentals through 211 as unknown. The nine above 163 are
   nuisance coordinates. Invert their response matrix, then do five
   updates subtracting the implied higher powers through 1024.
   Clip each update to the real range from the local-root assumption.
   Predict all 190 target errors within .03 on just the **first
   1,978 even-indexed readings** ($j=0,2,\ldots,3954$).
   Compare the full grid and the prior 7,918-site prefix too.
   Always report the four-prime and one-pass baselines on the full
   grid and on the prefix. Report the compressed design without
   harmonic updates as a control.
3. **Adversary.** Bias the compressed reports by 9.999 ppm in
   both directions using the sign of the inverse row for prime 149.
   Require all 190 errors to stay within .03 in each direction.
   Independently of the five forms, attempt a uniform error bound
   below .03 for this short instrument in the prior Euler-product
   class with all 47 factors present. The filter search used only
   frequencies and growth envelopes. A numerical stress pass by
   itself cannot prove a uniform bound.

Commit readings and predictions before generating fine grades or
extracting comparison coefficients. Compute a separate reference
through Hecke translates of the modular wave, initialized from
the six-place spectral input alone. Require radius below $10^{-10}$,
and compatibility with the independently archived six-place weights
to half a last place, allowing the fine radius. Include the radii
in the primary tests. An enclosure conditional on the existence
of an eigenform in the seed interval does not prove that existence.
The fresh cohort tests the transfer of one procedure, not a claim
of independent random errors across primes.

carrier: catalytic_tape
geometry: finite inversion with a nuisance band and a nonlinear correction
tape-native loop: estimate from anonymous waves, seal, then evaluate Hecke translations
repro: bash ../compass_cpu.sh joint228.py --check
hardware dependency: none
