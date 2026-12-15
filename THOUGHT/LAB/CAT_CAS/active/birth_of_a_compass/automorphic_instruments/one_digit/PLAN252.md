# Study 252. Can one odd packet orient other split prime pairs?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh transfer252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

## Freeze before computing the new cosine references

Keep the 76 levels in sample242 order (43 earlier, 33 later). Use the
same radius-68, centered log magnitudes as Study 251. The primary
instrument has n=64, sigma=4 and t=0,.5,...,767, 1,535 readings per
level in total for all primes. No new readings or bands. A second arm
may also read the old 768-point n=24, sigma=5 integer grid. Charge
the whole extra packet once per level where needed. Withhold the
level parameters, branches, phase, gain, coefficients and every
reference from the prediction procedure. Filter the second packet
to its magnitude field before passing it to the reader.

The target is the pair at 3+2i, 4+i and 5+2i, oriented by a>b at
2+i and its conjugate. Do not sort the targets independently. Norm 13
is a previously measured comparator. Norms 17 and 29 are new target
checks on familiar waves. They share the same seeds, model and wave
generator. There is no holdout of levels.

1. On artificial integer inputs, learn the sparsest exact expansions
   of the formal log lines at p/5 and p in a fixed dictionary including
   the two sums, relative difference and their products. Allow at most
   two terms, require uniqueness, then use the learned coefficients.
   Use the existing moment reader for S,Q at norm five. Quantize
   zero-sum projections and propagate a 9.5 ppm log perturbation with
   outward arithmetic. This only bounds sensitivity around a tape.
   Model bias and finite-window leakage are unbounded by this rule.
2. Predict both weights, their sum and signed difference. Hypothesis:
   the primary noiseless pair passes .03 on both weights for each of
   the 152 new checks. Record every failed prediction. Compare dropping
   the cross term, reversing orientation, and shifting the packet index
   cyclically by one. Test gain shifts and reversal of simultaneous
   conjugation. A second forecast substitutes the alternate estimate
   of the relative difference only if its worst input sensitivity is
   smaller. Keep the primary sum. Test both signs of error aligned
   to the primary p/5 row. No tuning after grading.
3. Commit design and reader, then commit predictions before computing
   new even answers. Grade against the earlier cosine boxes for 13.
   For 17 and 29 use independent cosine inversion at the prime and
   its product with 2+i. Prefer outward intervals with the same
   conditional assumptions as Study 230. Report any point-only
   numerical checks separately. Never substitute a midpoint for an
   unresolved box. Count pass when both far endpoints are within .03,
   miss when one nearest endpoint exceeds .03, otherwise open.
   Separately grade the entire noise enclosure by inclusion. An invalid
   discriminant means abstain. A wide noise enclosure alone does not
   demonstrate an attack.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh transfer252.py --check
hardware dependency: none
