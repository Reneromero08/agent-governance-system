# Identifying a state and predicting its next zero

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate_band.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 assess the generalization of reciprocal matching and selective purchases
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical evidence within one catalogue of odd Maass forms

**The adaptive reader passed all 126 states on 160–170. The selective
reader matched all 126 and passed 123 fourth-root checks.** If complete
coverage is required, fixed eleven used the fewest prime coefficients
of the successful policies tested. The primary success prediction held.
There was no improvement over the old rule on the adaptive readings.
The secondary prediction of full success below eleven failed.

## What helped at ten primes

With the first ten prime coefficients and width 8, the old threshold
rule gave 111 end-to-end passes. Reciprocal matching on the same triples
raised that to 116. The five rescued states were 1736, 1787, 1788, 1842
and 1858. Three additional candidate pairs lay within .03 on this panel.
The new rule sent **seven** unpaired streams for an eleventh coefficient.
All seven then matched correctly and passed the fourth check. No more
purchases followed. [Round details and all failures](results.json)

| Reader | Prime coefficients | Mean | Old rule end to end | Reciprocal IDs | Fourth on true IDs | Reciprocal end to end | Extra candidates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive | 1,425 | 11.31 | 126 | 126 | 126 | 126 | 0 |
| Same prefixes, width 8 | 1,425 | 11.31 | 126 | 126 | 126 | 126 | 0 |
| Selective 10 → 11 | 1,267 | 10.06 | 117 | 126 | 123 | 123 | 3 |
| Fixed 9 | 1,134 | 9 | 46 | 47 | 47 | 47 | 1 |
| Fixed 10 | 1,260 | 10 | 111 | 119 | 116 | 116 | 3 |
| Fixed 11 | 1,386 | 11 | 126 | 126 | 126 | 126 | 0 |
| Fixed 13 | 1,638 | 13 | 126 | 126 | 126 | 126 | 0 |
| Fixed 16 | 2,016 | 16 | 126 | 126 | 126 | 126 | 0 |

Neither rule made a wrong assignment on these readings. End to end means
a correct, accepted identity and a fourth prediction within .03 of the
direct fourth zero. The closest two reference triples, 1788 and 1858,
are .030468 apart in maximum distance. At fixed ten the wave reading of
1788 came within .027449 of the arithmetic prediction for 1858. Precision
here changes which alternatives fall inside the tolerance.

Reassigning the same seven extra coefficients randomly among streams
2,000 times and redoing the matching gave a mean of 116.5665 passes and
a maximum of 120. The targeted seven gave 123. This comparison measures
allocation on this panel. It does not establish performance on future bands.
Fixed ten used 252 fits, selective used 266, fixed eleven used 252 and
adaptive used 717. A coefficient saving need not save computation.

## What the stopping rule missed

| State | First-three maximum error against matched wave | Fourth error against direct zero | Adaptive stopping prefix |
|---|---:|---:|---:|
| 1683 | .013944 | .037943 | 11 |
| 1693 | .024316 | .038666 | 11 |
| 1834 | .024553 | .034220 | 13 |

All three had correct matches at ten. The selective reader took the
successful match as its stop signal. In contrast, the adaptive
reader's checks already rejected the ten-prime readings. For 1683 and
1693 the width-6 and width-8 triples disagreed by .008046 and .013781,
above the .004 limit. The reflection fit for 1834 failed its check.
Those checks were made before looking at the fourth. A future test
could combine a matching decision with a separate estimate of prediction
reliability. These three observations are diagnostics after scoring.

All 126 wave triples passed the .001 gate, with maximum error below
.00000136. The two direct meshes agreed within 1.78 × 10⁻¹⁷ on the four
zeros. Four published controls agreed within 4.70 × 10⁻¹⁴. The largest
fourth error was .018202 or less for the adaptive reader and .010487 or
less at fixed eleven. See the [mixed experiment](../../diagnosing_ambiguity/README.md)
for the different case of an exact invariance with faulty sensors.

## How the trial was blinded

The [protocol](PROTOCOL.md) at `0fad7ddc` preceded intake. The release
slices pass the recorded hashes, contain all level-one indices 1 through
2,202 and extend above 170. Filtering for odd states with $160 \le r < 170$
produced 126 rows disjoint from the [150–160 trial](../spectral_150_160/README.md).
Commit `87be43dc` records the inputs and independent reader paths.

- The arithmetic reader saw permuted streams of Hecke coefficients at the
  first primes. It used the preceding adaptive procedure with a fit ceiling
  of 172. The [adaptive estimates](blind.json) and [matching code](match160.py)
  were frozen at `61b3c836`. Removing all unused coefficients reproduced
  the complete adaptive artifact byte for byte.
- The wave reader used rounded spectral parameters from the same release.
  Each fit used 60 modes, 192 positions, 1,088 quadrature nodes and
  2,049 grid points. It received no prime coefficients.
- The matcher received two separately permuted lists of triples. The
  old rule required a single eligible partner in each direction. The new
  rule takes a unique closest partner in each direction. Both require a
  maximum coordinate difference of at most .03 at nine decimal places.
  An exact tie remains unresolved. The selective policy rechecked the
  entire panel after each extension and replayed with unused prefixes absent.
- The [scorer](evaluate_band.py) and [tests](test_validation.py) were fixed
  at `97405195`. Pairings and purchases were sealed in [matches.json](matches.json)
  at `863cf350` before inspecting reference zeros or scoring identities.
  The fourth coordinate is held out of both decisions. The
  [standard-library check](independent.py) reconstructs correspondence by
  joining coefficient vectors to release records without the permutation
  seeds. It repeats both matching rules and selective purchases with decimal
  distances and checks all success counts and failed identities.

The direct Mellin calculation uses PARI/GP at 192 and 208 bits with
different quadrature orders, cutoffs and zero scans. These are separate
numerical calculations using one catalogue and mathematical model. The
sign scans do not prove exact zero counts. The cost comparison counts
revealed prime coefficients. A policy with access to the whole wave
panel has information that a standalone arithmetic reader does not.

## Replay

From this folder, replay recorded data with Python, NumPy and SciPy.
The decimal check uses the standard library alone.

    python3 -B test_validation.py
    python3 -B evaluate_band.py match --check
    python3 -B evaluate_band.py score --check
    python3 -B independent.py

To recompute the observations, use single-threaded BLAS and PARI/GP 2.17.3.
The truncated run reproduces the adaptive file using only requested prefixes.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 -B read160.py truncated --check
    python3 -B read160.py fixed --check
    python3 -B panel160.py wave --check
    python3 -B panel160.py reference --gp /path/to/gp --check

carrier: catalytic_tape
geometry: reciprocal nearest triples under a fixed tolerance
tape-native loop: borrow, restore, pair, request prefixes, seal, check the fourth
repro: python3 -B evaluate_band.py score --check
hardware dependency: none
