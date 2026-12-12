# Hardening the Maass Compass

**The first three roots met the registered target on a fresh panel. The fourth root alone missed it.** At the frozen margin of .03, the three-root fingerprint matched all 14 intended pairs and rejected all 182 wrong pairs. The fourth root matched all 14 intended pairs and accepted four wrong pairs, exceeding the allowed one.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [protocol](PROTOCOL.md) was registered at `a8926f48` before fresh predictions. The [panel](panel.json) includes every odd level-one form with published `20 <= r < 30` in the 2025 release, with no overlap with the original seven. The wave apparatus uses the catalogue's rounded spectral parameter and numerically reconstructs the waveform by modular pullback. The prime instrument receives only the prime weights and infers its own parameter by modular reflection. Each observer gets its own view in shuffled order. The pairing is used after prediction. Both pipelines use the odd modular model. [LMFDB release](https://doi.org/10.5281/zenodo.15490636) · [Hejhal's method](https://davidlowryduda.com/static/Talks/ComputingMaass20/)

## What survives the controls

Each cell shows the accepted intended pairs out of 14 and the accepted wrong pairs out of 182. These are counts in one finite panel. The pairs share states.

| Prime-side input | First three roots, intended / wrong | Fourth root, intended / wrong |
|---|---:|---:|
| First prime weight | 0 / 0 | 1 / 0 |
| First 3 prime weights | 5 / 0 | 8 / 2 |
| First 5 prime weights | 14 / 0 | 14 / 3 |
| First 8 prime weights | 14 / 0 | 14 / 4 |
| First 15 prime weights | 14 / 0 | 14 / 4 |
| Exact catalogue parameter, only the unit term | 0 / 0 | 2 / 2 |
| Exact catalogue parameter, interpolate from the other 13 wave fingerprints | 0 / 0 | 0 / 5 |
| Keep each catalogue parameter, swap in the nearest other state's weights | 0 / 2 | 0 / 7 |

With fifteen weights, the largest intended three-root discrepancy was .000035255 and the smallest wrong-pair distance was .375743527. The fourth-root collisions were 20 with 22 and 27 with 28, in both directions. With five weights, the largest intended three-root discrepancy was .020481873. Five is the smallest **tested** budget that passed. The six- and seven-weight cases are untested, as are the two- and four-weight cases.

The two parameter-only controls put the intended three-root match closest on 2/14 and 1/14 queries. For the closest pair in `r`, states 16 and 17, the gap in `r` was .062316. Swapping their weights while holding `r` fixed pushed both intended fingerprint errors above 1.50. The two swapped fingerprints passed against the respective donors. This isolates a contribution from the weights beyond the supplied spectral parameter, even between very close states.

## Error audit

- **Independent wave reconstruction.** All 14 wave solves passed the checks on the withheld collocation points and the higher-order reconstruction. The largest normalized held-out residual was `4.53e-10`. Reconstructed low coefficients matched the rounded catalogue values within `4.97e-7` after fitting. Direct high-precision Bessel evaluations also check the new quadrature in the test suite.
- **Sample and resolution sensitivity.** The 30-term wave rerender preserved the counts. On one registered Gaussian noise draw per wave and level, all three-root decisions held through a noise standard deviation of .001 of peak amplitude. At that level the largest intended discrepancy was .001560009. Two finer scan grids preserved the first four recovered roots in all 42 original and fresh views, with no earlier crossing detected down to .001.
- **Local root certificates.** High-precision interval evaluation verified one simple crossing in each of 28 old and 56 fresh finite-wave brackets. All 56 fresh ordinates and 27 of the old ordinates lie inside their brackets. The original state 1 fourth-root estimate was `25.799107039`. The certified bracket for the same finite sine sum is `[25.79910619, 25.79910622]`, a shift of roughly `8.36e-7`. Substituting any point in that bracket preserves the state 1 fourth-root decisions. The published L-function benchmark for that root is `25.7999235601013`. The larger gap to the benchmark measures the accuracy of this finite sampled transform and its input as an approximation to the analytic zero. [Booker and Then, Table 1](https://arxiv.org/abs/1703.08863)
- **Malformed predictions.** The legacy Lean matcher accepts two empty signatures, and the legacy decimal check has an undefined maximum there. The new scorer abstains on incomplete, nonpositive, unordered or nonfinite fingerprints and handles exact .03 ties in units of one billionth. No original primary or reflection decisions changed. [Lean](StrictMatch.lean) verifies the width guard and the 196 fresh comparisons for each target at the actual recorded precision. The tests independently bind the Lean tables and distance matrices to the archived decimals. The original [FormalGen check](../verify.py) still verifies both receipts and their chain.
- **Simulated readout.** All 28 fresh loans restored their original 32,144 bytes. The exact replay hashes the input fixture, protocol and numerical source code. [Full audit](audit.json)

The supported Compass claim is that a short arithmetic observation and a separately reconstructed wave observation can identify the same state inside this odd modular model. The interval proof covers the finite sampled sine sum. An analytic zero census would require independent zero counting and bounds on truncation. The gravity interpretation belongs to the semiclassical model that supplied the two instruments. [Hartnoll and Yang](https://arxiv.org/html/2502.02661v2)

## Next experiment

Use the first three roots for identification and keep the fourth as an out-of-sample ordinate prediction on each identified pair. Freeze a new panel with different spectral bands, score complete and incomplete fingerprints separately, and compare against an independently published analytic zero census where available. The five-weight result supplies a concrete starting observation budget for that panel.

The [five-prime transfer run](../five_prime_validation/README.md) applied this design to 22 new states. It ranked all intended pairs first. Six missed the fixed identification tolerance, and 15 passed both identification and the fourth-ordinate comparison with the separately computed reference.

## Reproduce

Run from this directory using the numerical and Lean versions pinned in the [original report](../README.md). The fixture and recorded results are local.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B audit.py --check
python3 -B -m unittest -v test_hardening
lean StrictMatch.lean
(cd .. && python3 -B verify.py --replay)
```
