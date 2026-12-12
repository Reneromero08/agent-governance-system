# Five prime weights on a new Maass spectral band

**The five-prime instrument ranked all 22 intended pairs first, but 16 met the fixed identification tolerance.** At that same .03 tolerance, 15 of those identified states also passed the fourth-root comparison against an independent numerical reference. Both end-to-end targets called for at least 19 of 22.

The [same-panel budget sweep](#budget-sweep-on-the-same-band) found that six primes pass both registered targets and seven give full coverage.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [registered panel](PROTOCOL.md) contains every published odd level-one form with spectral parameter `30 <= r < 40`. It extends the [previous 14-state panel](../hardening/README.md), which passed using the first five prime weights. Here the arithmetic observer again received only the weights at 2, 3, 5, 7 and 11. The wave observer received a sampled waveform reconstructed from modularity and the catalogue spectral parameter. The first three roots alone determined correspondence. A pair had to be the sole acceptance for each of its members. [LMFDB release](https://doi.org/10.5281/zenodo.15490636)

## Outcomes

| Measurement | Result |
|---|---:|
| Correct unique identities from the first three roots at .03 | 16/22 |
| Wrong pairs accepted before the uniqueness rule | 0/462 |
| Intended pair uniquely nearest | 22/22 |
| Fourth prime ordinate within .03 among correctly identified states | 15/16 |
| Correct identity and fourth ordinate within .03 | 15/22 |
| Fourth prime ordinate within .03 with the true identity supplied for scoring | 20/22 |
| Fourth wave ordinate within .03 of the reference | 22/22 |

The first-three maximum gap ranged up to .049252572 on intended pairs. The closest wrong pair was .138525605 away. States 40, 50, 59, 65, 68 and 70 missed the identity threshold. The fitted arithmetic spectral parameters stayed within `3.14e-6` of the catalogue values. The wave's first three roots agreed with the independent reference within `5.49e-7` on all 22 states. The remaining discrepancies are concentrated in the roots predicted from the five-weight packet. This band preserves ranking across the two instruments while exposing a limit on absolute accuracy at that budget.

The median fourth prime error among identified states was .009437235. State 44 was identified correctly and missed the fourth by .033139255. State 59 missed the identity threshold and its fourth differed by .050076077 even with the true label used for scoring. The largest fourth-root error on the wave side was `4.31e-7`. [Per-state errors and counts](results.json)

## Budget sweep on the same band

Reuse the same 22 wave observations, matching rule and independent Mellin references. The prime instrument receives successive prefixes of the same coefficient sequence, adding primes 13, 17 and 19 in that order. The first three roots determine identity at .03. A fourth-root success requires a correct unique identity and a fourth prime ordinate within .03 of its reference. Passing both targets requires at least 19 correct identities, at most one wrong pair at threshold and at least 19 end-to-end successes.

| Prime weights | Correct identities | Wrong pairs accepted (of 462) | Correct identity and fourth | Worst fourth error on true labels |
|---:|---:|---:|---:|---:|
| 5 | 16/22 | 0 | 15/22 | .05007608 |
| 6 | 20/22 | 0 | 20/22 | .03794227 |
| 7 | 22/22 | 0 | 22/22 | .01350598 |
| 8 | 22/22 | 0 | 22/22 | .00676702 |

**Six is the smallest tested budget that passes both targets. Seven is the smallest tested budget that succeeds on every state.** With six primes, states 65 and 68 missed the identity cutoff at .03619722 and .037945393. State 68 also missed the fourth-root cutoff when scored on its true label. Seven and eight primes brought the largest intended three-root gap down to .026217536 and .009415601, respectively. The eight-prime budget reduced the worst fourth error by roughly half relative to seven.

The sweep verifies the five-prime baseline exactly and checks every match matrix with a second decimal scorer. This comparison measures the budget on the same finite panel. [Full sweep and per-state scores](budget_sweep.json)

On the [next spectral band](../spectral_40_50/README.md), seven primes identified 27 of 30 states at the same cutoff and predicted the fourth root within tolerance for all 30 when scored with their true labels.

## Independent reference and custody

The [generic PARI reference](references.json) produced zero usable rows in the new band, including after the [benchmark-driven precision adjustment](REFERENCE_AMENDMENT.md). The [continuous Mellin reference](MELLIN_PROTOCOL.md) then used PARI's direct Bessel evaluation and composite Gaussian quadrature on the larger tabulated coefficient packet. A separate process solved its own brackets from a fixed grid and had no access to either observer's root predictions. Both quadrature and root-search schedules agreed for all 22 states. The reference also reproduced all 16 published benchmark ordinates across four old archival states within `4.7e-14`. That benchmark checks the implementation. The accuracy of the new references also depends on the rounded catalogue inputs and the completeness of the numerical scan. [Reference roots and benchmark results](mellin_references.json) · [Booker and Then, Table 1](https://arxiv.org/abs/1703.08863)

The protocol and predictor were frozen in `10bc2736`, and the [predictions and entire distance matrix](predictions.json) were sealed in `02e43e2d` before the first reference run. The Mellin recovery schedule was frozen in `588539e4` before applying it to the new band. The scoring replay verifies the prediction hashes and recomputes each of the 484 first-three distances from the reported decimals. All 44 simulated readouts restored their 46,992 borrowed bytes.

## Reproduce

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. The observation and reference fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B predict.py --check
python3 -B reference.py --check
python3 -B mellin_reference.py --check
python3 -B evaluate.py --check
python3 -B budget_sweep.py --check
```

carrier: catalytic_tape
geometry: three-root identity and an independently checked fourth-ordinate prediction
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B evaluate.py --check
hardware dependency: none
