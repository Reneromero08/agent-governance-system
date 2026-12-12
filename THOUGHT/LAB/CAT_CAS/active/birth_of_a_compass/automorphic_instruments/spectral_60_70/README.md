# Ten primes on the 60 to 70 Maass band

**The [extended-window follow-up](#extended-window-wave-reconstruction) reached 47/47 end to end** with the same ten-prime predictions and .03 cutoff.

**The frozen run got 31 of 47 states end to end at .03.** Reconstructing the wave view at higher numerical resolution raised the result to **44 of 47** with the same ten-prime predictions. On the true labels, all 47 ten-prime fingerprints passed against the independent references on both the first three roots and the fourth.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime transfer and fourth-root accuracy at r 60 to 70
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [registered panel](PROTOCOL.md) contains all 47 odd level-one forms with published `60 <= r < 70`. The prime instrument received the first ten weights through 29. The wave apparatus reconstructed samples from modularity and the published spectral seed. The first three ordered roots determined identity with the same .03 tolerance used in the [previous band](../spectral_50_60/README.md#ten-prime-follow-up). [LMFDB release](https://doi.org/10.5281/zenodo.15490636)

| Wave reconstruction | Intended pairs uniquely nearest | Correct identities at .03 | Wrong threshold pairs (of 2,162) | Correct identity and fourth |
|---|---:|---:|---:|---:|
| Frozen protocol, 24 terms and 256 quadrature nodes | 40/47 | 31/47 | 0 | 31/47 |
| Resolution diagnostic, 30 terms and 384 quadrature nodes | 47/47 | 44/47 | 0 | 44/47 |

Every correctly identified state passed the fourth-root check in both runs. The separate true-label comparison gave a maximum ten-prime error of .02468982 over the first three ordinates and .01619069 on the fourth. [Frozen scores](results.json) · [Resolution diagnostic](resolution_check.json)

## What limited the matches

The frozen wave reconstruction reached a normalized held-out collocation residual of .94067. Its largest first-three error against the independent reference was 3.23957. The separate resolution diagnostic used the 30-term configuration from the [earlier hardening audit](../hardening/README.md). It replayed the same wave acquisition order, signed scales, sample grid and prior bytes. It regenerated only the wave view. The largest held-out residual fell to `1.38e-5` and the largest first-three wave error fell to .04425.

The remaining threshold misses with the refined view were states 270, 271 and 274. All three prime predictions were within .03 of the independent first three roots. The combination of wave and prime errors in individual coordinates pushed the cross-view differences past .03.

| State | Refined cross-view gap | Refined wave error against reference | Ten-prime error against reference |
|---:|---:|---:|---:|
| 270 | .03449055 | .02923499 | .00616332 |
| 271 | .03710024 | .01294921 | .02468982 |
| 274 | .04360566 | .04424895 | .00391346 |

## Extended-window wave reconstruction

The [follow-up protocol](WAVE_ACCURACY.md) stabilized the Bessel quadrature, changed the collocation heights and extended the log-radius sampling window from 2.5 to 3.75. The primary grid used 385 points with the original spacing. A second fit at different heights used 769 points. Both wave stages used the published spectral seeds and modular constraints. The original prime predictions and references stayed fixed.

| Wave view | Correct identities | Correct identity and fourth | Wrong pairs accepted (of 2,162) |
|---|---:|---:|---:|
| Stabilized wave cropped to the original window | 44/47 | 44/47 | 0 |
| Stabilized wave on the extended window | 47/47 | 47/47 | 0 |
| Second fit on the finer extended grid | 47/47 | 47/47 | 0 |

Cropping the same reconstruction reproduced the three misses at states 270, 271 and 274. Their wave amplitudes at the old endpoint were still 5.0%, 7.8% and 5.7% of peak, respectively. For state 274, the estimated first root moved from .500564354 on the cropped view to .544921495 on the extended view. The independent reference is .544921774.

The two extended grids agreed on the first four roots within `7e-9` across the panel. The primary fit's largest held-out residual was `1.68e-10`, and its first three roots agreed with the independent estimates within `1.03e-6`. A separate check of 60 scaled Bessel evaluations across both contours agreed with direct 192-bit PARI values within `1.12e-13` absolute. The largest ten-prime matching gap was .024689518 and the largest independent fourth-root error was .016190689. Both grids restored all their borrowed bytes. [Wave observations](accurate_wave_observations.json) · [Per-state scores](accurate_wave_results.json)

The [70 to 80 transfer run](../spectral_70_80/README.md) used both stabilized wave fits. It found 25/52 end-to-end matches with the registered arithmetic fit and 49/52 after widening its numerical integration window.

## Independent reference and replay

Both [Mellin schedules](../five_prime_validation/MELLIN_PROTOCOL.md) agreed for all 47 states. The reference also reproduced the 16 published benchmark roots within `4.7e-14`. Numerical crossings are checked on both meshes at the published rounded catalogue inputs. [Reference estimates](references.json) · [Published benchmark](https://arxiv.org/abs/1703.08863)

The protocol was committed in `8b329b17` and the [predictions and match matrix](predictions.json) were sealed in `751df0c5` before preparing the reference packet. The resolution diagnostic followed the large baseline holdout residuals. Both match counts were checked independently at exact decimal precision. The frozen run restored all 104,152 borrowed bytes across 94 acquisitions.

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. Both fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B transfer.py predict --check
python3 -B transfer.py reference --check
python3 -B transfer.py evaluate --check
python3 -B resolution_check.py wave --check
python3 -B resolution_check.py evaluate --check
python3 -B accurate_wave.py wave --check
python3 -B accurate_wave.py evaluate --check
```

carrier: catalytic_tape
geometry: three-root identity and independent fourth-root prediction with wave resolution measured
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B transfer.py evaluate --check
hardware dependency: none
