# Twelve primes with stabilized waves on the 80 to 90 Maass band

**Twelve primes got 59 of 62 states end to end** at .03 on both wave grids. Every accepted identity passed the independent fourth-root check. Three intended pairs exceeded the matching tolerance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 twelve-prime transfer with stabilized waves and wider arithmetic integration at r 80 to 90
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [registered panel](PROTOCOL.md) includes every published odd level-one form with `80 <= r < 90`. The arithmetic instrument received the first twelve weights through prime 37 and fitted its spectral parameter over [8,92] with the same ±144 inverse Mellin window used in the [previous band](../spectral_70_80/README.md#twelve-prime-follow-up). The wave observations used both stabilized reconstructions on the extended window through log-radius 3.75. [LMFDB release](https://doi.org/10.5281/zenodo.15490636)

| Check | Result on each wave grid |
|---|---:|
| Correct unique identity at .03 | 59/62 |
| Wrong pairs accepted | 0/3,782 |
| Correct state ranked uniquely first | 62/62 |
| Correct identity and independent fourth root within .03 | 59/62 |
| Fourth root within .03 when scored at its true identity | 61/62 |

The three intended pairs below missed the matching cutoff on both grids. Their prime-side first-three gaps against the independent reference also exceeded .03. State 444 was the only fourth-root miss at a supplied true identity. The closest wrong pair on the primary grid was at .108883478.

| State | Primary cross-view gap | Arithmetic first-three gap against reference | Fourth error at true label |
|---:|---:|---:|---:|
| 373 | .039635670 | .039634914 | .004794590 |
| 422 | .032134539 | .032135051 | .011478904 |
| 444 | .046503692 | .046502301 | .041772420 |

All 62 fitted spectral parameters were in-band and within `1.59e-6` of their published values. The largest fourth-root error among accepted identities was .028543882. [Per-state scores](results.json)

## Independent reference and wave accuracy

Both [Mellin reference schedules](../five_prime_validation/MELLIN_PROTOCOL.md) returned usable estimates on all 62 states and reproduced all 16 published benchmark ordinates within `4.7e-14`. The two stabilized wave fits agreed on the first four roots within `4.9e-8`. The primary wave's largest first-three discrepancy against the independent reference was `1.40e-6`. The three matching misses are visible in the arithmetic predictions against the independent roots. [Independent reference estimates](references.json) · [Published benchmark](https://arxiv.org/abs/1703.08863)

The fixture and scoring rules were committed in `5ca9faee`. The [predictions and both matching matrices](predictions.json) were sealed in `203947a3` before extracting the reference inputs. Independent decimal scoring reproduced the matching and fourth-root decisions. Selected wave and reference rows replayed exactly. All 186 simulated readouts restored their 584,288 borrowed bytes.

## Replay

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. Both fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B run_band.py predict --check
python3 -B run_band.py reference --check
python3 -B run_band.py evaluate --check
```

carrier: catalytic_tape
geometry: stabilized wave identity and independent fourth-root agreement
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run_band.py evaluate --check
hardware dependency: none
