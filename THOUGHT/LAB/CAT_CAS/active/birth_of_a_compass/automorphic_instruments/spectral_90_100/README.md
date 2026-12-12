# Fourteen primes with stabilized waves on the 90 to 100 Maass band

**The [sixteen-prime follow-up](#sixteen-prime-follow-up) got 69/69 end to end** on both improved wave grids at .03 with the same ±144 integration window.

**The [fifteen-prime follow-up](#fifteen-prime-follow-up) also got 68/69 end to end** on both wave grids. It narrowed the sole matching miss.

**Fourteen primes got 68 of 69 states end to end** on both wave grids. Every accepted identity passed the independent fourth-root check at .03.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fourteen-prime transfer with stabilized waves and wider arithmetic integration at r 90 to 100
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [registered panel](PROTOCOL.md) contains every odd level-one form with published `90 <= r < 100` in the same release. The arithmetic instrument received fourteen prime weights through 43, used the ±144 inverse Mellin integration window, and fitted its spectral parameter over [8,102] to cover the new band. Both wave instruments used the stabilized reconstruction on the extended log-radius window through 3.75. Only the first three roots entered matching. [Previous band](../spectral_80_90/README.md#fourteen-prime-follow-up) · [LMFDB release](https://doi.org/10.5281/zenodo.15490636)

| Check | Result on each wave grid |
|---|---:|
| Correct unique identity at .03 | 68/69 |
| Wrong pairs accepted | 0/4,692 |
| Correct state ranked uniquely first | 69/69 |
| Correct identity and independent fourth within .03 | 68/69 |
| Fourth within .03 when scored at its true identity | 69/69 |

State 570 was the sole matching miss. Its primary three-root gap was .057017912, and the prime prediction's gap against the independent first three roots was .057018269. The wave's first-three error for that state was `3.57e-7`. Its fourth-root prediction passed with a true-label error of .020639849. Across the panel, the largest fourth error was .023470919. [Per-state scores](results.json)

## Fifteen-prime follow-up

Add the weight at prime 47. Keep the two improved wave observations, ±144 integration window, .03 rules and independent fourth-root references fixed.

| Prime weights | Correct identities | Correct identity and fourth | Wrong pairs accepted (of 4,692) | Fourth at true label |
|---:|---:|---:|---:|---:|
| 14 | 68/69 | 68/69 | 0 | 69/69 |
| 15 | 68/69 | 68/69 | 0 | 69/69 |

State 570 remained the sole matching miss. Its primary three-root gap fell from .057017912 to .035894170. Its fifteen-prime prediction differed from the independent first three roots by .035894527 and from the independent fourth root by .008259370. All 69 correct states ranked first, and the largest fourth-root error at a true label was .014878481. Replay and exact-decimal scoring verified both grids. [Fifteen-prime predictions and per-state scores](fifteen_prime.json)

## Sixteen-prime follow-up

Add the weight at prime 53 from the frozen coefficient table. Keep the original fifteen weights, both improved wave observations, the ±144 integration window, the .03 rules and the independent fourth-root references.

Both wave grids identified all 69 states, and all 69 fourth-root predictions passed. Each grid accepted zero of 4,692 wrong pairs. State 570, the sole fifteen-prime miss, dropped from a first-three gap of .035894170 to .020906345. Its fourth-root error was .002412207. The largest matching gap was .020906345 for state 570, and the largest fourth-root error was .012307680 for state 549. Bytewise replay and independent decimal scoring reproduced the result. [Sixteen-prime predictions and per-state scores](sixteen_prime.json)

## Independent references and wave check

Both [continuous Mellin schedules](../five_prime_validation/MELLIN_PROTOCOL.md) returned usable estimates for all 69 states. The largest mesh discrepancy was `9.91e-7` at state 608. An additional check at 192 bits with 64 Gauss nodes per interval and scan spacing 1/64 agreed with its finer recorded estimate within `2.61e-14`. The four old published benchmark rows matched within `4.7e-14`. [Independent reference roots](references.json) · [Published benchmark](https://arxiv.org/abs/1703.08863)

The two wave fits agreed on their first four roots within `2.81e-6` across the panel. The primary wave's maximum first-three discrepancy against the independent roots was `2.85e-6`. All 69 fitted spectral parameters were in the band and within `1.30e-6` of their published values.

The protocol and fixture were frozen in `1e8eb6b8`. The [wave and prime predictions and match matrices](predictions.json) were sealed in `32bf5a43` before creating the reference packet. A separate exact-decimal check reproduced the decisions, and selected wave and reference rows replayed exactly. The 207 simulated readouts restored all 652,464 borrowed bytes.

## Replay

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. Both fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B run_band.py predict --check
python3 -B run_band.py reference --check
python3 -B run_band.py evaluate --check
python3 -B fifteen_prime.py --check
python3 -B sixteen_prime.py --check
```

carrier: catalytic_tape
geometry: stabilized wave state identification and an independent fourth-root prediction
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run_band.py evaluate --check
hardware dependency: none
