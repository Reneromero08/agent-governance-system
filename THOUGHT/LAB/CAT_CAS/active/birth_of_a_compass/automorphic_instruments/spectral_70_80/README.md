# Ten primes with stabilized waves on the 70 to 80 Maass band

**The [twelve-prime follow-up](#twelve-prime-follow-up) got 52/52 end to end** on both wave grids at .03 with the ±144 arithmetic integration window.

**The [eleven-prime follow-up](#eleven-prime-follow-up) got 51/52 end to end** on both wave grids with the wider arithmetic integration window and the same .03 cutoff.

**Ten primes gave 25/52 end to end** on both wave grids under the preregistered fit. A separate diagnostic that widened the arithmetic integration window gave **49/52**. Both runs used .03 for identity and the independent fourth ordinate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_band.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ten-prime transfer with stabilized wave acquisition at r 70 to 80
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [registered panel](PROTOCOL.md) contains all published odd level-one forms with `70 <= r < 80`. The wave instrument used the same stabilized fits and extended sampling window that gave [47/47 in the previous band](../spectral_60_70/README.md#extended-window-wave-reconstruction). The arithmetic instrument received ten prime weights through 29. Only the first three roots entered matching. [LMFDB release](https://doi.org/10.5281/zenodo.15490636)

| Arithmetic fit | Correct identities | Correct identity and fourth | Wrong pairs accepted (of 2,652) | Fourth at true label |
|---|---:|---:|---:|---:|
| Registered integration through absolute ordinate 72 | 25/52 | 25/52 | 0 | 26/52 |
| Wider integration through absolute ordinate 144 | 49/52 | 49/52 | 0 | 50/52 |

Each row describes the result on both wave grids. The registered fit yielded 27 in-band spectral estimates and ranked the intended state first in 27 queries. The wider integration used the same spectral search bounds, ten weights, sample bytes, integration spacing and critical-line root evaluator. It yielded 52 in-band spectral estimates, all within `9.90e-7` of the published values, and ranked the intended state first on all 52 queries. The diagnostic was selected after inspecting the registered fit. [Registered scores](results.json) · [Wider-window scores](arithmetic_window_results.json)

The remaining primary-view misses in the wider fit were states 275, 349 and 357. Their first-three gaps were .044121944, .039207612 and .032124785. States 275 and 349 also missed the fourth when scored with their true identities. All 49 matched states passed the fourth check. [Per-state diagnostic predictions](arithmetic_window_predictions.json)

## Eleven-prime follow-up

Add the weight at prime 31. Keep both stabilized wave views, the search interval from 8 to 82, the inverse Mellin window through absolute ordinate 144, the .03 scoring rule and the independent fourth-root references.

| Prime weights using the wider window | Correct identities | Correct identity and fourth | Wrong pairs accepted (of 2,652) | Fourth at true label |
|---|---:|---:|---:|---:|
| 10 | 49/52 | 49/52 | 0 | 50/52 |
| 11 | 51/52 | 51/52 | 0 | 52/52 |

Eleven weights recovered states 349 and 357 and ranked the intended state first on all 52 queries. State 275 was the sole matching miss, with a first-three gap of .030086154 on the primary grid. Its fourth-root error at the true identity was .022636261. Doubling the arithmetic integration density for state 275 reproduced the same three-root gap. The largest fourth-root error over all true labels was .022991975. [Eleven-prime predictions and scores](eleven_prime.json)

## Twelve-prime follow-up

Add the weight at prime 37. Keep both stabilized wave views, the ±144 inverse Mellin window, the .03 rules and the independent fourth-root references. All 52 identities and fourth predictions passed on each grid, with zero of 2,652 wrong pairs accepted.

State 275, the sole eleven-prime miss, moved from a first-three gap of .030086154 to .016286749 on the primary grid. Its fourth error was .012814556. The largest intended first-three gap was .021537485 for state 349, and the largest fourth error was .024013719 for state 288. Bytewise replay and independent decimal scoring reproduced all the match and fourth-root decisions. [Twelve-prime predictions and scores](twelve_prime.json)

The [80 to 90 transfer run](../spectral_80_90/README.md) carried over both improved wave grids and the ±144 arithmetic integration window. Twelve primes got 59/62 end to end at the same .03 cutoff.

## Independent reference and wave accuracy

Both [continuous Mellin schedules](../five_prime_validation/MELLIN_PROTOCOL.md) returned usable estimates for all 52 rows. They reproduced the 16 old published benchmark ordinates within `4.7e-14`. The two stabilized wave grids agreed on the first four roots within `3.6e-8` across the panel. The primary wave's largest first-three difference against the independent reference was `1.40e-6`. These checks put the observed threshold misses on the arithmetic side. [Independent reference roots](references.json) · [Published benchmark](https://arxiv.org/abs/1703.08863)

The fixture and protocol were committed in `6d95642b`. The [two wave prediction sets, prime predictions and matching matrices](predictions.json) were sealed in `d46424d7` before extracting the reference inputs. A separate exact-decimal calculation confirmed both match and fourth-root counts. The wider arithmetic fit reused all 52 prime observation packets byte for byte.

## Replay

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. Both fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B run_band.py predict --check
python3 -B run_band.py reference --check
python3 -B run_band.py evaluate --check
python3 -B arithmetic_window.py predict --check
python3 -B arithmetic_window.py evaluate --check
python3 -B eleven_prime.py --check
python3 -B twelve_prime.py --check
```

carrier: catalytic_tape
geometry: stabilized wave identification and an independent fourth-root prediction
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run_band.py evaluate --check
hardware dependency: none
