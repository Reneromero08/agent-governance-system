# Eight primes on the 50 to 60 Maass band

**Eight primes got 35 of 38 states end to end at .03.** Every accepted identity passed the independent fourth-root check. Three correct candidates were outside the matching tolerance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 eight-prime transfer and fourth-root accuracy at r 50 to 60
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [frozen panel](PROTOCOL.md) contains every odd level-one form with published `50 <= r < 60` in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636). The arithmetic instrument received the first eight weights through prime 19. The wave apparatus reconstructed the waveform from modularity and the published spectral seed. Only the first three roots entered the match. Eight primes attained full coverage in the [previous band](../spectral_40_50/README.md#eight-prime-follow-up).

| Check | Result |
|---|---:|
| Correct unique identity at .03 | 35/38 |
| Wrong threshold pairs accepted | 0/1,406 |
| Correct state ranked uniquely first | 38/38 |
| Correct identity and fourth root within .03 | 35/38 |
| Fourth root within .03 scored at the true identity | 37/38 |

The three intended pairs below missed the match threshold. Their arithmetic fingerprints also exceeded .03 when compared directly against the independent first three reference roots. State 124 was the only fourth-root miss at a supplied true identity. The closest wrong pair's three-root distance was .115410493.

| State | Largest first-three cross-view difference | Fourth error at the true label |
|---:|---:|---:|
| 124 | .032651958 | .040391943 |
| 144 | .036730959 | .028522264 |
| 163 | .039129373 | .008762505 |

Among correctly identified states, the median fourth error was .00509220 and the maximum was .02440886. [Per-state scores](results.json)

## Independent reference and verification

The two [Mellin reference schedules](../five_prime_validation/MELLIN_PROTOCOL.md) agreed on all 38 rows and reproduced the 16 old published benchmark ordinates within `4.7e-14`. The largest wave discrepancies against those references in the new band were .00092923 for the first three roots and .00083435 for the fourth. The largest held-out collocation residual was .00062735. The references use rounded catalogue data and independently bracketed numerical crossings. [Reference estimates](references.json) · [Published benchmark](https://arxiv.org/abs/1703.08863)

The fixture and rules were committed in `bd7d40a7`. The [predictions and first-three match matrix](predictions.json) were sealed in `62c6e4b0` before preparing the reference packet or computing its roots. The prediction replay and a separate decimal calculation reproduced the decisions. Selected Mellin rows replayed exactly. All 76 simulated readouts restored their 82,992 borrowed bytes.

## Reproduce

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. The observation and reference fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B transfer.py predict --check
python3 -B transfer.py reference --check
python3 -B transfer.py evaluate --check
```

carrier: catalytic_tape
geometry: cross-view state identification and a separately computed fourth ordinate
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B transfer.py evaluate --check
hardware dependency: none
