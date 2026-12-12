# Eight to ten primes on the 50 to 60 Maass band

**Eight primes got 35 of 38 states end to end at .03.** Every accepted identity passed the independent fourth-root check. Three correct candidates were outside the matching tolerance.

The [nine-prime follow-up](#nine-prime-follow-up) got **37/38 end to end** at the same cutoff.

The [ten-prime follow-up](#ten-prime-follow-up) got **38/38 end to end** at the same cutoff.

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

## Nine-prime follow-up

Add the weight at prime 23. Reuse the 38 wave observations, the .03 matching rule and the independent Mellin references. The correct identity ranked first on all 38 queries at both budgets.

| Prime weights | Correct identities | Wrong pairs accepted (of 1,406) | Correct identity and fourth | Fourth at true label |
|---:|---:|---:|---:|---:|
| 8 | 35/38 | 0 | 35/38 | 37/38 |
| 9 | 37/38 | 0 | 37/38 | 38/38 |

Nine weights recovered states 124, 144 and 163. State 170 passed with eight weights at .029308607 and missed the cutoff with nine at .031071415. Its three-root gap against the independent reference was .031049265. Its fourth error at the true identity was .00812824. State 124 had the largest fourth error with nine weights, .02989382. The nine-prime replay reproduced all 1,444 first-three distances and the fourth-root decisions. [Nine-prime predictions and per-state scores](nine_prime.json)

## Ten-prime follow-up

Add the weight at prime 29. Reuse the 38-state panel, sealed wave observations, .03 matching rule and independent Mellin references. All 38 intended pairs were unique matches, with zero of 1,406 wrong pairs accepted. All 38 fourth-root predictions were within .03 after matching.

State 170, the nine-prime miss, had the largest intended three-root gap at .020808111 and a fourth error of .00733953. The closest wrong pair was .122178212 away. Fourth-root error had a median of .00246171 and a maximum of .01126793, compared with .00308312 and .02989382 at nine primes. The prediction and scoring replay reproduced the result byte for byte. [Ten-prime predictions and per-state scores](ten_prime.json)

On the [60 to 70 transfer band](../spectral_60_70/README.md), the frozen wave instrument gave 31/47 end to end. A higher-resolution wave reconstruction raised that to 44/47 with the same ten-prime predictions.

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
python3 -B nine_prime.py --check
python3 -B ten_prime.py --check
```

carrier: catalytic_tape
geometry: cross-view state identification and a separately computed fourth ordinate
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B transfer.py evaluate --check
hardware dependency: none
