# Six, seven, and eight primes on the 40 to 50 Maass band

**Eight primes identified all 30 states at .03 and predicted all 30 fourth roots within .03 of the independent reference.** Seven primes identified 27 states. All 30 of its fourth-root predictions were within .03 when scored with the true labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 six- and seven-prime transfer on the next Maass spectral band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [registered panel](PROTOCOL.md) used all 30 published odd level-one states with `40 <= r < 50`. The previous band gave seven primes 22/22 end-to-end. This time the six- and seven-prime instruments received the leading weights through 13 and 17, respectively. The wave instrument received the same kind of independently reconstructed samples. Only the first three ordinates entered the matching rule. [Previous budget sweep](../five_prime_validation/README.md#budget-sweep-on-the-same-band) · [LMFDB release](https://doi.org/10.5281/zenodo.15490636)

| Prime weights | Correct identities | Wrong pairs accepted (of 870) | Correct identity and fourth | Fourth at true label | Worst fourth error on true labels |
|---:|---:|---:|---:|---:|---:|
| 6 | 22/30 | 0 | 22/30 | 27/30 | .05389956 |
| 7 | 27/30 | 0 | 27/30 | 30/30 | .02599503 |
| 8 | 30/30 | 0 | 30/30 | 30/30 | .01439160 |

Six and seven primes each ranked the intended match uniquely first for all 30 queries. For seven primes the closest wrong pair was .136378964 away. The three intended pairs below missed the .03 identification cutoff.

| State | Largest first-three difference | Fourth error at the true label |
|---:|---:|---:|
| 83 | .030822638 | .007926415 |
| 100 | .032862728 | .018146276 |
| 103 | .036358683 | .024723530 |

State 100 passed the matching cutoff with six primes at .026935579 and exceeded it with seven. The seventh weight improved coverage across the panel while shifting that individual fingerprint outside the tolerance. [Per-state scores](results.json)

## Eight-prime follow-up

Add only the weight at prime 19. Reuse the sealed wave observations, the matching rule, the .03 cutoff and the 30 independent Mellin references. The eighth weight recovered all three states missed at seven. Their three-root discrepancies fell to .010111896, .019000764 and .007068775, respectively.

State 108 came closest to the cutoff, with an intended gap of .029157225. The closest wrong pair was .151170162 away. The median fourth-root error was .00334447 and the maximum was .01439160. The replay recomputed the 900 first-three distances and the fourth-root decisions. [Eight-prime predictions and per-state scores](eight_prime.json)

The [50 to 60 transfer run](../spectral_50_60/README.md) got 35/38 end to end at the same cutoff, with the correct state ranked first on all 38 queries.

## Independent reference and verification

The [Mellin reference](../five_prime_validation/MELLIN_PROTOCOL.md) computed its own brackets with a larger coefficient packet, using two quadrature and scanning schedules. Both schedules agreed for all 30 states within the registered tolerance. The calculation reproduced all four ordinates for each of the four old benchmark states within `4.7e-14`. Wave-to-reference discrepancies in the new band were at most `5.12e-7` on the first three ordinates and `7.88e-7` on the fourth. These are numerical estimates using rounded catalogue inputs, with results checked under two resolutions. [Reference estimates](references.json) · [Published benchmark](https://arxiv.org/abs/1703.08863)

The protocol and predictor were registered in `8fe8d783`. The [predictions and first-three match matrices](predictions.json) were sealed in `fe1ec189` before extracting the reference packet or computing its roots. The scoring replay verified the sealed decisions using the reported decimals. The simulated readouts restored all 67,920 borrowed bytes across 90 acquisitions.

## Reproduce

Use the [pinned numerical environment](../README.md) and PARI/GP 2.17.3. The two fixtures are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B run.py predict --check
python3 -B run.py reference --check
python3 -B run.py evaluate --check
python3 -B eight_prime.py --check
```

carrier: catalytic_tape
geometry: three-root state identification and a separately measured fourth ordinate
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B run.py evaluate --check
hardware dependency: none
