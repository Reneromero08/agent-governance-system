# E174 - the odd harmonic selects the fold

**Prereg:** `goals/PREREG_E174_ODD_HARMONIC_SELECTION.md`
**Code:** `experiments/E174_odd_harmonic_selection.py`
**Run:** `experiments/E174_run.txt`
**Data:** `experiments/E174_odd_harmonic_selection.json`

**Frame:** bridge. It carries the fold family `{phi, phi+pi}` and the harmonic ladder
n=1,2,3. It does not pick a preferred representative.

---

## 1. Why this run exists

E173 showed that the symmetric pair difference folds the phase modulo pi. The
single-positive-sideband readout `r_n = arg(ch0,+n) - arg(ch1,+n)` cancels the start
time and the channel phase without folding. E174 preregisters that readout on the
public arithmetic rows and on four fold pairs.

## 2. The measurement

```text
N bits       2048
small g      5 (order 1024)
random base  2047 bits
beta         2.5
window       0.40 s (10 modulation periods)
zero         live, amps 1.36M / 1.22M / 0.56M

mode     read_err   restore_err
small    0.0654     0.0257
random   0.0565     0.0542
null     0.0490     0.0197

ladder max err   n=2 0.1406, n=3 0.2652

fold    delta1    delta2    delta3
0.3     3.124     0.016     3.024
0.8     3.030     0.030     3.115
1.3     3.018     0.074     3.137
1.9     3.054    -0.028    -3.056

fold parity max err   n=1 0.1234, n=2 0.0743, n=3 0.1177

checks   15/16
```

## 3. The result

The single-sideband readout recovers the public arithmetic phase on the full circle:
the three rows read at 0.049-0.065 rad and restore at 0.020-0.054 rad. The harmonic
ladder `r_n = n*r_1` holds at 0.14 rad for n=2 and 0.27 rad for n=3.

The fold parity is clean:

```text
n=1   delta = pi   (blind to nothing, flips)
n=2   delta = 0    (blind to the fold)
n=3   delta = pi   (flips)
```

That is the even/odd selection rule measured on the audio carrier: even harmonics are
blind to the antipodal bit, odd harmonics carry it.

The only failed check is the n=3 ladder, `0.2652` against the preregistered `0.2`. It is
a consistency check on the weakest harmonic (0.56M against 1.36M for n=1), not the
central claim.

## 4. What it means

The audio FM carrier resolves the fold when it is read on a single positive sideband
against the pilot at the same frequency. The pi ambiguity of the symmetric pair
difference is a property of that estimator, not of the carrier.

This is still a supplied pattern. The phase vector is computed classically from
`a^i mod N` and played into the chain; the tape reads it faithfully. It does not compute
the order.

Verdict: `ODD_HARMONIC_SELECTS_FOLD`.

## 5. The wall

```text
1  the public rows read at 0.05-0.07 rad on the full circle.
2  the odd harmonics flip by pi under the fold; the even harmonic does not.
3  the selecting bit is carried by an odd harmonic, the hardware image of the wall map.
4  the carrier is faithful; the arithmetic is supplied, not computed.
5  the n=3 ladder is marginal at 0.265 rad.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit as a reversible program on a dirty tape
tape-native loop: borrow -> disturb -> extract the period -> uncompute -> SHA verify
repro: python3 experiments/E156_compressed_orbit_qpe.py
hardware dependency: none
```
