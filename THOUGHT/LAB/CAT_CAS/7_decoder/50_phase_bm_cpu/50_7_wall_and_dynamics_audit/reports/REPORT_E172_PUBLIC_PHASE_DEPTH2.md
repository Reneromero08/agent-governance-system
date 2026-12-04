# E172 - the public arithmetic phase at depth 2

**Prereg:** `goals/PREREG_E172_PUBLIC_PHASE_DEPTH2.md`
**Code:** `experiments/E172_public_phase_depth2.py`
**Run:** `experiments/E172_run.txt`
**Data:** `experiments/E172_public_phase_depth2.json`

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families and the second sideband pair.

---

## 1. Why this run exists

E170 passed the first sideband pair for supplied phases. E172 asks whether the depth-2
pair reads a public arithmetic phase `phi_i = 2*pi*(a^i mod N)/N` for the E156
small-order base and a 2047-bit random base.

## 2. The measurement

```text
N bits       2048
small g      5 (order 1024)
random base  2047 bits
zero         live
spreads      small 2.181, random 1.666, null 1.226

mode     read_err   restore_err
small    3.1193     0.0595
random   0.0245     1.4812
null     0.0829     0.0920

checks   8/11
```

## 3. What the per-cell data shows

```text
small   read  [-0.0019, 0.0287, -0.0207, -0.0281, 0.0354, 3.1193, 0.0216, -0.0261]
random  resid [-0.0454, -0.0297, -0.0668, 1.4812, -0.0113, 0.0026, 0.0176, -0.0385]
```

The small row is correct on 7/8 cells; cell 5 sits at `+pi`, so it is a representative
flip, not a read error. The random row is correct on 7/8 inverse cells; cell 3 is a
single inverse outlier at 1.48 rad.

The E172 pilot E171 had the same two problems in a worse form: the depth-2 branch
estimator used a `pi/2` offset (the two representatives differ by `pi`), and the
random-base row used base 2 at 8 cells on a 2048-bit modulus, so every phase was a
leading zero. E171 is a pilot, not a result.

## 4. What it means

The preregistered metric compared raw representatives, so it is representative-
sensitive. Corrected in software, the branch estimator is exact, and the first pair
reads the public rows at 0.02-0.04 rad. The second pair is also structurally redundant
for a phase already folded modulo pi, because `2*phi mod pi` is a function of
`phi mod pi`.

Verdict: `DEPTH2_PUBLIC_PHASE_METRIC_INVALID`.

## 5. The wall

```text
1  the first pair reads the public rows; the depth-2 branch metric was wrong.
2  the second pair adds no information about a mod-pi phase.
3  the public phases are still supplied by the sender.
4  no order is computed; no general RSA break; no poly(log N) order route.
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
