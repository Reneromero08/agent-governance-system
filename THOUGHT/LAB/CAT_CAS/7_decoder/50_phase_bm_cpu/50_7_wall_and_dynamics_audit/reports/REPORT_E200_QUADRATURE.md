# E200 - the algebraic-orbit quadrature sign at the boundary

**Prereg:** `goals/PREREG_E200_QUADRATURE.md`
**Code:** `experiments/E200_quadrature.py`
**Run:** `experiments/E200_run.txt`
**Data:** `experiments/E200_quadrature.json`

**Frame:** bridge. It carries the E68b quadrature sign and the orientation test.

---

## 1. Why this run exists

The E68b I/Q map has a quadrature sign: the real-only FFT has `+/-` peaks, the I/Q FFT has
one. That sign is the last untested public feature. If it is the `d` vs `N-d` orientation,
the public source is not closed.

## 2. The map

```text
N    r    M     j    peak  q
64   16   128   8     8    +1
128  32   256   120   40   +1
256  64   512   248   40   +1
512  128  1024  248   232  +1
```

The map uses `(a,N)`, not the dihedral table. The quadrature sign is `+1` for every case.
The recovered order `r` matches the true order.

## 3. The test

The d and N-d tables are bit-identical. The quadrature sign is the same for both, so the
candidate predicts one label and scores 0.500 on the balanced pair. The host oracle is 1.000;
the random 0.508.

## 4. The closure

The quadrature sign is a public bit of the algebraic orbit, not the dihedral orientation.
The public source is now closed: the even table, the higher-order lift, and the E68b
quadrature sign all score 0.500 on the pair.

Verdict: `QUADRATURE_SIGN_PUBLIC_NO_ORIENTATION`.

## 5. Checks

```text
PASS  15/15
```

The checks cover the four recovered orders, the four table identities, the public
quadrature sign, the candidate, the host oracle, the random control, the device fidelity, the
SHAs, and the no-jackpot clause.

## Next step

```text
carrier: software_orbit
geometry: the E68b quadrature sign is a public bit; it is identical for d and N-d
tape-native loop: a^x -> I/Q FFT -> quadrature sign -> classifier -> no orientation
repro: python3 experiments/E200_quadrature.py
hardware dependency: none (software + QEMU readout)
```

The public source is closed. The only escape is a non-public source (E192); no measured
physical channel supplies it. No general RSA break and no `poly(log N)` route. No jackpot.
