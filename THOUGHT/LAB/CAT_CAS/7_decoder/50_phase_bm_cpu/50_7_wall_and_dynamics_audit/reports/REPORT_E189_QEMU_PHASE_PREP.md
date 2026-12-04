# E189 - the public algebraic-preparation information-absence test

**Prereg:** `goals/PREREG_E189_QEMU_PHASE_PREP.md`
**Code:** `experiments/E189_qemu_phase_prep.py`
**Device:** `experiments/E188_qemu_winding.c` (mode 6)
**Run:** `experiments/E189_run.txt`
**Data:** `experiments/E189_qemu_phase_prep.json`

**Frame:** bridge. It carries the E68b algebraic map, the public preparations, the random
null, and the oracle selection.

---

## 1. Why this run exists

E188 showed the phase-winding readout is live and the public scan supplies only `+d`. E189
tests the E68b algebraic-to-phase map, which recovers the order `r` of a public base, and
then records the public-preparation information-absence proof.

## 2. The E68b map control

```text
N    a   r    M     j    r_hat   map W
15   2   4    32    8      4       0
21   2   6    48    8      6       0
35   2  12    96   40     12       0
77   2  30   240  104     30       0
```

The map recovers `r` at every case. The map phase `2 pi s_x / N` has zero winding over the
measured length: the modular cycle closes. The order information is in the FFT peak, not
in the winding. The map recovers the order of the *public base*, which is a different
hidden quantity from the dihedral orientation.

## 3. The dihedral orientation test

```text
N      alg_map  alg_ramp  order  scan  even  sign  random | oracle  public
64       -4       +3       +4    +13    0   -14    +2    | 1.00    0.50
128      -4       +3       +4    +29    0   -38    -2    | 1.00    0.50
256      -4       +3       +4    +57    0   -67    -3    | 1.00    0.50
512      -4       +3       +4   +113    0  -133    +2    | 1.00    0.50
```

Every public preparation is bit-identical for the `d` and `N-d` instances, and every one
scores 0.50 on the paired label. The scan ramp is bit-identical to the oracle-`d` ramp and
has winding `+d`, but it is applied to both orientations. The oracle selection between
`+d` and `-d` is the only 1.00.

## 4. The information-absence proof

Let `D = (a, N, s)` be the public data. The orientation swap `sigma: d <-> N-d` leaves `D`
invariant because `s(x) = s(N-x)` and `a, N` are unchanged. Every public preparation `P`
is a function of `D`, so `P(sigma D) = P(D)`. The device readout `R` is deterministic, so
`R(P(sigma D)) = R(P(D))`. On the balanced pair `{d, N-d}`, the prediction is one fixed
label; the accuracy is exactly `1/2`.

The oracle preparation `O(d) = +d`-ramp, `O(N-d) = -d`-ramp is not `sigma`-invariant and
scores 1. The missing resource is the orientation bit, not the map, the readout, or the
carrier. This is an information-absence proof, not a compute bound.

## 5. What it means

No public preparation supplies the sign of the ramp. The E68b map recovers the order of a
public base but not the dihedral orientation. The remaining wall is the public/hidden
information boundary, and the algebraic route is closed at the preparation.

Verdict: `PUBLIC_PREPARATION_SIGN_INFORMATION_ABSENT`.

## 6. Checks

```text
PASS  76/76
```

The checks cover the E68b order recovery, the map winding, the SHA-256 map tape, the table
identity, the public-phase identity, the scan, the symmetric peak pair, every signed
winding, the oracle selection, every public paired accuracy, the scan-equals-oracle-d
identity, the phase-tape SHA-256, the layout, RESTORE, and the no-jackpot clause.

## Next step

```text
carrier: qemu_phase
geometry: a phase-sensitive oracle coupling that does not read the public table
tape-native loop: prepare -> winding -> read -> uncompute -> SHA verify
repro: python3 experiments/E190_qemu_oracle_coupling.py (planned)
hardware dependency: none (QEMU device)
```

The public preparation is closed by the invariance proof. The only escape is a preparation
that does not read the public data, i.e., a phase-sensitive oracle coupled to the hidden
label. The 50.14 construction would have to be that oracle; if it cannot be, the line is
closed at the information boundary.

No jackpot.
