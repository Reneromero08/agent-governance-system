# E187 - the hidden-factor label test

**Prereg:** `goals/PREREG_E187_QEMU_HIDDEN_FACTOR.md`
**Code:** `experiments/E187_qemu_hidden_factor.py`,
`experiments/E187_qemu_hidden_factor.c`
**Build:** `experiments/E182_build_qemu.sh` with `DEVICE_C=E187_qemu_hidden_factor.c`
**Run:** `experiments/E187_run.txt`
**Data:** `experiments/E187_qemu_hidden_factor.json`

**Frame:** bridge. It carries the public table factors, the two scan-step factors, the
random null, and the conditional oracle factors.

---

## 1. Why this run exists

E186 removed the `O(N^2)` coupling representation: the public factor carries the public
sign pattern in `O(N)`. The next question is whether that factor can carry the hidden
orientation, `d` versus `N-d`. The score table is even, so the two orientations produce
bit-identical public data. E187 measures the paired label accuracy of the public factors,
the scan-step factors, the random null, and the conditional oracle.

## 2. The measurement

```text
N      public table   public step   random   oracle
64       0.50           0.50        0.50     1.00
128      0.50           0.50        0.50     1.00
256      0.50           0.50        0.50     1.00
512      0.50           0.50        0.50     1.00
```

The margins show why the accuracy is the right metric:

```text
N      public table |m|   public step |m|   random |m|   oracle |m|
64       0.122              1.188            0.172       1.188
128      0.083              1.094            0.072       1.094
256      0.093              1.109            0.073       1.109
512      0.033              1.117            0.074       1.117
```

The public scan-step factor is the step at the detected peak `d`. It has exactly the
oracle's margin (1.188 at N=64), but it applies the same step to both orientations, so it
is right on the `d` instance and wrong on the `N-d` instance: 0.50. The oracle selection
applies `o_d` to the `d` instance and `o_nd` to the `N-d` instance; that choice requires
the hidden label and reaches 1.00.

The margin is not the information. The selection is.

## 3. The wall

```text
1  the d and N-d score tables are bit-identical at every table seed.
2  the full scan returns d for both orientations.
3  every public factor is the same vector for both orientations.
4  every public factor and the random null score 0.50 on the paired label.
5  only the conditional oracle selection scores 1.00.
6  the device carries every factor exactly; the tape restores.
```

The remaining wall is the public/hidden information boundary. The carrier is faithful, the
representation is `O(N)`, and the label is absent from the public data. No general RSA
break and no `poly(log N)` order route.

Verdict: `HIDDEN_FACTOR_LABEL_INFORMATION_ABSENT`.

## 4. Checks

```text
PASS  44/44
```

The checks cover the table identity, the full scan, the device carry, the public table
accuracy, the public scan-step accuracy, the random null, the oracle selection, the oracle
margin, the SHA-256 factor tape, the null-scale public margins, the region layout,
RESTORE, and the no-jackpot clause.

## 5. What it means

The device line is now saturated. The carrier is faithful (E184/E186/E187), the
representation is `O(N)` (E186), and the hidden label is information-absent from the public
data (E187, confirming the E177/E178 wall at the factor level). More device modes cannot
supply the missing bit; only a preparation channel that does not read the public data can.

## Next step

The only open question in the record is the 50.14 re-encoding:

```text
Can the 50.14 construction be re-encoded so a phase-resolving substrate reaches the
quadrature channel in polynomial shots, or is the dihedral fold genuine bedrock?
```

E188 should be a candidate re-encoding test, not another coupling or readout mode. The
preparation channel is the only remaining place the orientation bit could enter.

```text
carrier: qemu_phase
geometry: an explicit factor tape for a candidate 50.14 re-encoding
tape-native loop: write -> Gibbs -> sample -> read -> uncompute -> SHA verify
repro: python3 experiments/E188_qemu_reencoding.py (planned)
hardware dependency: none (QEMU device)
```

No jackpot.
