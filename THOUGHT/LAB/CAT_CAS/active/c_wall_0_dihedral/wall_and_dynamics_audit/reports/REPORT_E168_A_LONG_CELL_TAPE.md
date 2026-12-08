# E168a - the long-cell audio tape

**Prereg:** `goals/PREREG_E168A_LONG_CELL_TAPE.md`
**Code:** `experiments/E168_A_long_cell_tape.py`
**Run:** `experiments/E168_A_run.txt`
**Data:** `experiments/E168_A_long_cell_tape.json`

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

---

## 1. Why this run exists

E167's dual-reference tape failed at 1 kHz/0.15 s cells. E168a lowers the carrier to
500 Hz and lengthens the cell to 0.40 s with a 0.20 s read window. It is the stability
gate for E168b, the two-level FM sideband test.

## 2. The measurement

```text
zero tape live=True mean_amp=1366117.825

mode     read_err   restore_err
small    1.0188     0.0905
large    1.3629     0.2872
null     1.8653     0.0483

checks   4/9
```

The zero tape is live. The restoration residual is below the gate for small and null
(`0.0905`, `0.0483`), but the large residual is `0.2872`. The read errors are
`1.0-1.9 rad`, still far above the `0.2 rad` gate.

The long cell did not fix the absolute read. The residual is small because the inverse
cancels the same distorted mapping, not because the data phase is read.

## 3. Checks

```text
PASS  the zero tape is detected
FAIL  small: read error < 0.2 rad
PASS  small: restoration residual < 0.2 rad
FAIL  large: read error < 0.2 rad
FAIL  large: restoration residual < 0.2 rad
FAIL  null: read error < 0.2 rad
PASS  null: restoration residual < 0.2 rad
FAIL  the three read errors agree within 0.1 rad
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `LONG_CELL_TAPE_READ_NOT_ESTABLISHED`.

## 4. What it means

The lower frequency and longer cell improve the restoration residual but not the
absolute read. The audio tape still does not pass the flat-read gate.

E168b, the two-level FM sideband test, is **not run**. Nesting an FM carrier on a
distorted read would multiply the distortion; the gate is a prerequisite.

The next readout attempt is time-reversed playback or a different carrier/readout, not
a deeper cell.

## 5. The wall

```text
1  the zero tape is live.
2  the read error is 1.0-1.9 rad, not <0.2.
3  the small/null residual passes; the large residual fails.
4  the inverse cancels the distorted mapping, not the data.
5  the FM nesting is blocked by the read gate.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
