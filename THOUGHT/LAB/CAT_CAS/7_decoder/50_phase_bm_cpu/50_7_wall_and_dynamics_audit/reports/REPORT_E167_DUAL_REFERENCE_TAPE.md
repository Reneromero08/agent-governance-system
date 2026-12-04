# E167 - the dual-reference audio tape

**Prereg:** `goals/PREREG_E167_DUAL_REFERENCE_TAPE.md`
**Code:** `experiments/E167_dual_reference_tape.py`
**Run:** `experiments/E167_run.txt`
**Data:** `experiments/E167_dual_reference_tape.json`

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

---

## 1. Why this run exists

E166 showed the audio chain is live but the naive phase tape has a residual drift. E167
puts two phase-0 reference segments around each data segment, measures the drift inside
the same capture, and interpolates it at the data time.

Each cell is `ref0, data, ref1` (3 x 0.05 s) on a continuous 1 kHz carrier; ch0 carries
the data/reference phase, ch1 the phase-0 pilot.

## 2. The measurement

```text
zero tape live=True mean_amp=1446.499

mode     read_err   restore_err
small    1.6424     0.2463
large    2.9273     0.1611
null     2.6117     0.5038

checks   3/9
```

The zero tape is live. The large restoration residual passes (`0.1611 < 0.2`), but the
read errors are `1.6-2.9 rad`, far above the `0.2 rad` requirement. The small and null
restoration residuals also fail.

The dual references improved one residual but did not recover the data phase. The
residual drift is not a linear function that the two references can interpolate.

## 3. Checks

```text
PASS  the zero tape is detected
FAIL  small: read error < 0.2 rad
FAIL  small: restoration residual < 0.2 rad
FAIL  large: read error < 0.2 rad
PASS  large: restoration residual < 0.2 rad
FAIL  null: read error < 0.2 rad
FAIL  null: restoration residual < 0.2 rad
FAIL  the three read errors agree within 0.1 rad
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `DUAL_REFERENCE_TAPE_READ_NOT_ESTABLISHED`.

## 4. What it means

The dual-reference readout does not fix the audio tape. The zero tape is live, and the
inverse tape restores one mode, but the absolute data phase is still distorted. The
drift is not a simple linear phase ramp over the cell.

The audio chain is a live carrier; the phase tape is not established. The E156
full-orbit control is software; this hardware tape does not bind it.

## 5. The wall

```text
1  the zero tape is live.
2  the read error is 1.6-2.9 rad, not <0.2.
3  the large residual passes (0.161), but small/null fail.
4  the dual-reference interpolation does not recover the data phase.
5  the audio tape is not established as implemented.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
