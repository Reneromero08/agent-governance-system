# E168b - the time-reversed audio tape

**Prereg:** `goals/PREREG_E168_B_TIME_REVERSED_TAPE.md`
**Code:** `experiments/E168_B_time_reversed_tape.py`
**Run:** `experiments/E168_B_run.txt`
**Data:** `experiments/E168_B_time_reversed_tape.json`

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

---

## 1. Why this run exists

E168a failed the flat-read gate at 500 Hz/0.40 s cells. E168b reads each tape forward
and time-reversed and circularly averages the cell phases, so a time-antisymmetric
drift cancels.

## 2. The measurement

```text
zero live=True amp=1371263.3

mode     read_err   restore_err
small    2.0161     0.1185
large    2.0974     0.0396
null     2.4627     0.1145

checks   5/9
```

The forward/reverse average improves the restoration residual (`0.04-0.12`) but the
read errors are `2.0-2.5 rad`, worse than E168a. The time reversal cancels a residual
component but not the absolute read mapping.

## 3. Checks

```text
PASS  the zero tape is detected in both directions
FAIL  small: read error < 0.2 rad
PASS  small: restoration residual < 0.2 rad
FAIL  large: read error < 0.2 rad
PASS  large: restoration residual < 0.2 rad
FAIL  null: read error < 0.2 rad
PASS  null: restoration residual < 0.2 rad
FAIL  the three read errors agree within 0.1 rad
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `TIME_REVERSED_TAPE_READ_NOT_ESTABLISHED`.

## 4. What it means

Time reversal is not the fix. The residual is small because the forward and inverse
tapes share the same distorted mapping; the absolute data phase is still not read.

The two-level FM sideband test remains blocked by the `<0.2 rad` gate. The audio tape
is live but not a usable phase readout.

## 5. The wall

```text
1  the zero tape is live in both directions.
2  the read error is 2.0-2.5 rad, not <0.2.
3  the residual passes; the read does not.
4  the time reversal cancels the residual, not the mapping.
5  the FM sideband test is blocked by the read gate.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
