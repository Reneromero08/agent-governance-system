# PREREG E168b - the time-reversed audio tape

**Status:** declared before the first E168b capture. E168a failed the flat-read gate at
500 Hz/0.40 s cells (read 1.02/1.36/1.87 rad). E168b reads each tape forward and
time-reversed and averages the phases, so a time-antisymmetric drift cancels.

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

**Hypothesis:** the residual phase drift is approximately time-antisymmetric over the
tape. The forward and reverse reads of the same cell have opposite drift; their
circular average removes it. The read/restore error should fall below 0.2 rad.

**Predicted outcome:** the zero tape is live; the small-order, random-base, and random
null tapes pass the flat-read gate. If they do, E169 is the two-level FM sideband test.
If not, the audio tape readout remains unestablished.

## The object

```text
chain:      EVO4 playback hw:1,0 -> HDA line-in hw:2,0, 48 kHz
carrier:    continuous 500 Hz; ch0 data phase, ch1 phase-0 pilot
cell:       0.40 s tone + 0.05 s gap; 8 cells
read:       0.20 s window; forward and time-reversed captures; circular average
small:      a=15, order 16
large:      a=3, order 64
null:       uniform random phases
```

## Tests

```text
T1  the zero tape is detected in both directions.
T2  the small-order read error < 0.2 rad.
T3  the large read error < 0.2 rad.
T4  the null read error < 0.2 rad.
T5  the small restoration residual < 0.2 rad.
T6  the large restoration residual < 0.2 rad.
T7  the null restoration residual < 0.2 rad.
T8  the three read errors agree within 0.1 rad.
T9  no jackpot, no general RSA, no poly(log N) claim.
```
