# PREREG E169 - the single-tone-per-capture tape

**Status:** declared before the first E169 capture. E166-E168b failed because the
sequential cell/tape readout distorted the absolute phase. E169 abandons the averaging
readout and uses one stereo tone per capture: ch0 data phase, ch1 phase-0 reference in
the same 0.4 s window.

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

**Hypothesis:** the single-tone capture, with the reference in the same window, cancels
the channel phase and the clock drift. The read/restore error should be below 0.2 rad.

**Predicted outcome:** the zero tone is live; the small-order, random-base, and random
phase null tapes pass the flat-read gate. If they do, the two-level FM sideband test is
next. If not, the audio readout is closed for this chain.

## The object

```text
chain:      EVO4 playback hw:1,0 -> HDA line-in hw:2,0, 48 kHz
tone:       1.0 s stereo 1 kHz; ch0 data phase, ch1 phase-0 reference
window:     0.4 s fixed inside the tone
cell:       one capture per phase; 8 cells per pattern
small:      a=15, order 16
large:      a=3, order 64
null:       uniform random phases
zero:       one phase-0 capture for the channel phase
```

## Tests

```text
T1  the zero tone is detected.
T2  the small-order read error < 0.2 rad.
T3  the large read error < 0.2 rad.
T4  the null read error < 0.2 rad.
T5  the small restoration residual < 0.2 rad.
T6  the large restoration residual < 0.2 rad.
T7  the null restoration residual < 0.2 rad.
T8  the three read errors agree within 0.1 rad.
T9  no jackpot, no general RSA, no poly(log N) claim.
```
