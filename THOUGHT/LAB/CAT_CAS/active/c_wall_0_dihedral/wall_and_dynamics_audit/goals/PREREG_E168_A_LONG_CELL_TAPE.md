# PREREG E168a - the long-cell audio tape

**Status:** declared before the first E168a capture. E167's dual-reference tape failed
the read gate at 1 kHz/0.15 s cells. E168a uses a lower carrier and longer cells:
500 Hz, 0.40 s cell, 0.20 s read window.

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

**Hypothesis:** the residual phase distortion at 1 kHz is a short-cell/clock effect.
A 500 Hz carrier with 0.40 s cells and a 0.20 s window should read and restore below
0.2 rad. The small-order, random-base, and random-phase null patterns share the tape.

**Predicted outcome:** the zero tape is live; the read error and restoration residual
are below 0.2 rad for all three patterns. This is the stability gate for E168b, the
two-level FM sideband test.

## The object

```text
chain:      EVO4 playback hw:1,0 -> HDA line-in hw:2,0, 48 kHz
carrier:    continuous 500 Hz; ch0 data phase, ch1 phase-0 pilot
cell:       0.40 s tone + 0.05 s gap; 8 cells
read:       0.20 s lock-in window centered in each cell; ch0-ch1 phase
small:      a=15, order 16, theta_i = 2*pi*(a^i mod 256)/256
large:      a=3, order 64, theta_i = 2*pi*(a^i mod 256)/256
null:       uniform random theta_i
control:    E156 full-orbit is software; this is the audio hardware tape
```

## Tests

```text
T1  the zero tape is detected.
T2  the small-order read error < 0.2 rad.
T3  the large read error < 0.2 rad.
T4  the null read error < 0.2 rad.
T5  the small restoration residual < 0.2 rad.
T6  the large restoration residual < 0.2 rad.
T7  the null restoration residual < 0.2 rad.
T8  the three read errors agree within 0.1 rad.
T9  no jackpot, no general RSA, no poly(log N) claim.
```
