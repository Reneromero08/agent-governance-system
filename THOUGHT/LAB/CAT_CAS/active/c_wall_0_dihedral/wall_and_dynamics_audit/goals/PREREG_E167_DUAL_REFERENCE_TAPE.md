# PREREG E167 - the dual-reference audio tape

**Status:** declared before the first E167 capture. E166 showed the audio chain is live
but the naive phase tape has a residual drift. E167 puts two phase-0 reference segments
around each data segment so the drift is measured inside the same capture and
interpolated at the data time.

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

**Hypothesis:** the residual drift is approximately linear over one 0.15 s cell. Two
phase-0 references at the cell edges measure it; the data phase is corrected by linear
interpolation. The corrected read error and the inverse restoration residual should be
below `0.2 rad`.

**Predicted outcome:** the zero tape is live; the small-order, random-base, and random
null tapes read with error `<0.2 rad`; the inverse restores with residual `<0.2 rad`.
The patterns are supplied by the sender; the tape does not compute them.

## The object

```text
chain:      EVO4 playback hw:1,0 -> HDA line-in hw:2,0, 48 kHz
cell:       3 segments x 0.05 s: ref0 (phase 0), data (phase theta), ref1 (phase 0)
carrier:    continuous 1 kHz; ch0 data/ref phase, ch1 phase-0 pilot
read:       ch0-ch1 phase difference in each segment; refs interpolate the drift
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

## Kill controls

The two phase-0 references are inside the same capture as the data. The inverse tape
uses `-theta`; the residual is the forward plus inverse read. The null is a random
phase vector. The small-order and random-base patterns share the tape; only the
supplied phases differ.
