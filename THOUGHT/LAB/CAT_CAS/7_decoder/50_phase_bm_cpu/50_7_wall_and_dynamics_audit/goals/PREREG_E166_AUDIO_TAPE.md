# PREREG E166 - audio as the catalytic tape

**Status:** declared before the first E166 capture. The EVO4/HDA audio chain is live
(E154/E155). E166 uses the audio chain as a physical phase tape: write a 16-tone phase
vector, read it, write the inverse, read it, and verify restoration.

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

**Hypothesis:** the audio chain can carry a 16-phase vector, read it after a
reference subtraction, and restore it by the inverse phase vector. The small-order
arithmetic pattern, the random-base pattern, and the random-phase null all read and
restore; the tape is a faithful carrier, not an order computer.

**Predicted outcome:** the read error and the restoration residual are below `0.2 rad`
for all three patterns. The small-order and random-base patterns are supplied by the
sender; the tape does not compute them. The random null matches the random base.

## The object

```text
chain:      EVO4 playback hw:1,0 -> HDA line-in hw:2,0, 48 kHz
tape:       16 tones, f_i = 500 + i*100 Hz, 1.0 s chord, 0.02 amplitude each
write:      phase vector theta_i in the chord
read:       lock-in phase at each f_i; subtract the reference chord (theta=0)
restore:    write -theta_i; read; residual = wrap(read_forward + read_inverse)
small:      a=15, order 16, theta_i = 2*pi*(a^i mod 256)/256
large:      a=3, order 64, theta_i = 2*pi*(a^i mod 256)/256
null:       uniform random theta_i
control:    E156 full-orbit is software; this is the audio hardware tape
```

## Tests

```text
T1  the reference chord is detected (live).
T2  the small-order read error < 0.2 rad.
T3  the large read error < 0.2 rad.
T4  the null read error < 0.2 rad.
T5  the small restoration residual < 0.2 rad.
T6  the large restoration residual < 0.2 rad.
T7  the null restoration residual < 0.2 rad.
T8  the three read errors agree within 0.1 rad (no arithmetic advantage).
T9  no jackpot, no general RSA, no poly(log N) claim.
```

## Kill controls

The reference chord subtracts the channel phase. The inverse chord is the uncompute.
The null is a random phase vector with the same tones. The small-order and random-base
patterns share the tape; only the supplied phases differ. A pass means the audio tape
reads and restores a phase vector; it does not mean the tape computes the order.
