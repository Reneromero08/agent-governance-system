# PREREG E159 - the native arithmetic phase-drive probe on the Phenom E151 channel

**Status:** declared before the formal E159 analysis. The hardware run was launched on
2026-12-02 at 17:18 on `catcas-ts` after the decision to test whether the E151 phase
channel follows an arithmetic phase or only the sender's drive phase. This is a
replication prereg, not a pre-data declaration; the raw run is `E159_run.txt`.

**Frame:** readout, OFF-FRAME. A physical phase-channel test, not a forward bridge.

**Hypothesis:** the E151 channel is sender-owned. If the drive phase is computed from a
public arithmetic value `a^x mod N`, the receiver still tracks the sender's phase, and
the arithmetic target is indistinguishable from a random phase-source null. The
small-order arithmetic control and the large-order arithmetic target should both track
with the same circular concentration as the null.

**Predicted outcome:** the preflight is live; the small-order (a=15, order 16), the
large-order (a=3, order 64), and the random phase null all have circular resultant
`R ~ 0.99`, circular std `~0.13 rad`, and a common channel offset `~-1.4 rad`. The
large-order arithmetic target is not distinguishable from the null. This is a negative:
the channel transmits the sender's phase, not an arithmetic phase source.

## The object

```text
host:        catcas-ts, Phenom II X6 1090T
sender:      core 4, receiver core 2, 200 Hz square wave, n=8, N=256
harness:     chiral_dual_lane_arith_phase.c (E151 phase channel)
small:       a=15, order 16, phase = (a^x mod 256)/256
large:       a=3, order 64, phase = (a^x mod 256)/256
null:        uniform random phase in [0,1), same magnitude pattern
measure:     lock-in I/Q at 200 Hz; phase = atan2(Q,I)
statistic:   circular difference measured - drive; R, circular std, mean offset
control:     the E156 full-orbit is the software small-order reference, not this n=8 run
```

## Tests

```text
T1  the preflight is live (drive/no_sender > 1.5).
T2  the small-order arithmetic phase tracks the drive (R > 0.8).
T3  the large-order arithmetic phase tracks the drive (R > 0.8).
T4  the phase-source null tracks the drive (R > 0.8).
T5  the three R values agree within 0.05.
T6  the three circular std values agree within 0.05 rad.
T7  the three mean offsets agree within 0.10 rad.
T8  the large-order target is not distinguishable from the null
    (R difference < 0.05 and mean-offset difference < 0.10 rad).
T9  the small-order control is not distinguishable from the large-order target
    (R difference < 0.05 and circular-std difference < 0.05 rad).
T10 no arithmetic binding, no general RSA, no poly(log N) claim.
```

## Kill controls

The phase-source null is the same magnitude pattern with a random phase. The small-order
control and the large-order target share the same amplitude pattern; only the phase
value differs. The preflight rejects a dead channel. A pass means the channel follows
the sender's phase in all three cases; the arithmetic phase is not bound.
