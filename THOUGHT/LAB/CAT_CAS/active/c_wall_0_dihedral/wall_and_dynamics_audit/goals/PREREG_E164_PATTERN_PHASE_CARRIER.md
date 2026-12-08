# PREREG E164 - the pattern-rotation hardware carrier

**Status:** declared before the formal E164 analysis. The hardware run was launched on
2026-12-02 at 17:55 on `catcas-ts`. The E151-derived harness keeps the drive gate fixed
and rotates the operand pattern by the public arithmetic value. This is a different
carrier-state encoding from the E159 drive phase.

**Frame:** readout, OFF-FRAME. A physical carrier-pattern test, not a forward bridge.

**Hypothesis:** the E151 channel follows the drive gate phase, not the operand pattern
rotation. If the pattern is a phase source, the receiver lock-in phase should track the
rotation. If it is not, the circular resultant will be low and the small/large/null
modes will be indistinguishable.

**Predicted outcome:** the preflight is live; the small, large, and random-null pattern
rotations all have low `R` (`~0.03-0.12`) and large circular std (`~2-2.6 rad`). The
pattern rotation is not a phase source. The small-order pattern control also fails, so
this is a negative for the pattern carrier, not just the random base.

## The object

```text
host:        catcas-ts, Phenom II X6 1090T
sender:      core 4, receiver core 2, 200 Hz, n=8, N=256
harness:     chiral_dual_lane_pattern_phase.c
drive:       gate phase fixed at 0; only the operand pattern is rotated
small:       a=15, order 16, rotation = (a^x mod 256)/256
large:       a=3, order 64, rotation = (a^x mod 256)/256
null:        uniform random rotation, same magnitude pattern
measure:     lock-in I/Q at 200 Hz; phase = atan2(Q,I)
statistic:   circular difference measured - rotation; R, circular std, mean offset
control:     the E156 full-orbit is the software reference; this is the hardware test
```

## Tests

```text
T1  the preflight is live (drive/no_sender > 1.5).
T2  the small pattern rotation is not tracked (R < 0.2).
T3  the large pattern rotation is not tracked (R < 0.2).
T4  the random pattern null is not tracked (R < 0.2).
T5  the small-order pattern is not a live phase source (R < 0.5).
T6  the three modes are indistinguishable by low R and large cstd
    (all R < 0.2, all cstd > 1.5 rad).
T7  the measured phase is not the drive rotation (the circular R is low).
T8  no jackpot, no general RSA, no poly(log N) claim.
```

## Kill controls

The pattern rotation is a public arithmetic value; the null is a random rotation of the
same magnitude pattern. The small-order pattern is the E156-style control. The drive
gate is fixed at 0 for every trial, so a high R would mean the carrier pattern, not the
gate, is the phase source. A low R means the pattern is not the source.
