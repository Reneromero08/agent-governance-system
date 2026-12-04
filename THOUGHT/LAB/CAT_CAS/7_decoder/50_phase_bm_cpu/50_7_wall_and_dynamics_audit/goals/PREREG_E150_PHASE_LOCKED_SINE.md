# PREREG E150 - the phase-locked sine I/Q readout

**Status:** declared before the formal E150 verifier run. The data are the E149 sine CSV
(I/Q already recorded); E150 is the phase-locked readout.

**Frame:** readout, OFF-FRAME. A physical phase-locked I/Q test on the Phenom.

**Hypothesis:** the magnitude-only sine hint (AUC 0.561, p 0.583) might be noise-limited;
the lock-in I/Q phase of the true-vs-false candidate might carry the orientation that the
magnitude misses.

**Predicted barrier:** the phase difference is flat (mean ~0, p > 0.05, CI includes 0)
for the public, sine, and even the 16x hidden drive. The 16x load transmits through the
magnitude, not the phase. The phase channel is not the sine quadrature.

## The object

```text
data:      E149_dual_lane_sine.csv (I/Q per candidate, 4 modes, 42 trials, seed 42)
readout:   dphi = wrap(atan2(Q0,I0) - atan2(Q1,I1)); mean, CI, permutation p
compare:   E149 magnitude AUCs (public 0.519, sine 0.561, hidden 0.768)
exact:     toy base 3 mod 256, r=64; pow and minimality
```

## Tests

```text
T1  the public phase difference is flat (|mean| < 0.1 rad, p > 0.05).
T2  the sine phase difference is flat (|mean| < 0.1 rad, p > 0.05).
T3  the hidden phase difference is flat (|mean| < 0.1 rad, p > 0.05).
T4  the phase concentration is high (> 0.9) in all modes.
T5  the E149 magnitude hidden is live while the sine magnitude is not significant;
    the phase adds no significant effect.
T6  the exact toy order check passes; the phase is not an order.
```
