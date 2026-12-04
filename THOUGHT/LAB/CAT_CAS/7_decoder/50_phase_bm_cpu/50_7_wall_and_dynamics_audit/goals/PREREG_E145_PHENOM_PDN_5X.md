# PREREG E145 - the Phenom 5x true-candidate drive

**Status:** declared before the formal E145 verifier run. The hardware run was launched
after the E144 2x control.

**Frame:** readout, OFF-FRAME. A physical dose-response measurement on the Phenom.

**Hypothesis:** the E144 2x true-candidate control was at chance (AUC 0.549). A 5x
true-candidate drive should raise the bound-orientation AUC if the detector's differential
sensitivity is the limit. The public mode (both candidates at 1x) remains the null: the
public tape does not bind the orientation.

**Predicted barrier:** the 5x hidden AUC rises above 0.60 (the detector sees the bound
load), but the public AUC stays at chance. The wall is the tape's information-absence,
not only the detector's sensitivity.

## The object

```text
host:      catcas, AMD Phenom II X6 1090T, Debian 13
harness:   chiral_dual_lane_fixed5.c (true candidate 5x, false 1x, orient column)
run:       no_sender, public, hidden_positive; n=8, 42 trials, seed 42, tone 200 Hz
compare:   E144 2x hidden AUC 0.549
```

## Tests

```text
T1  the detector is live: public mean > 5x no_sender mean.
T2  the public orientation AUC is at chance (<= 0.65).
T3  the 5x hidden AUC is above 0.60.
T4  the 5x hidden AUC beats the 2x hidden AUC by at least 0.05.
T5  the 5x hidden |true-false| mean is small (<= 0.005).
T6  the counts are 42 per mode with both candidate labels.
```
