# PREREG E146 - the Phenom 16x true-candidate drive

**Status:** declared before the formal E146 verifier run. The hardware run was launched
after the E145 5x control.

**Frame:** readout, OFF-FRAME. A physical dose-response measurement on the Phenom.

**Hypothesis:** the 5x true-candidate control was marginal (AUC 0.658). A 16x drive, above
the harness's 5x clamp, should make the bound-orientation control clearly live (AUC >=
0.75) if the detector's differential sensitivity is the limit. The public mode stays the
null: the public tape carries no orientation.

**Predicted barrier:** the 16x hidden control is live, but the public orientation AUC
remains at chance. The detector is sensitive; the wall is the tape's information-absence.

## The object

```text
host:      catcas, AMD Phenom II X6 1090T, Debian 13
harness:   chiral_dual_lane_fixed16.c (true candidate 16x, false 1x)
run:       no_sender, public, hidden_positive; n=8, 42 trials, seed 42, tone 200 Hz
compare:   E144 2x AUC 0.549; E145 5x AUC 0.658
```

## Tests

```text
T1  the detector is live: public mean > 5x no_sender mean.
T2  the public orientation AUC is at chance (<= 0.65).
T3  the 16x hidden AUC is live (>= 0.75).
T4  the 16x hidden AUC beats the 5x hidden AUC by at least 0.05.
T5  the hidden true-false mean is positive and the true>false fraction > 0.6.
T6  the counts are 42 per mode with both candidate labels.
```
