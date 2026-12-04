# PREREG E144 - the Phenom dual-lane PDN sideband

**Status:** declared before the formal E144 verifier run. The hardware run was launched
after the harness fixes (true-candidate 2x amplification, orientation labels, lane labels).

**Frame:** readout, OFF-FRAME. A physical wall measurement on the connected Phenom.

**Hypothesis:** the dual-lane PDN lock-in on the Phenom (senders on CPUs 4/5, receiver on
CPU 2) might read the public fold orientation through the shared power-delivery network.
The harness drives the two candidate signs, measures the per-candidate lock-in magnitude,
and has a same/no-sender baseline plus a true-candidate 2x hidden control.

**Predicted barrier:** the detector is live to the presence of the drive, but the
candidate sign is a common-mode load; the public orientation AUC is at chance, and the
2x true-candidate control is also at chance. The PDN sideband carries the drive, not the
orientation. The dual-lane route is a null at this configuration.

## The object

```text
host:      catcas, AMD Phenom II X6 1090T, Debian 13, isolcpus 2-5
harness:   chiral_dual_lane_fixed.c (fullcontrol + true-candidate 2x + orient column)
run:       no_sender, public, hidden_positive; n=8, 42 trials, seed 42, tone 200 Hz
readout:   per-candidate lock-in magnitude (I/Q), paired true-vs-false
```

## Tests

```text
T1  the detector is live: public mean > 5x no_sender mean.
T2  the public orientation AUC is at chance (<= 0.65).
T3  the 2x true-candidate hidden AUC is at chance (<= 0.65).
T4  the public |true-false| mean is small (<= 0.005).
T5  the hidden |true-false| mean is small (<= 0.005).
T6  the sample counts are 42 per mode with both candidate labels.
```
