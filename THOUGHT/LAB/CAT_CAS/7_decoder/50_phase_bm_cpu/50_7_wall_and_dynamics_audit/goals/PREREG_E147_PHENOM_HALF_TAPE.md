# PREREG E147 - the Phenom half-frequency public tape

**Later (E152/E153, 2026-12-02):** E152's Wine compatibility lane showed the half
hidden control live (0.965, candidate hidden 0.938), but E153 reran it natively on the
Phenom: 0.611 / null 0.679, NOT LIVE; candidate hidden 0.406 / null 0.580, NOT LIVE.
The Wine result did not reproduce. The half public remains null (0.600 Wine, 0.512
native E147). The prediction that the hidden half control would not be live is restored
for the native carrier.

**Status:** declared before the formal E147 verifier run. The hardware run was launched
after the E146 16x magnitude result and the flat phase check.

**Frame:** readout, OFF-FRAME. A physical public-tape re-encoding test on the Phenom.

**Hypothesis:** the half-frequency sign pattern `cos(pi * (c*k mod N) / N)` is odd under
the fold, unlike the even `cos(2 pi * (c*k mod N) / N)`. Driving it as a heavy/light
pattern might carry the true candidate's sign through the PDN sideband, raising the
public orientation AUC while the 16x hidden control stays live.

**Predicted barrier:** the half-frequency pattern is still an `r`-periodic value
encoding, not the quadrature channel. The half-public AUC stays at chance, matching the
even public null; the detector is live (hidden control above chance), but the tape does
not carry the orientation.

## The object

```text
host:      catcas, AMD Phenom II X6 1090T, Debian 13
harness:   chiral_dual_lane_half.c (half-frequency sign drive, 255/1 heavy-light)
run:       no_sender, public, hidden_positive (16x), half_public; n=8, 42 trials, seed 42
readout:   per-candidate lock-in magnitude; paired true-vs-false AUC
```

## Tests

```text
T1  the detector is live in this run (half_public mean > 5x no_sender mean).
T2  the even public AUC is at chance (<= 0.65).
T3  the half-public AUC is at chance (<= 0.65).
T4  the half-public AUC does not beat the even public by more than 0.05.
T5  the 16x hidden control is above chance (> 0.60).
T6  the counts are 42 per mode with both candidate labels.
```
