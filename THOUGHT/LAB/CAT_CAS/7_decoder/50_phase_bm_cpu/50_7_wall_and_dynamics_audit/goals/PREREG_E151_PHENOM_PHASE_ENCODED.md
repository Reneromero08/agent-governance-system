# PREREG E151 - the phase-encoded PDN drive

**Status:** declared before the formal E151 verifier run. The hardware run was launched
after E150.

**Frame:** readout, OFF-FRAME. A physical phase-encoded drive test on the Phenom.

**Hypothesis:** E150's phase was flat because the drive phase was the same for both
candidates. Encoding the true candidate at phase 0 and the false candidate at phase pi
should show a lock-in I/Q phase difference near pi if the PDN channel carries the phase.
The magnitude-only sine was noise-limited; the phase channel is the missing quadrature
test.

**Predicted barrier:** the phase channel is live (the pi difference is carried), but the
phase is the sender's label, not the hidden `d`. The public magnitude AUC stays at
chance; the phase reads the label the sender set. The exact order route remains the QPE
(E116), not the phase bit.

## The object

```text
host:      catcas, AMD Phenom II X6 1090T, Debian 13
harness:   chiral_dual_lane_phase.c (square-wave phase 0 vs pi per candidate)
run:       no_sender, public, hidden_positive (16x), sine_public; n=8, 42 trials, seed 42
readout:   lock-in I/Q phase difference; near-pi concentration and fraction
exact:     toy base 3 mod 256, r=64; pow and minimality
```

## Tests

```text
T1  the phase channel is live: fraction within 0.5 of pi >= 0.9 in all modes.
T2  the near-pi concentration is >= 0.9 in all modes.
T3  the public magnitude AUC is at chance (<= 0.65).
T4  the 16x hidden magnitude is above chance (> 0.60).
T5  the phase is the sender's label: the pi difference is mode-independent and the
    public magnitude stays at chance (the orientation label is constant).
T6  the exact toy order check passes; the phase is not an order.
```
