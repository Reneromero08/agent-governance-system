# PREREG E149 - the Phenom 50.14 sine quadrature

**Status:** declared before the formal E149 verifier run. The hardware run was launched
after the E148 closure.

**Frame:** readout, OFF-FRAME. A physical 50.14 quadrature re-encoding test on the Phenom.

**Hypothesis:** the 50.14 sine channel `sin(2 pi c k / N)`, the imaginary part the even
cosine discards, is odd under the fold and might carry the true candidate's sign through
the PDN where the even cosine, the half-frequency cosine, and the lock-in phase do not.

**Predicted barrier:** the sine sign is another scalar value pattern. It may give a small
above-chance hint, but below the 0.65 AUC / +0.05 crossing margin; the hidden 16x control
is live; the exact order route remains the QPE (E116), not the sine bit.

## The object

```text
host:      catcas, AMD Phenom II X6 1090T, Debian 13
harness:   chiral_dual_lane_sine.c (sine sign drive, 255/1 heavy-light)
run:       no_sender, public, hidden_positive (16x), sine_public; n=8, 42 trials, seed 42
exact:     toy base 3 mod 256, r=64; pow(3,64,256)=1 and pow(3,32,256)!=1
```

## Tests

```text
T1  the detector is live (sine_public mean > 5x no_sender mean).
T2  the even public AUC is at chance (<= 0.65).
T3  the sine-public AUC is below the crossing threshold (<= 0.65).
T4  the sine-public does not beat the even public by more than 0.05.
T5  the 16x hidden control is live (> 0.60).
T6  the exact toy order check passes (pow and minimality); the sine bit is not an order.
```
