# PREREG E155 - the analog cosine oracle at N=4096

**Status:** declared before the first E155 tone. E154 passed at N=1024 with the same
E40 chain and the fixed-window analysis. E155 asks whether the chain and the ACZ
survive another 4x increase in N, with a 4x larger delay range and an 11.71875 Hz
frequency grid.

**Frame:** calibration. It measures the physical cosine at a chosen k; it does not
resolve a family and does not claim a crossing.

**Hypothesis:** the E40 chain supplies the analog cosine at N=4096 over k=1..256
(11.71875 Hz spacing, 3.5 kHz top with the 500 Hz base), the phase fit recovers
`d=1467`, and the ACZ recovers `d` in at most 32 queries against a full scan of 256
tones. The orientation secret `2629 = 4096 - 1467` must return the lower reflection
`1467`, not 2629.

**Predicted outcome:** the phase fit `d=1467 +- 2`, `R2 > 0.99`, residual `< 0.2 rad`;
the null `d=0 +- 2`; the drift `< 0.2 rad`; the ACZ and the scan both return 1467; the
ACZ uses at most 32 queries; the orientation returns 1467. If the chain is dead or the
phase noise is too high, the run is a calibration negative, not a carrier claim.

## The object

```text
playback:   EVO4, hw:1,0, 4-channel 48 kHz
capture:    HDA line-in, hw:2,0, 2-channel 48 kHz
tone:       ch0 = sin(2 pi f_k t), ch1 = sin(2 pi f_k t - 2 pi k d / N)
f_k:        500 + k * 11.71875 Hz, k = 1..256; the 500 Hz base is common-mode and
            cancels in the reference subtraction; the delay slope is still 2 pi d / N
secret:     d = 1467, orientation secret 2629 = 4096 - 1467
reference:  d = 0, subtract the channel mismatch
ACZ:        choose k from the current posterior, measure cos, update, at most 32 queries
scan:       all 256 k, fixed score
null:       d=0 against d=0
drift:      repeat the d=0 reference at k=1..4
```

## Tests

```text
T1  the phase fit infers d=1467 +- 2.
T2  the phase fit R2 > 0.99.
T3  the phase residual < 0.2 rad.
T4  the null infers d=0 +- 2.
T5  the reference drift < 0.2 rad.
T6  the ACZ recovers d=1467.
T7  the ACZ uses at most 32 queries.
T8  the scan recovers d=1467.
T9  the orientation secret 2629 returns 1467.
T10 the orientation secret does not return 2629.
T11 the ACZ query advantage is at least 4x the scan.
```

## Kill controls

The null is the same chain with `d=0` against `d=0`; the drift is the same reference
repeated at the end; the orientation is the reflected secret. The scan is the
non-adaptive baseline. A pass means the analog cosine oracle scales to N=4096; it does
not mean the ACZ is poly(log N), that the orientation bit is recovered, or that the
general order problem is solved.
