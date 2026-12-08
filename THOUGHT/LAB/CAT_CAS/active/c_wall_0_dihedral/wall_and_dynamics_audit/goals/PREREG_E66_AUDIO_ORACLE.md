# PREREG E66 - the analog cosine oracle on the E40 audio chain

**Status:** declared before the first tone is played.

**Claim ceiling:** a physical validation of the analog cosine oracle and the adaptive
frequency selection at N = 64. Not the asymptotic query advantage (the fixed scan is
only 32 queries here), not the orientation bit, not RSA.

## The chain

```text
playback   EVO4, hw:1,0, 48 kHz, stereo, 16-bit; volume 128/254
capture    HDA ALC887-VD line-in, hw:2,0, 48 kHz, stereo, 16-bit, capture 46/46
routing    EVO4 output -> HDA line-in; Input Source = Line
```

The E40 chain is already validated on this bench; E66 uses it as the phase source.

## The oracle

```text
N = 64; f_s = 48000; f_k = k * 750 Hz, k = 1..32; secret d = 23.
tone    0.5 s stereo WAV; channel 0 = sin(2 pi f_k t);
        channel 1 = sin(2 pi f_k t - 2 pi k d / N).
capture 1.2 s; the lock-in at f_k gives z_c = sum x_c exp(-2 pi i f_k t).
phase   phi_k(d) = angle(z_1) - angle(z_0); the start time and the common
        chain phase cancel in the stereo difference.
oracle  c_k = cos(phi_k(d) - phi_k(0)); the d = 0 run is the channel-mismatch
        reference, measured once for every k.
```

## Predictions

```text
P1  loopback alive: the median tone ratio at k = 1..8 is > 50.
P2  linear phase: the unwrapped delta phi_k fits -2 pi k d / N; the inferred d is
    23 +- 1; R^2 > 0.99; the residual std < 0.15 rad over the usable k
    (lock-in amplitude > 0.1 of the maximum).
P3  null: the d = 0 reference gives an inferred d of 0 +- 1.
P4  ACZ: the analog posterior over d = 1..63 recovers 23 with <= 32 queried k.
P5  scan: the fixed all-k score recovers 23 with 32 queried k.
P6  drift: a repeated reference at k = 1..4 at the end differs by < 0.15 rad.
```

## Falsifiers

```text
P1 fails if no tone is captured (the loopback is disconnected or muted).
P2 fails if the inferred d is off by more than 1 or R^2 < 0.99.
P4/P5 fail if either estimator returns a different d.
```

## What E66 does not claim

The adaptive method's asymptotic advantage is not visible at N = 64: the scan is 32
queries and the ACZ is allowed up to 32. E66 tests whether the physical chain supplies
the cosine at a chosen k with a stable phase. Scaling N is E67 only if the oracle is
alive.
