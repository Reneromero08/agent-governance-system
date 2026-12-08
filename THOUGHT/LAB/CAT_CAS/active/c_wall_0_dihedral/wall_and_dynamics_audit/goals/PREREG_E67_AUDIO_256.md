# PREREG E67 - the analog ACZ at N=256 and the orientation control

**Status:** declared before the first E67 tone.

**Claim ceiling:** a physical validation of the analog cosine oracle and the adaptive
recovery at N = 256, plus the reflected-secret control. Not the asymptotic advantage
beyond this size, not the general RSA/order-finding construction.

## The chain

```text
playback   EVO4, hw:1,0, 48 kHz, 4-channel 16-bit, volume 128/254.
capture    HDA ALC887-VD line-in, hw:2,0, 48 kHz, stereo, capture 46/46.
routing    EVO4 output -> HDA line-in; Input Source = Line.
```

The E66b 4-channel correction is used; the 24 kHz point is excluded by the amplitude
filter, as in E66b.

## The oracle

```text
N = 256; f_s = 48000; f_k = k * 187.5 Hz, k = 1..128; secret d = 91.
orientation secret d' = 165 = N - 91 (upper half; should return 91).
tone    ch0 = sin(2 pi f_k t); ch1 = sin(2 pi f_k t - 2 pi k d / N); ch2 = ch3 = 0.
capture 1 s; lock-in at f_k; phi_k(d) = angle(z1) - angle(z0); c_k = cos(phi_k(d) - phi_k(0)).
```

The calibration uses one repeat per tone (N = 256 needs 256 calibration tones); the ACZ
measures only the k it chooses, one repeat each.

## Predictions

```text
P1  usable-k phase fit (amplitude > 0.1 max): inferred d = 91 +- 1; R^2 > 0.99;
    residual std < 0.15 rad.
P2  the d = 0 null infers d = 0 +- 1.
P3  the reference drift at k = 1..8 is < 0.15 rad.
P4  the ACZ recovers 91 with <= 32 queried k.
P5  the fixed scan recovers 91 with 128 queried k.
P6  the orientation secret 165 returns 91, not 165.
P7  the ACZ query advantage is at least 4x (<= 32 vs 128).
```

## The ratio metric

E66b's >50 tone-ratio check failed (5.3-8.2) while its usable-k phase fit was exact
(d = 22.976, R^2 = 0.99999, residual 0.048 rad). The tone ratio is reported here but is
not a pass/fail; the alive criterion is the phase fit.

## Falsifiers

```text
P1 fails if the inferred d is off by more than 1, R^2 < 0.99, or the residual > 0.15.
P2/P3 fail outside their tolerances.
P4/P5 fail if either estimator returns a different d.
P6 fails if the orientation secret returns 165 rather than 91.
P7 fails if the ACZ uses more than 32 queried k.
```
