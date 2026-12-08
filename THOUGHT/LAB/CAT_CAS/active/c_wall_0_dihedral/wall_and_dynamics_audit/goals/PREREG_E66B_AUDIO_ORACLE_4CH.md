# PREREG E66b - the analog cosine oracle, 4-channel playback correction

**Status:** declared before the E66b tone.

**Claim ceiling:** the same as E66: a physical validation of the analog cosine oracle and
the adaptive selection at N = 64. Not the asymptotic query advantage, not the orientation
bit, not RSA.

## Why E66 is SETUP_INVALID, not a negative

E66 never played a tone: `aplay -D hw:1,0` rejected the stereo WAV with `set_params:1404:
Channels count non available`. The EVO4's `hw:1,0` is a 4-channel device, and the E40
WAVs were 4-channel. E66's calibration therefore measured only the HDA noise (tone ratio
0.9-3.6), and its 7 failures are a setup failure, not a physics result.

## The correction

The playback WAV is 4-channel 48 kHz 16-bit: channels 0 and 1 carry the stereo tone,
channels 2 and 3 are silent. The HDA line-in still captures 2 channels. Everything else
is unchanged:

```text
N = 64; f_s = 48000; f_k = k * 750 Hz, k = 1..32; secret d = 23.
tone    4-channel WAV; ch0 = sin(2 pi f_k t); ch1 = sin(2 pi f_k t - 2 pi k d/N);
        ch2 = ch3 = 0. aplay -D hw:1,0 (4-channel native).
capture arecord -D hw:2,0 -f S16_LE -r 48000 -c 2 -d 1.
phase   phi_k(d) = angle(z_1) - angle(z_0); the d = 0 run subtracts the mismatch.
oracle  c_k = cos(phi_k(d) - phi_k(0)).
```

## Predictions (same as E66)

```text
P1  loopback alive: the median tone ratio at k = 1..8 is > 50.
P2  the unwrapped delta phi_k fits -2 pi k d / N; inferred d = 23 +- 1; R^2 > 0.99;
    residual std < 0.15 rad over the usable k (amplitude > 0.1 max).
P3  the d = 0 null infers d = 0 +- 1.
P4  the analog ACZ recovers 23 with <= 32 queried k.
P5  the fixed scan recovers 23 with 32 queried k.
P6  the reference drift at k = 1..4 is < 0.15 rad.
```

## Falsifiers

```text
The 4-channel aplay still fails, or the tone ratio at k = 1..8 is <= 50: the chain is
blocked at the bench, not by the algorithm.
P2 fails if the inferred d is off by more than 1 or R^2 < 0.99.
P4/P5 fail if either estimator returns a different d.
```
