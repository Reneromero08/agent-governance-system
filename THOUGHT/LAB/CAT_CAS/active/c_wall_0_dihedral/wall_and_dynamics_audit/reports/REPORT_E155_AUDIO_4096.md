# E155 - the analog cosine oracle at N=4096

**Prereg:** `goals/PREREG_E155_AUDIO_4096.md`
**Code:** `experiments/E155_audio_4096.py`; hardware `hw/HARDWARE_ENV.md`
**Run:** `experiments/E155_run.txt`; note `experiments/E155_run_note.txt`
**Data:** `experiments/E155_audio_4096.json`

**Frame:** calibration. It measures the physical cosine at a chosen k; it does not
carry a family and does not claim a crossing.

---

## 1. Why this run exists

E154 scaled the E40 audio-chain cosine oracle to N=1024. E155 asks the next question:
does the same chain survive another 4x increase in N, with a 4x larger delay range
(1467 samples) and an 11.71875 Hz grid?

The chain is the same EVO4 playback (`hw:1,0`) and HDA line-in capture (`hw:2,0`) at
48 kHz. The secret is `d=1467`; the orientation secret is `2629 = 4096 - 1467`.

## 2. The measurement

```text
N=4096  f_k = 500 + k*11.71875 Hz, k=1..256  tone 0.8 s  capture 1.0 s
phase window 0.35-0.75 s (fixed, inside the tone)
phase fit        d = 1466.999  R2 = 1.00000  residual = 0.0098 rad
usable k         256/256, tone ratio 25-173
null (d=0)       d = -0.094
drift            max 0.0022 rad
ACZ              map 1467, queries 4, pmax 0.9979
orientation      secret 2629 -> 1467, queries 4
scan             map 1467, queries 256
```

Checks 11/11:

```text
PASS T1  the phase fit infers d=1467 +- 2
PASS T2  the phase fit R2 > 0.99
PASS T3  the phase residual < 0.2 rad
PASS T4  the null infers d=0 +- 2
PASS T5  the reference drift < 0.2 rad
PASS T6  the ACZ recovers d=1467
PASS T7  the ACZ uses at most 32 queries
PASS T8  the scan recovers d=1467
PASS T9  the orientation secret 2629 returns 1467
PASS T10 the orientation secret does not return 2629
PASS T11 the ACZ query advantage is at least 4x
```

The raw log's `f=12 Hz` style lines are the `k*F0` print, not the actual tone; the actual
tone is `500 + k*11.71875 Hz`. `E155_run_note.txt` records the mismatch. The JSON and
the phase fit use the base.

## 3. What it means

The E40 chain supplies the analog cosine at N=4096. The phase fit is exact to three
decimals over 256 tones, the null and drift are at the noise floor, and the ACZ recovers
`d=1467` in four queries against a 256-query scan. The tone ratio is 25-173 across the
band, lower at the low end than E154 but still well above the noise.

The orientation secret `2629` returns the lower reflection `1467`, so the orientation bit
is still not recovered. The oracle is an even cosine oracle; it does not supply the
quadrature channel. This is the same wall as E63/E67/E154, now at N=4096.

This is a feasibility result, not a `poly(log N)` claim. The ACZ query advantage is real
and the oracle scales, but the chain still needs a tone per query, a reference tone, and a
capture. The next step is a reconfigurable source that removes the per-tone capture, or a
state-scale QPE/Kitaev test.

## 4. The wall

```text
1  the E40 chain supplies the analog cosine at N=4096; 256/256 usable, ratio 25-173.
2  the phase fit is d=1466.999, R2=1.00000, residual 0.0098 rad.
3  the ACZ recovers 1467 in 4 queries; the scan needs 256.
4  the null is -0.094 and the drift is 0.0022 rad.
5  the orientation secret 2629 returns 1467; the orientation bit is not recovered.
6  this is a calibration, not a poly(log N) or RSA result.
```

No jackpot.
