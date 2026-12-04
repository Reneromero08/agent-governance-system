# E154 - the analog cosine oracle at N=1024

**Prereg:** `goals/PREREG_E154_AUDIO_1024.md`
**Code:** `experiments/E154_audio_1024.py`; hardware `hw/HARDWARE_ENV.md`
**Run:** `experiments/E154_run.txt`; note `experiments/E154_run_note.txt`
**Data:** `experiments/E154_audio_1024.json`

**Frame:** calibration. It measures the physical cosine at a chosen k; it does not
carry a family and does not claim a crossing.

---

## 1. Why this run exists

E66b and E67 demonstrated the analog cosine oracle and the ACZ at N=64 and N=256 on the
E40 chain. E65 showed that the 20.x stack does not supply a reconfigurable oracle. E154
asks the next scaling question: does the same physical oracle survive N=1024, with a
4x larger delay range and a 46.875 Hz frequency grid?

The run uses the same EVO4 playback (`hw:1,0`) and HDA line-in capture (`hw:2,0`) at
48 kHz. The secret is the digital delay `d=367`; the orientation secret is
`657 = 1024 - 367`.

## 2. The measurement

```text
N=1024  f_k = 500 + k*46.875 Hz, k=1..256  tone 0.8 s  capture 1.0 s
phase window 0.35-0.75 s (fixed, inside the tone)
phase fit        d = 367.000  R2 = 1.00000  residual = 0.0102 rad
usable k         256/256, tone ratio 61-176
null (d=0)       d = 0.009
drift            max 0.0013 rad
ACZ              map 367, queries 3, pmax 0.9916
orientation      secret 657 -> 367, queries 3
scan             map 367, queries 256
```

Checks 11/11:

```text
PASS T1  the phase fit infers d=367 +- 2
PASS T2  the phase fit R2 > 0.99
PASS T3  the phase residual < 0.2 rad
PASS T4  the null infers d=0 +- 2
PASS T5  the reference drift < 0.2 rad
PASS T6  the ACZ recovers d=367
PASS T7  the ACZ uses at most 32 queries
PASS T8  the scan recovers d=367
PASS T9  the orientation secret 657 returns 367
PASS T10 the orientation secret does not return 657
PASS T11 the ACZ query advantage is at least 4x
```

The raw run log's `[1] ... d=23 secret` line is a stale E67 print label. The actual
secret, the JSON, the phase fit, the ACZ, the orientation, and the scan all use 367.
The raw log is left unedited; `E154_run_note.txt` records the mismatch.

## 3. What it means

The E40 chain supplies the analog cosine at N=1024. The phase fit is exact to three
decimals, the null and drift are at the noise floor, and the ACZ recovers `d=367` in
three queries against a 256-query scan. The tone ratio is 61-176 across the band, well
above the E66b N=64 ratio of 5.3-8.2.

The orientation secret `657` returns the lower reflection `367`, so the orientation bit
is still not recovered. The oracle is an even cosine oracle; it does not supply the
quadrature channel. This is the same wall as E63/E67, now at N=1024.

This is a feasibility result, not a `poly(log N)` claim. The ACZ query advantage is
real and grows with N, but the oracle is a bench instrument: it needs a tone per query,
a reference tone, and a capture. The next scale is N=4096, or a reconfigurable source
that removes the per-tone capture.

## 4. The wall

```text
1  the E40 chain supplies the analog cosine at N=1024; 256/256 usable, ratio 61-176.
2  the phase fit is d=367.000, R2=1.00000, residual 0.0102 rad.
3  the ACZ recovers 367 in 3 queries; the scan needs 256.
4  the null is 0.009 and the drift is 0.0013 rad.
5  the orientation secret 657 returns 367; the orientation bit is not recovered.
6  this is a calibration, not a poly(log N) or RSA result.
```

No jackpot.
