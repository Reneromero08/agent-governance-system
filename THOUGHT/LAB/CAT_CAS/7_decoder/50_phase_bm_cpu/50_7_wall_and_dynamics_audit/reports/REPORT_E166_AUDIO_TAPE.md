# E166 - audio as the catalytic tape

**Prereg:** `goals/PREREG_E166_AUDIO_TAPE.md`
**Code:** `experiments/E166_audio_tape.py`
**Run:** `experiments/E166_run.txt`
**Data:** `experiments/E166_audio_tape.json`

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

---

## 1. Why this run exists

The lab has used audio as a readout/oracle (E66b, E67, E154, E155), not as the tape.
E166 asks the direct question: can the EVO4/HDA chain write a phase vector, read it,
write the inverse, read it, and restore it?

Each tape cell is a simultaneous stereo 1 kHz tone: ch0 carries the data phase, ch1 the
phase-0 reference. The data/reference phase difference is intended to cancel the
capture start latency, the channel mismatch, and the clock drift. A zero tape
calibrates the residual channel phase. The final run used a continuous 1 kHz carrier
with ch1 as a continuous phase-0 pilot; the read remained distorted.

## 2. The measurement

```text
zero tape live=True mean_amp=550413.531

mode     read_err   restore_err
small    2.8143     0.3176
large    2.4394     0.3082
null     3.1052     0.4018

checks   2/9
```

The zero tape is live; the tones are present. But the read error is `2.1-3.1 rad`, not
the required `<0.2 rad`. The restoration residual is `0.37-0.53 rad`, also above the
requirement. The three read errors do not agree within `0.1 rad`.

The restoration residual is smaller than the read error because the forward and
inverse tapes share the same wrong phase mapping; the inverse cancels the mapping, not
the data. That is not a valid tape read.

## 3. Checks

```text
PASS  the zero tape is detected
FAIL  small: read error < 0.2 rad
FAIL  small: restoration residual < 0.2 rad
FAIL  large: read error < 0.2 rad
FAIL  large: restoration residual < 0.2 rad
FAIL  null: read error < 0.2 rad
FAIL  null: restoration residual < 0.2 rad
FAIL  the three read errors agree within 0.1 rad
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `AUDIO_TAPE_PHASE_DRIFT__NOT_ESTABLISHED`.

## 4. What it means

The audio chain is a live carrier, but the naive phase tape is not stable. The
data/reference stereo cell did not cancel the phase drift across cells and captures at
1 kHz. The read phase is a distorted function of the written phase; the inverse tape
cancels the distortion, not the data.

This is a negative for the audio tape as implemented. It is not a dead-chain result:
the zero tape is detected and the tones are strong. The missing piece is a
self-referencing readout that cancels the clock/capture phase drift, not more amplitude.

## 5. The wall

```text
1  the audio chain is live (zero tape detected).
2  the phase tape read error is 2.1-3.1 rad, not <0.2.
3  the restoration residual is 0.37-0.53 rad, not <0.2.
4  the read mapping is distorted; the inverse cancels the distortion, not the data.
5  the audio tape is not established as implemented.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
