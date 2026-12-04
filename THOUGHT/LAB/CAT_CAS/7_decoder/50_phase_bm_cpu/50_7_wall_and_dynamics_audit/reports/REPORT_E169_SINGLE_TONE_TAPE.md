# E169 - the single-tone-per-capture audio tape

**Prereg:** `goals/PREREG_E169_SINGLE_TONE_TAPE.md`
**Code:** `experiments/E169_single_tone_tape.py`
**Run:** `experiments/E169_run.txt`
**Data:** `experiments/E169_single_tone_tape.json`

**Frame:** readout, OFF-FRAME. A physical tape-carrier test, not a forward bridge.

---

## 1. Why this run exists

E166-E168b failed the absolute audio read. E169 abandons the sequential/averaging
readout and uses one stereo tone per capture: ch0 data phase, ch1 phase-0 reference in
the same 0.4 s window. The zero tone calibrates the channel.

## 2. The measurement

```text
carrier   500 Hz
window    0.4 s
zero      live=True

mode     read_err   restore_err
small    0.0691     0.0316
large    0.0693     0.0188
null     0.0609     0.0447

checks   9/9
```

The single-tone per capture passes the flat-read gate: all read errors are about
`0.06-0.07 rad`, and all restoration residuals are about `0.02-0.04 rad`.

The 1 kHz version read `0.32-0.39 rad`; the lower carrier and longer window fixed the
phase bias. The sequential tape was the wrong readout, not the audio carrier.

## 3. Checks

```text
PASS  the zero tone is detected
PASS  small: read error < 0.2 rad
PASS  small: restoration residual < 0.2 rad
PASS  large: read error < 0.2 rad
PASS  large: restoration residual < 0.2 rad
PASS  null: read error < 0.2 rad
PASS  null: restoration residual < 0.2 rad
PASS  the three read errors agree within 0.1 rad
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `SINGLE_TONE_TAPE_FLAT_READ`.

## 4. What it means

The audio chain is a usable phase tape at 500 Hz with one stereo capture per cell. The
small-order, random-base, and random null patterns all read and restore below the gate.

This is a carrier/readout positive. The patterns are supplied by the sender; the tape
does not compute the order. The gate for the two-level FM sideband test is now open.

## 5. The wall

```text
1  the single-tone tape reads at 0.06-0.07 rad.
2  the restoration residual is 0.02-0.04 rad.
3  the small/large/null patterns all pass.
4  the carrier is faithful; the arithmetic pattern is not computed.
5  the two-level FM test can now run.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
