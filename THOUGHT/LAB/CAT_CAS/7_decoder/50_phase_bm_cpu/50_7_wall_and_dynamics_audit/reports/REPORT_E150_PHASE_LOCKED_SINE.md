# E150 - the phase-locked sine I/Q readout

**Prereg:** `goals/PREREG_E150_PHASE_LOCKED_SINE.md`
**Code:** `experiments/E150_phase_sine.py`
**Run:** `experiments/E150_verify.txt`
**Data:** `experiments/E150_phase_sine.json`

**Frame:** readout, OFF-FRAME. A physical phase-locked I/Q test on the Phenom.

---

## 1. The question

E149's magnitude-only sine gave `AUC 0.561`, `p=0.583` (not significant). Is the sine
signal hidden in the lock-in phase rather than the magnitude? The E149 CSV already has
I/Q, so the phase-locked readout is computed from the same run.

## 2. The measurement

`dphi = wrap(atan2(Q0,I0) - atan2(Q1,I1))` per trial; mean, standard deviation, 95% CI,
sign-flip permutation p-value (2000 draws), and circular concentration:

```text
public       n=42 mean_dphi=-0.0066 sd=0.0757 ci=[-0.0295,+0.0163] p=0.6097 conc=0.9972 mean_abs=0.0521
sine_public  n=42 mean_dphi=-0.0071 sd=0.0693 ci=[-0.0281,+0.0139] p=0.5142 conc=0.9976 mean_abs=0.0509
hidden       n=42 mean_dphi=-0.0016 sd=0.0661 ci=[-0.0216,+0.0184] p=0.8896 conc=0.9979 mean_abs=0.0443
E149 magnitude: public 0.519 p=0.4643; sine 0.561 p=0.5832; hidden 0.768 p=0.0030
toy order 3 mod 256: r=64 pow=1 min=129
```

Checks 6/6:

```text
PASS C1 the public phase difference is flat (|mean| < 0.1 rad, p > 0.05)
PASS C2 the sine phase difference is flat (|mean| < 0.1 rad, p > 0.05)
PASS C3 the hidden phase difference is flat (|mean| < 0.1 rad, p > 0.05)
PASS C4 the phase concentration is high (> 0.9) in all modes
PASS C5 the magnitude hidden is live while the sine magnitude is not significant; the phase adds no significant effect
PASS C6 the exact toy order check passes; the phase is not an order
```

Verdict: `PHENOM_SINE_PHASE_FLAT`.

## 3. What it means

The phase-locked I/Q readout is flat. The mean phase difference is ~0.007 rad, the CIs
include 0, and the p-values are 0.61 (public), 0.51 (sine), 0.89 (hidden). The phase
concentration is 0.998: the responses are phase-coherent but the true-vs-false phase
difference is zero.

The 16x load is magnitude-only: the hidden magnitude is `0.768` with `p=0.003`, while its
phase is `p=0.89`. The sine magnitude hint (`0.561`, `p=0.583`) is therefore not a phase
effect; the phase channel does not carry the quadrature either.

The sine sign is a scalar load pattern. Neither its magnitude nor its phase is a
significant orientation readout. The exact toy order check passes (`3^64 = 1 mod 256`,
`3^32 = 129`), but the phase is not an order; the exact order route remains the QPE
(E116, `O(N)`).

## 4. The wall

```text
1  the phase-locked I/Q is flat: p 0.61/0.51/0.89, mean |dphi| ~0.05 rad.
2  the 16x load is magnitude-only (0.768, p=0.003); its phase is p=0.89.
3  the sine magnitude hint is not significant (0.561, p=0.583) and not a phase effect.
4  the exact toy order passes; the phase is not an order.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
