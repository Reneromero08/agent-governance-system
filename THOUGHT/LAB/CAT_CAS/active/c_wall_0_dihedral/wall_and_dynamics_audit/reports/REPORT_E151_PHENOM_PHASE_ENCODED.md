# E151 - the phase-encoded PDN drive

**Prereg:** `goals/PREREG_E151_PHENOM_PHASE_ENCODED.md`
**Code:** `experiments/E151_phenom_phase.py`; hardware `chiral_dual_lane_phase.c`
**Run:** `experiments/E151_run.txt`; data `experiments/E151_dual_lane_phase.csv`
**Data:** `experiments/E151_phenom_phase.json`

**Frame:** readout, OFF-FRAME. A physical phase-encoded drive test on the Phenom.

---

## 1. The candidate

E150's phase was flat because the drive phase was the same for both candidates. The new
drive encodes the true candidate at square-wave phase 0 and the false candidate at phase
pi. If the PDN lock-in carries the drive phase, the I/Q phase difference should be near
pi; the magnitude-only sine was noise-limited, but the phase channel is the missing
quadrature test.

## 2. The measurement

Same Phenom, n=8, 42 trials, seed 42, tone 200 Hz; `no_sender`, `public`,
`hidden_positive` (16x true candidate), `sine_public`:

```text
preflight  drive=0.058547 no_send=0.011460 ratio=5.1 live=YES
public       n=42 mean_dphi=+0.1678 sd=3.0239 near_pi=+0.9820 frac=1.000 ci=[0.916,1.000] p=2.57e-18 mag_auc=0.497
hidden 16x   n=42 mean_dphi=-0.3167 sd=3.0425 near_pi=+0.9767 frac=0.929 ci=[0.810,0.975] p=3.98e-18 mag_auc=0.684
sine_public  n=42 mean_dphi=-0.2856 sd=3.0400 near_pi=+0.9834 frac=1.000 ci=[0.916,1.000] p=2.29e-18 mag_auc=0.492
toy order    3 mod 256: r=64 pow=1 min=129
```

The phase difference is near pi in every mode: the fraction within 0.5 of pi is
`1.000 / 0.929 / 1.000`, the concentration is `0.982 / 0.977 / 0.983`, and the Rayleigh
p-values are `2.6e-18 / 4.0e-18 / 2.3e-18`.

Checks 6/6:

```text
PASS C1 the phase channel is live: fraction within 0.5 of pi >= 0.9 in all modes
PASS C2 the near-pi concentration is >= 0.9 in all modes
PASS C3 the public magnitude AUC is at chance (<= 0.65)
PASS C4 the 16x hidden magnitude is above chance (> 0.60)
PASS C5 the phase is the sender's label: the pi difference is mode-independent and the public magnitude stays at chance
PASS C6 the exact toy order check passes; the phase is not an order
```

Verdict: `PHENOM_PHASE_CHANNEL_LIVE__PUBLIC_LABEL_ONLY`.

## 3. What it means

This is the first live phase channel in the record. The PDN lock-in carries the sender's
square-wave phase: the I/Q difference is near pi with a concentration of 0.98 and a
p-value of ~1e-18. The E150 flat phase was an artifact of a zero-contrast drive, not a
dead phase channel.

But the phase is the **sender's label**. The public magnitude AUC is `0.497` (chance),
even while the phase channel is live; the hidden 16x magnitude is `0.684`. The phase
difference is mode-independent (`1.000` public, `1.000` sine, `0.929` hidden): the
receiver reads the phase the sender set, not the hidden `d`. The claim cap "sender owns
the drive phase" is confirmed.

The public tape still carries no hidden orientation. The phase channel is live, but it is
a communication channel; the hidden `d` is not bound to the phase by the public tape.

## 4. The exact order check

The toy order check passes (`3^64 = 1 mod 256`, `3^32 = 129`), but the phase is not an
order. The exact order route remains the QPE (E116, `O(N)`).

## 5. The wall

```text
1  the phase-encoded drive is carried: near pi, concentration 0.98, p ~1e-18.
2  the public magnitude AUC is 0.497; the hidden 16x is 0.684.
3  the phase is the sender's label, not the hidden d; the public tape has no orientation.
4  the exact toy order passes; the phase is not an order; the exact route is the O(N) QPE.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
