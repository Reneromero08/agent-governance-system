# E147 - the Phenom half-frequency public tape

**Prereg:** `goals/PREREG_E147_PHENOM_HALF_TAPE.md`
**Code:** `experiments/E147_phenom_half_tape.py`; hardware `chiral_dual_lane_half.c`
**Run:** `experiments/E147_run.txt`; data `experiments/E147_dual_lane_half.csv`
**Data:** `experiments/E147_phenom_half.json`

**Frame:** readout, OFF-FRAME. A physical public-tape re-encoding test on the Phenom.

**Later (E152/E153):** E152's Wine compatibility lane was live for the bound half
(hidden 0.965, candidate hidden 0.938), but E153 reran the half hidden control natively
on the Phenom: 0.611 / null 0.679, NOT LIVE; candidate hidden 0.406 / null 0.580, NOT
LIVE. The Wine result did not reproduce. E147's native half public null (0.512) is the
tape, and the native half hidden is not established.

---

## 1. The candidate

The even public tape uses the candidate values `c*k mod N`. The half-frequency sign
`cos(pi * (c*k mod N) / N)` is odd under the fold, unlike the even
`cos(2 pi * (c*k mod N) / N)`. The harness drives it as a 255/1 heavy-light pattern and
measures the per-candidate lock-in magnitude. If the fold-odd sign couples to the PDN,
the true candidate's response should differ.

## 2. The measurement

Same Phenom, n=8, 42 trials, seed 42, tone 200 Hz; `no_sender`, even `public`,
`hidden_positive` (16x true candidate), `half_public`:

```text
preflight  drive=0.146696 no_send=0.081749 ratio=1.8 live=YES
CSV means  no_sender=0.008230 half_public=0.149829 contrast=18.2x
public      n=42 mean=+0.000559 median=+0.000733 frac=0.571 AUC=0.515
half_public n=42 mean=+0.001004 median=+0.001395 frac=0.595 AUC=0.512
hidden 16x  n=42 mean=+0.003066 AUC=0.650
```

Checks 6/6:

```text
PASS C1 the detector is live (half_public mean > 5x no_sender mean)
PASS C2 the even public AUC is at chance (<= 0.65)
PASS C3 the half-public AUC is at chance (<= 0.65)
PASS C4 the half-public does not beat the even public by > 0.05
PASS C5 the 16x hidden control is above chance (> 0.60)
PASS C6 the counts are 42 per mode with both candidate labels
```

Verdict: `PHENOM_HALF_TAPE_NO_ORIENTATION`.

## 3. What it means

The half-frequency sign is a real value-level re-encoding, but it does not carry the
orientation through the PDN. The half-public AUC (`0.512`) matches the even public
(`0.515`); neither is above chance. The detector is live in this run (18.2x over
no-sender; the 16x hidden control is `0.650`), so the null is not a dead channel.

This agrees with E138: the half-frequency cosine is odd under the fold but still
`r`-periodic; it is a value pattern, not the quadrature channel. It also agrees with
E119: the public even data is information-absent. The fold-odd value sign does not
synthesize the missing lane.

## 4. The exact order check

This is an orientation-bit experiment, not an order-finder. The exact order and factor
verification remains the QPE route (E116, `O(N)`), which recovers `r` and checks
`pow(a,r,N)=1` with minimality. No `pow` is applicable to the half-frequency orientation
bit itself; the experiment does not claim an order recovery.

## 5. The wall

```text
1  the detector is live (18.2x over no-sender; hidden 16x AUC 0.650).
2  the even public AUC is 0.515; the half-public AUC is 0.512.
3  the fold-odd half-frequency value pattern does not carry the orientation.
4  the wall is the public tape's information-absence (E119), not the readout.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
