# PREREG E148 - the public-tape re-encoding family closure

**Status:** declared before the formal E148 audit. The physical runs (E144-E147) and the
slot2 matrix record already exist; E148 is the enumeration and barrier audit.

**Later (E151/E152, 2026-12-02):** the phase and half carriers are live; the remaining
gap is the public binding, not the carrier.

**Frame:** readout, OFF-FRAME. A closure audit of the physical re-encoding family.

**Hypothesis:** the scalar PDN readouts of the public tape (even, half-frequency, and
lock-in phase) are all at chance while the hidden control is live; the slot2 matrix
phase-encoded readout is a sender-owned communication channel, not a hidden-`d` readout.
The public even data is information-absent (E119), so no value re-encoding or scalar
readout of the same tape can synthesize the orientation. The exact order/factor route is
the `O(N)` QPE (E116), not the orientation bit.

## The object

```text
even PDN:      E144 2x, E145 5x, E146 16x public AUCs 0.465/0.428/0.434
half tape:     E147 half-frequency public 0.515, half 0.512
phase:         E146 I/Q phase AUC 0.500
hidden:        E146 16x 0.792, E147 16x 0.650
slot2 matrix:  result_slot2_pdn.json, claim cap NOT d-recovery (sender owns the phase)
exact order:   E116 QPE, O(N), pow/minimality
```

## Tests

```text
T1  every even public AUC is at chance (<= 0.65).
T2  the half-frequency AUC is at chance and does not beat the even public by > 0.05.
T3  the lock-in phase AUC is at chance (<= 0.65).
T4  the hidden controls are live (max >= 0.75).
T5  the slot2 claim cap says not d-recovery and the sender owns the drive phase.
T6  no physical run produced an order candidate; the exact order route is the O(N) QPE.
```
