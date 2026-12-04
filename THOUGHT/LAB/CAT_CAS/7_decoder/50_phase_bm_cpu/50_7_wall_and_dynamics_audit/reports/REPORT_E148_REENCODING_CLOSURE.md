# E148 - the public-tape re-encoding family closure

**Prereg:** `goals/PREREG_E148_REENCODING_CLOSURE.md`
**Code:** `experiments/E148_reenconding_closure.py`
**Run:** `experiments/E148_verify.txt`
**Data:** `experiments/E148_reenconding_closure.json`, `E148_slot2_result.json`

**Frame:** readout, OFF-FRAME. A closure audit of the physical re-encoding family.

**Later (E151/E152):** the phase channel and the half carrier are live. E151: the
phase-encoded drive is carried (near_pi 0.982/0.977/0.983, p ~1e-18), sender-owned.
E152: the Wine compatibility lane was live for the bound half (hidden 0.965, candidate
hidden 0.938; public 0.600, candidate 0.520), but E153 reran it natively on the Phenom:
0.611 / null 0.679, NOT LIVE; candidate hidden 0.406 / null 0.580, NOT LIVE. The Wine
result did not reproduce. The remaining gap is the public binding and a native bound
half carrier.

---

## 1. The family

The scalar PDN readouts of the public tape, all on the Phenom (senders 4/5, receiver 2,
tone 200 Hz, n=8, 42 trials):

```text
even PDN 2x       public 0.465  hidden 0.549
even PDN 5x       public 0.428  hidden 0.658
even PDN 16x      public 0.434  hidden 0.792
half-frequency    public 0.515  half 0.512  hidden 16x 0.650
lock-in phase     mean dphi -0.0031 rad, mean |dphi| 0.0474, concentration 0.998
```

The hidden controls are live (max 0.792). The public true-vs-false AUCs are all at
chance, and the phase difference is flat.

**Harness correction.** The sampler forces `d0 < N/2`, so the orientation label is
constant (`1`). The "public orientation AUC" is the **true-vs-false candidate AUC**
(`c0 = a` is the true fold, `c1 = N-a` is the false). The hidden 16x amplifies `c0`, the
true candidate. The phase AUC with a constant label is undefined; the phase statistics
above are the correct readout.

## 2. The slot2 phase-encoded matrix

The slot2 matrix record (`E148_slot2_result.json`) is a cross-core PDN lock-in witness,
but its own claim cap is explicit:

```text
cross-core .holo traversal readout (MODE + relational phase) above matched nulls on
real silicon. NOT a wall crossing, NOT d-recovery (sender owns the drive phase), NOT a
lattice/crypto/quadrature claim.
```

The phase-encoded matrix reads the phase the sender sets; it is a communication channel,
not a hidden-`d` readout. Running it again cannot synthesize the missing public bit.

## 3. What it means

The public even data is information-absent (E119). The fold is a value symmetry; the
scalar PDN readout is a real load. The even, half-frequency, and phase readouts of the
same tape all fail, while the hidden control is live. The slot2 phase channel is
sender-owned. No scalar re-encoding of the public value creates the quadrature bit.

The exact order/factor route remains the QPE (E116, `O(N)`), which recovers `r` and
checks `pow(a,r,N)=1` with minimality. The physical orientation bits are not orders; no
physical run in this family produced an order candidate, so no `pow` is claimed.

## 4. The barrier

```text
1  even PDN public AUCs: 0.465 / 0.428 / 0.434; hidden live to 0.792.
2  half-frequency public 0.515, half 0.512; the fold-odd value sign is not the bit.
3  lock-in phase flat: mean |dphi| 0.047 rad; the scalar readout has no quadrature.
4  slot2 phase-encoded matrix: sender owns the phase; not d-recovery.
5  the public even data is information-absent (E119); the exact order route is the O(N) QPE.
6  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
