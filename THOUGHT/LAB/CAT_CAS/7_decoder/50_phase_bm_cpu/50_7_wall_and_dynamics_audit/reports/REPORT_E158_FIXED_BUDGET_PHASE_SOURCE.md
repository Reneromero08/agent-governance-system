# E158 - the fixed-budget random-base phase-source probe

**Prereg:** `goals/PREREG_E158_FIXED_BUDGET_PHASE_SOURCE.md`
**Code:** `experiments/E158_fixed_budget_phase_source.py`
**Run:** `experiments/E158_run.txt`
**Data:** `experiments/E158_fixed_budget_phase_source.json`

**Frame:** bridge. It carries the small-order control, the random-base fixed-budget
family `T=18/20/22`, and the Kitaev phase-oracle control.

---

## 1. Why this run exists

E157 showed the phase source needs at least `r` control/sample states. E158 asks the
next question: can a fixed-budget **public** preparation, the E85 recursive power state
or sampled Kitaev rungs, supply the phase source for a random 2048-bit base without the
`2^2048` eigenstate?

The E85 state is

```text
1/sqrt(2^T) sum_x |x>|a^x mod N>
```

with `T=18,20,22`. It is public and fixed-size. The random base is `a=2`; its order
divides `lambda ~ 2^2038`.

## 2. The measurement

```text
E156 full orbit      M=2048, frac=1/32, rhat=1024, p=0.0010     PASS
Kitaev control       c=3, T=22, x=256, order=1024               PASS (phase supplied)
random base a=2      order divides lambda ~ 2^2038
  T=18  M=262144     frac=1/262144             rhat=None        FAIL
  T=20  M=1048576    frac=1048415/1048576      rhat=None        FAIL
  T=22  M=4194304    frac=2476983/4194304      rhat=None        FAIL
```

The random-base FFT has no order peak; the blind recovery returns `None` for all
three fixed budgets. The E156 full-orbit control passes, so the negative is not a dead
detector. The Kitaev control passes only because `c/r` is supplied; it is a
phase-oracle control, not a public phase source.

## 3. Checks

```text
PASS  12/12
T1    N is 2048 bits and p, q are prime
T2    the small-order base has exact order 1024
T3    the E156 full-orbit M=2r passes
T4    the Kitaev phase-oracle control c=3, T=22 recovers 1024
T5    the random-base E85 state has 2^18, 2^20, 2^22 amplitudes
T6    the random-base blind recovery fails for all three T
T7    the fixed budget 2^22 is far below lambda 2^2038
T8    the Kitaev T=22 budget is 22 of 2038 phase bits
T9    the E156 control passes while the random-base probe fails
T10   no general RSA or poly(log N) claim
```

## 4. What it means

The fixed-budget public state covers only `2^T` powers of a random orbit whose period
divides `lambda ~ 2^2038`. The FFT has no order peak and the blind recovery fails. The
E156 full orbit works because the order is small and the full orbit is prepared; the
Kitaev control works because the phase `c/r` is supplied. Neither supplies the random
base's `2^2038` phase source.

This is a negative: the `2^2048` phase source is not prepared by the E85 recursive
power state at T=18/20/22, and the sampled Kitaev rungs need the same phase source.

## 5. The wall

```text
1  the E156 small-order full orbit passes.
2  the Kitaev control with c/r supplied passes.
3  the fixed-budget E85 state fails for the random base at T=18,20,22.
4  lambda is 2038 bits; the fixed budget is 2^22; the Kitaev budget is 22 bits.
5  the random-base 2^2038 phase source is not prepared.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit tape and the 2^20-cell capacity wall
tape-native loop: write the orbit, read the period, uncompute, SHA verify
repro: python3 experiments/E176_tape_capacity.py
hardware dependency: none
```
