# E110 - the sine bit readout on the eigenstate and the |1> source

**Prereg:** `goals/PREREG_E110_SINE_BITS.md`
**Code:** `experiments/E110_sine_bits.py`
**Run:** `experiments/E110_run.txt`
**Data:** `experiments/E110_sine_bits.json`

**Frame:** bridge. Tests the sine bit observable on the QFT eigenstate and on the `|1>`
source; no `r` is supplied to the `|1>` source.

---

## 1. The run

```text
N=82519  w=17 r=40940 c=32845 t=36 eigen_phase_err=3.27e-01 eigen_map=None full_map=None tape=True
N=195673 w=18 r=97394 c=11219 t=38 eigen_phase_err=2.03e-01 eigen_map=None full_map=None tape=True
N=325183 w=19 r= 9000 c= 1467 t=40 eigen_phase_err=3.56e-01 eigen_map=None full_map=None tape=True
```

Checks 3/5. C3, C4, C5 pass: the `|1>` source still fails, the tapes restore, and the
eigenstate `2r` fits and compresses. C1 and C2 fail: the sine bits do not match the
eigenstate phase, and the order is not recovered.

## 2. What it means

The phase bit `[2^j c/r > 1/2]` is the sign of `sin(2 pi 2^j c/r)`. For a non-dyadic
`r`, `c/r` has an infinite binary expansion; at the truncation boundary the sine
probability is near 0.5, so the measured bits are random. The sine test fails on the
exact eigenstate, not just on `|1>`. The cosine+feedback (E108) is exact only for
dyadic/small denominators; the orbit Mersenne successes were small-`r`/CF luck.

The ACZ (E104/E109) reads the full phase `c/r` with both quadratures and does not use
the fragile bits; it is the robust readout.

## 3. The wall

```text
1  the bit readouts (cosine, sine, with/without feedback) are fragile for non-dyadic r.
2  the ACZ is robust, but it needs the eigenstate c/r.
3  the QFT eigenstate preparation needs the orbit length r (E109).
4  the |1> source still fails: the sequential measurements do not pin a single c.
```

The r-circularity is not broken by the bit readout. The robust path remains
eigenstate + ACZ, and the eigenstate needs `r`. No jackpot.
