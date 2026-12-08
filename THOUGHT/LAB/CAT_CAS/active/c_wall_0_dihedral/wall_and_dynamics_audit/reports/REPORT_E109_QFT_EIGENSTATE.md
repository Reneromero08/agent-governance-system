# E109 - the QFT-prepared eigenstate and the ACZ readout at larger r

**Prereg:** `goals/PREREG_E109_QFT_EIGENSTATE.md`
**Code:** `experiments/E109_qft_eigenstate.py`
**Run:** `experiments/E109_run.txt`
**Data:** `experiments/E109_qft_eigenstate.json`

**Frame:** bridge. The eigenstate is prepared by the orbit QFT; `c` is measured, not
supplied. The readout is the E104 ACZ.

---

## 1. The run

```text
N=82519  a=2 r=40940 c=26477 phase_err=0.00e+00 u=0.646726917440 q=40000 map=40940 factor=[179,461] restore=True compression=6.40e+00 fit=True
N=195673 a=2 r=97394 c=40936 phase_err=0.00e+00 u=0.420313366326 q=192   map=97394 factor=[]        restore=True compression=5.38e+00 fit=True
N=325183 a=2 r= 9000 c= 3074 phase_err=0.00e+00 u=0.341555555556 q=192   map= 9000 factor=[433,751] restore=True compression=1.17e+02 fit=True
N=696649 a=2 r=38610 c=11126 phase_err=0.00e+00 u=0.288163688164 q=192   map=38610 factor=[]        restore=True compression=5.43e+01 fit=True
```

Checks 6/6: the QFT phase matches `c/r`; the ACZ recovers the order at the larger r;
`pow(a,r,N)=1` and the factor follows for the good bases; every tape restores; the orbit
state `r` fits and compresses `2^(w+1)`; the preparation measures `c` but still needs
`r`.

## 2. The two readouts

```text
LSB bit readout (E108): for non-dyadic r the Hadamard-test p0 is cos^2(pi frac), not
0/1. On the exact r=20 eigenstate the first rung gives p0=0.6545, not 1 or 0. The bits
are probabilistic; the large-r source fails.
ACZ (E104): reads the full phase c/r (cos and sin), so the non-dyadic expansion is not
a problem. It recovers r=40940, 97394, 9000, 38610.
```

The QFT preparation is exact. The ACZ is the robust readout; the LSB bit readout is
only reliable for dyadic/small denominators.

## 3. The remaining wall

```text
The QFT acts on r states. Preparing |u_c> requires the orbit length r: |0> -> FFT_r ->
measure c -> inverse FFT_r. The c is measured, not supplied, but the FFT size is r.
So the eigenstate is prepared without c, but not without r. r is the unknown.
```

The phase source is now: given `r`, the QFT+eigenstate+ACZ recovers `r` and the factor.
The circularity is `r` itself. For RSA, `r ~ 2^w`, so the QFT/state is exponential; the
compression is 5-117x here, not 2^n.

No jackpot.
