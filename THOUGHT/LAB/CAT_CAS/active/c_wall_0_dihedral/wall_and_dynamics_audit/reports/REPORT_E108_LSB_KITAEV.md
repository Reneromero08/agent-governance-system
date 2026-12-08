# E108 - the corrected LSB-first Kitaev readout

**Prereg:** `goals/PREREG_E108_LSB_KITAEV.md`
**Code:** `experiments/E108_lsb_kitaev.py`
**Run:** `experiments/E108_run.txt`
**Data:** `experiments/E108_lsb_kitaev.json`

**Frame:** bridge. The corrected readout is LSB-first with the feedback phase; the source
is the E39 controlled-U. No `c` is supplied to the source.

---

## 1. The correction

```text
E81/E105/E106: k=2^(t-1-j), no feedback; the outcome is the sign of cos(2 pi k phi),
not the phase bit. E107 exposed it.
E108: for bit b_j, k=2^(j-1) (LSB-first) and theta=-2 pi L / 2^(t-j+1), where L is the
already-measured lower-bit integer. Then cos(2 pi (k phi + theta/2 pi)) = (-1)^b_j.
```

## 2. The run

```text
eigen c=1 r=4 t=8 x=192 u=0.7500 ok=True
eigen c=3 r=4 t=8 x=64  u=0.2500 ok=True

full w=17 N=82519  r=40940 t=34 map=None factor=[] tape=True
full w=18 N=195673 r=97394 t=36 map=None factor=[] tape=True
full w=19 N=325183 r= 9000 t=38 map=None factor=[] tape=True
full w=20 N=696649 r=38610 t=40 map=None factor=[] tape=True

orbit w=20 N=1048575        r=20 t=12 map=20 factor=[1023,1025]       state=2r=40 fit=True compression=5.24e+04
orbit w=24 N=16777215       r=24 t=12 map=24 factor=[4095,4097]       state=2r=48 fit=True compression=6.99e+05
orbit w=28 N=268435455      r=28 t=12 map=28 factor=[16383,16385]     state=2r=56 fit=True compression=9.59e+06
orbit w=32 N=4294967295     r=32 t=14 map=32 factor=[65535,65537]     state=2r=64 fit=True compression=1.34e+08
orbit w=40 N=1099511627775  r=40 t=14 map=40 factor=[1048575,1048577] state=2r=80 fit=True compression=2.75e+10
```

Checks 4/6. C1 passes: the eigenstate bits are exact for `c=1,3` (`c=2` has
`gcd(c,r)=2` and is skipped). C4/C5/C6 pass: the orbit compression recovers the order
and factor at w=20..40, the `2r` state fits the tape, and every tape restores. C2/C3
fail: the full-state source from `|1>` still does not recover the order at w=17..20.

## 3. What it establishes

```text
1  the LSB-first feedback readout is correct: exact on the known eigenstate.
2  the orbit compression 2r recovers the order/factor at w=20..40 and restores, with
   compression 2.75e10 at w=40.
3  the full-state source from |1> fails at large r: the iterative feedback assumes a
   definite eigenstate, and |1> is a superposition of r eigenstates. For small r
   (Mersenne r=20..40) the feedback happens to pin the phase; for r~9e3..4e4 it does not.
4  E105/E106's order recoveries used the wrong readout and are WITHDRAWN. E104's ACZ
   uses the cosine directly and is unaffected.
5  the missing object is the eigenstate (the phase c/r), not the readout.
```

The readout is fixed. The orbit compression works when the state is the (small-r)
eigenstate mixture. The full source from `|1>` needs the eigenstate preparation. No
jackpot.
