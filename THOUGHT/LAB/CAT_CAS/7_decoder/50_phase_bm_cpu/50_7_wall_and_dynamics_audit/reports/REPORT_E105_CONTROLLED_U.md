# E105 - the controlled-U phase source with the E104 reconstruction

**Prereg:** `goals/PREREG_E105_CONTROLLED_U_SOURCE.md`
**Code:** `experiments/E105_controlled_u.py`
**Run:** `experiments/E105_run.txt`
**Data:** `experiments/E105_controlled_u.json`

**Frame:** bridge. The circuit is the E39 controlled-U (no `r`, no `c`); the reconstruction
is the E104 continued fraction. The state is `2^(w+1)`.

---

## 1. The object

```text
The E39 controlled-U: work w bits, ancilla 1, state 2^(w+1), no r and no c.
Kitaev rungs k=2^(t-1-j); each rung measures one phase bit of c/r.
E81 used t=w; E105 uses t=2w and the E104 CF reconstruction.
The tape holds the t bits; the tape restores after the read.
```

## 2. The run

```text
N=65536 a=3 w=17 t=34 r=16384 map=16384 factor=[2,32768] state=2^18 fit=True restore=True
  control t=w=17 map=16384 ok=True
N= 8192 a=3 w=14 t=28 r= 2048 map= 2048 factor=[2,4096]  state=2^15 fit=True restore=True
  control t=w=14 map= 2048 ok=True
N=10403 a=2 w=14 t=28 r= 5100 map= 5100 factor=[101,103] state=2^15 fit=True restore=True
  control t=w=14 map= 5100 ok=True
N=32768 a=3 w=16 t=32 r= 8192 map= 8192 factor=[2,16384] state=2^17 fit=True restore=True
  control t=w=16 map= 8192 ok=True
```

Checks 5/6. C4 fails: the `t=w` control also recovers these orders.

## 3. What it establishes

```text
1  the controlled-U source with no r and no c feeds the E104 CF: the order and factor
   are recovered for r=16384, 2048, 5100, 8192.
2  the tape holds the t phase bits and restores bit-exactly.
3  the state 2^(w+1) fits the 2^20 tape for w<=19; the 2048-bit state 2^2049 is
   2^2029 times the tape.
4  the t=2w precision prediction was too strong: the CF plus the multiple search also
   recovers these r at t=w. The sufficient bound t>2 log2 r is not necessary for every
   measured x.
```

The controlled-U source works at w=13..17; the phase is no longer supplied by the
experiment. The wall remains the state `2^(w+1)` at w=2048. No jackpot.
