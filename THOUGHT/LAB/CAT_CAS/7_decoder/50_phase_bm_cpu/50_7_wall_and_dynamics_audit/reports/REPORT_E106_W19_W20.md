# E106 - the controlled-U source at w=19-20 and the exact tape cutoff

**Prereg:** `goals/PREREG_E106_W19_W20_CUTOFF.md`
**Code:** `experiments/E106_w19_w20.py`
**Run:** `experiments/E106_run.txt`
**Data:** `experiments/E106_w19_w20.json`

**Frame:** bridge. The circuit is the E39 controlled-U (no `r`, no `c`); the state is
`2^(w+1)` complex amplitudes; the tape is `2^20` cells of 8 bytes.

---

## 1. The run

```text
w=17 N=82519  r=40940 t=34 map=40940 factor=[179,461] amps=262144  bytes=4MB   fit_complex=True  time=0.1s restore=True
w=18 N=195673 r=97394 t=36 map=97394 factor=[]        amps=524288  bytes=8MB   fit_complex=True  time=0.2s restore=True
w=19 N=325183 r= 9000 t=38 map= 9000 factor=[433,751] amps=1048576 bytes=16MB  fit_complex=False time=0.7s restore=True
w=20 N=696649 r=38610 t=40 map=38610 factor=[]        amps=2097152 bytes=32MB  fit_complex=False time=2.0s restore=True
```

Checks 6/6: the order is recovered for `w=17..20`; `pow(a,r,N)=1`; the tape bits read
and restore bit-exactly; the complex-state cutoff is `w=18`; the amplitude-count cutoff
is `w=19`; the 2048-bit state is `2^2029` times the tape.

The empty factors at `w=18,20` are the bad-base cases (the order is even but
`gcd(a^(r/2)+/-1,N)` is trivial); the standard base retry applies. The order itself is
recovered and `pow` holds.

## 2. The exact cutoff

```text
tape = 2^20 cells * 8 bytes = 8 MB.
state = 2^(w+1) complex128 amplitudes * 16 bytes.

one real amplitude per cell  2^(w+1) <= 2^20   -> w <= 19
one complex amplitude = 2 cells  2^(w+1)*2 <= 2^20 -> w <= 18
```

So the exact state cutoff is `w=18` for the complex state and `w=19` for the amplitude
count. `w=20` exceeds both: 32 MB vs 8 MB, 2^21 amplitudes vs 2^20 cells.

## 3. What it establishes

```text
1  the controlled-U source runs to w=20 (2^21 amplitudes, 32 MB) in RAM; the order is
   recovered and the tape restores.
2  the exact tape cutoff is w=18 for complex amplitudes and w=19 for counts.
3  the 2048-bit state 2^2049 is 2^2029 times the tape; that is the wall.
4  the source is real to w=20; the compression of the orbit/eigenstate is the next test.
```

The controlled-U source works past the tape boundary in RAM; the tape-native source
stops at `w=18` (complex) or `w=19` (count). No jackpot.
