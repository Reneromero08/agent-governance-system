# E107 - the orbit-basis compression and the Kitaev bit-convention bug

**Prereg:** `goals/PREREG_E107_ORBIT_COMPRESSION.md`
**Code:** `experiments/E107_orbit_compression.py`
**Run:** `experiments/E107_run.txt`
**Data:** `experiments/E107_orbit_compression.json`

**Frame:** bridge. The orbit basis is an exact relabeling of the work register on the
orbit; the controlled-U is a cyclic shift.

---

## 1. The run

```text
w=20 N=1048575        r=20 t=12 map=None factor=[] state=2r=40  (640 B)  full=2^21 compression=5.24e+04 fit=True restore=True
w=24 N=16777215       r=24 t=12 map=None factor=[] state=2r=48  (768 B)  full=2^25 compression=6.99e+05 fit=True restore=True
w=28 N=268435455      r=28 t=12 map=None factor=[] state=2r=56  (896 B)  full=2^29 compression=9.59e+06 fit=True restore=True
w=32 N=4294967295     r=32 t=14 map=4096 factor=[] state=2r=64  (1024 B) full=2^33 compression=1.34e+08 fit=True restore=True
w=40 N=1099511627775  r=40 t=14 map=None factor=[] state=2r=80  (1280 B) full=2^41 compression=2.75e+10 fit=True restore=True
```

Checks 4/6. C1, C4, C5, C6 pass: the orbit closes at the true order; the compressed
state `2r` fits the tape at every w; the compression ratio grows to `2.75e10` at w=40;
the tape bits read and the tape restores. C2 and C3 fail: the orbit-basis Kitaev does
not recover the order; `w=32` returns 4096, a multiple, not 32.

## 2. The finding

The compression is exact. The work register is supported on the `r` orbit elements; in
the orbit basis the controlled-U is `j -> j+k mod r`, so the state is `2r` amplitudes,
not `2^(w+1)`. At w=40 the full state is `2^41` (35 TB complex); the orbit state is 80
amplitudes (1.28 KB). The tape restores.

The failure is the phase readout, not the compression. The E81/E105/E106 Kitaev code
measures the Hadamard-test probability `(1+cos(2 pi k phi))/2` at `k=2^(t-1-j)` and treats the
outcome as the binary bit, with no LSB-first feedback. That outcome is the sign of the
cosine, not the bit of `phi`; the CF/multiple search masked it in E105/E106 at the tested
sizes. In the orbit basis the mask is gone, and the recovery fails.

## 3. What it establishes and what it withdraws

```text
1  the orbit compression is exact and fits the tape at w=20..40 for Mersenne N.
2  the compression ratio is 2^(w+1)/(2r); for r=w, up to 2.75e10 at w=40.
3  the tape restores bit-exactly.
4  the E81 MSB-first no-feedback Kitaev bit convention is wrong: it reads cosine signs,
   not phase bits. The orbit-basis recovery fails (C2/C3).
5  E105/E106 used the same convention; their order recoveries are PROVISIONAL and need
   the corrected readout.
6  E104's ACZ uses the cosine directly, not the Kitaev bits; it is unaffected.
```

The compressed state is real; the phase source readout is the bug. No jackpot.
