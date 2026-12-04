# E104 - the order-phase re-encoding on the ACZ line

**Prereg:** `goals/PREREG_E104_ORDER_PHASE_REENCODING.md`
**Code:** `experiments/E104_order_phase.py`
**Run:** `experiments/E104_run.txt`
**Data:** `experiments/E104_order_phase.json`

**Frame:** bridge. It reconstructs the order from the eigenphase `c/r` on the tape; the
phase source is the conditional input, as in E79/E90.

---

## 1. The three changes from E75/E76/E77

```text
1  the phase is c/r with c random and coprime to r, not 1/r. The 1/r phase is tiny and
   the ACZ cannot start; c/r is O(1) like the 50.14 phase.
2  the read is the full tape phase, so the likelihood uses both cos and sin. The cosine
   alone is even and locks to 1-u.
3  the ACZ k range is n^2, not n. The CF needs |u - c/r| < 1/(2r^2); k ~ r^2 is the QPE
   precision. k <= n stops at ~1/n and the CF recovers the wrong denominator.
4  the grid refinement keeps a neighborhood around the posterior and re-grids.
```

## 2. The run

```text
N=65536 a=3 r=16384 c=12345 | new r=16384 u=0.753479003906 ok=True q=40000 factor=[2,32768] restore=True
  cos-only r_cf=31750 fail; k<=n r_cf=62015 fail
N=65535 a=2 r=16    c=7     | new r=16    u=0.437500000000 ok=True q=40000 factor=[255,257] restore=True
  cos-only r_cf=56515 fail; k<=n r_cf=16    pass
N= 8192 a=3 r=2048  c=1235  | new r=2048  u=0.603027343743 ok=True q=40000 factor=[2,4096] restore=True
  cos-only r_cf=7219 fail; k<=n r_cf=7003 fail
N=10403 a=2 r=5100  c=3217  | new r=5100  u=0.630784313721 ok=True q=40000 factor=[101,103] restore=True
  cos-only r_cf=6287 fail; k<=n r_cf=9206 fail
```

Checks 6/6: the new encoding recovers `r` for every case; `pow(a,r,N)=1` and the factor
follows; every tape restores bit-exactly; the cosine-only control fails; the `k<=n`
control fails for the large-`r` cases; the work is bounded at `q=40000`.

## 3. What it establishes

```text
1  the E75/E77 order-grid failure was the encoding: the phase 1/r is exponentially
   small, the cosine is even, and k<=n is below the continued-fraction precision.
2  with c/r, quadrature, and k up to n^2, the ACZ recovers r via the continued fraction:
   r=16384, 16, 2048, 5100, with the factors.
3  the tape restores bit-exactly on every query.
4  the work is q=40000 queries, the ACZ O(q), not the gate QPE.
5  the phase c/r is still the conditional input; the quantum eigenphase source remains
   the wall. This fixes the reconstruction, not the source.
```

The order-phase re-encoding now works on the tape. The phase source is the remaining
conditional object. No jackpot.
