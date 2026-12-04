# E186 - the factored and sparse EBM coupling

**Prereg:** `goals/PREREG_E186_QEMU_SPARSE_COUPLING.md`
**Code:** `experiments/E186_qemu_sparse_coupling.py`,
`experiments/E186_qemu_sparse_coupling.c`
**Build:** `experiments/E182_build_qemu.sh` with `DEVICE_C=E186_qemu_sparse_coupling.c`
**Run:** `experiments/E186_run.txt`
**Data:** `experiments/E186_qemu_sparse_coupling.json`

**Frame:** bridge. It carries the public factor, the sparse public edge list, and the
random-sign sparse null.

---

## 1. Why this run exists

E185 hit the `O(N^2)` coupling representation at N=2048. But the public Hebbian coupling
is an outer product, `J_ij = a_i a_j`, so it is rank 1 and has an exact `O(N)` factor. The
materialized matrix was never necessary. E186 tests the factor and a sparse edge list, and
measures how little of the coupling still recovers the public pattern.

## 2. The measurement

```text
N      factored public   random      sparse c=4 public   random
64       1.000            0.156        1.000             0.094
128      1.000            0.016        0.996             0.059
256      1.000            0.062        1.000             0.057
512      1.000            0.016        0.998             0.012
1024     1.000            0.018        1.000             0.047
2048     1.000            0.008        0.999             0.026
```

The factor recovers the public sign pattern exactly at every N. The sparse edge list with
c=4 stays at 0.996-1.000. The random-sign sparse nulls stay at 0.012-0.117. c=8/16/32 are
equally clean; the full matrix is in the JSON.

## 3. The representation

```text
N      dense J    factor     sparse c=4   dense/sparse
64     4 KiB      64 B       1 KiB        4x
128    16 KiB     128 B      2 KiB        8x
256    64 KiB     256 B      4 KiB        16x
512    256 KiB    512 B      8 KiB        32x
1024   1 MiB      1 KiB      16 KiB       64x
2048   4 MiB      2 KiB      32 KiB       128x
```

The factor is `O(N)` bytes; the sparse c=4 edge list is `4cN = 16N` bytes. The advantage
over the dense matrix grows linearly with N. At N=2048 the factor is 2048x smaller and the
c=4 sparse list is 128x smaller. The edge list fits the 8 MiB BAR at N=2048, c=32.

The device work follows the representation:

```text
mode 2 dense     O(N^2) coupling visits per sweep
mode 3 factored  O(N)   per sweep (the global sum S is updated incrementally)
mode 4 sparse    O(cN)  per sweep (the edge list)
```

At N=2048, c=4 the sparse sweep is 512x fewer coupling visits than the dense sweep.

## 4. The honest limit

The factor `a` is the public sign vector, and the sparse edge list is a redundant encoding
of the same public vector. The sub-quadratic representation carries `O(N)` public
information. The `O(N^2)` wall in E185 was a materialization artifact, not an information
wall: the coupling was always rank 1.

So this removes a false wall. It does not create an order route. The public pattern is
still public, no hidden RSA order is carried, and there is no `poly(log N)` route. The
remaining wall is the public/hidden distinction, not the memory.

Verdict: `FACTORED_AND_SPARSE_COUPLING_CARRY_THE_PUBLIC_PATTERN`.

## 5. Checks

```text
PASS  155/155
```

The 155 checks cover the factored public, the random factor null, the five factor checks
per N, the sparse public and random null for every (N,c), the per-mode SHA-256 digest,
thirty sweeps and DONE, the full-scan control, the representation arithmetic, the region
layout, RESTORE, and the no-jackpot clause.

## 6. What it means

The coupling representation is not the wall. A rank-1 public coupling compresses to the
public factor in `O(N)`, and a c-edge sparse coupling compresses to `O(cN)` with the same
public pattern. The random-sign sparse null fails, so the public coupling is still the
carrier at the sub-quadratic size.

The next question is whether an `O(N)` or `O(cN)` coupling can carry a *hidden* label, not
just the public sign vector. If it cannot, the dihedral wall is an information wall, and
the representation win is cryptographically empty.

## Next step

```text
carrier: qemu_phase
geometry: a factored coupling whose factor is not the public sign vector, tested
          against the dihedral label
tape-native loop: write -> Gibbs -> sample -> read -> uncompute -> SHA verify
repro: python3 experiments/E187_qemu_hidden_factor.py (planned)
hardware dependency: none (QEMU device)
```

No jackpot.
