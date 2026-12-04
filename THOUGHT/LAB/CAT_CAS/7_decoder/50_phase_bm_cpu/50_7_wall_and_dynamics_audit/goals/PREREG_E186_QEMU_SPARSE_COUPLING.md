# PREREG E186 - the factored and sparse EBM coupling

**Status:** the device modes and the case matrix were fixed before the passing run. The
first smoke test exposed a host/device edge-packing mismatch (i and j swapped); the fix
puts j in bits 0..10, i in bits 11..21, and the sign in bit 22. The passing run is
`experiments/E186_run.txt`.

**Frame:** bridge. It carries the public factor, the sparse public edge list, and the
random-sign sparse null.

**Carrier:** qemu_phase
**Geometry:** N binary phase/pi cells; mode 3 uses the rank-1 factor a = sign(scores) with
an O(N) incremental Gibbs field; mode 4 uses c directed edges per row with an O(cN)
edge-list Gibbs field
**Repro:** python3 experiments/E186_qemu_sparse_coupling.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the qemu_phase_tape device with mode 3 (factored) and mode 4
(sparse); the public dihedral score tables for N=64/128/256/512/1024/2048; the public sign
factor; the sparse public edge list with c=4/8/16/32; the random-sign sparse null with the
same edge set; zero bias; 4 seeds.

**Verification inputs:** the device identity, the score/edge read-back, the public sample
overlap, the random null, the per-mode SHA-256 tape digest, RESTORE, the full-scan control,
and the representation arithmetic.

**Hypothesis:** the rank-1 factor carries the public sign pattern in O(N); the sparse edge
list carries it in O(cN); the random-sign sparse null does not; the tape restores.

**Predicted outcome:** factored public 1.000; sparse public >= 0.9; random null <= 0.4;
SHA-256 unchanged; RESTORE clears; at N=2048 the c=4 edge list is 32 KiB against 4 MiB
dense.

## The object

```text
device     qemu-phase-tape, mode 3 (factored) and mode 4 (sparse), BAR0 8 MiB
regions    scores 0x1000, phases 0x3000, edges 0x8000
registers  ITER=30, KAPPA=beta, TEMP=0, SEED, MODE, EDGES, C
mode 3     a_i = sign(scores_i); S = sum a_i x_i; h_i = a_i (S - a_i x_i); O(N) per sweep
mode 4     c edges per row, word = j | (i << 11) | (sign << 22); h_i = sum J_ij x_j
digest     mode 3 scores only; mode 4 scores + 4*edges bytes
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each N: the factored public overlap is >= 0.9.
T3   for each N: the random factor null is <= 0.4.
T4   for each N: the factored public exceeds the null by >= 0.5.
T5   for each N: the mode-3 SHA-256 digest is unchanged.
T6   for each N: mode 3 runs 30 sweeps and DONE.
T7   for each N: the full scan hits the target.
T8   for each (N,c): the sparse public overlap is >= 0.9.
T9   for each (N,c): the random sparse null is <= 0.4.
T10  for each (N,c): the sparse public exceeds the null by >= 0.5.
T11  for each (N,c): the mode-4 SHA-256 digest is unchanged.
T12  for each (N,c): mode 4 runs 30 sweeps and DONE.
T13  the factored coupling is O(N).
T14  the sparse c=4 coupling is < 1/100 of dense at N=2048.
T15  the sparse bytes per node are constant in N.
T16  the edge list fits the BAR at N=2048, c=32.
T17  the dense J exceeds the BAR at N=4096.
T18  the score, phase, and edge regions do not overlap.
T19  RESTORE clears the score, edge, phase, and digest tape.
T20  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
