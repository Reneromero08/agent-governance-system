# PREREG E187 - the hidden-factor label test

**Status:** the device mode and the paired-instance test were fixed before the passing run.
The first run failed four checks because the oracle margin was compared with a signed
`min`; the oracle margins are `+m` for d and `-m` for N-d, so the check now uses
`min(abs(m))`. The device behavior was unchanged. The passing run is
`experiments/E187_run.txt`.

**Frame:** bridge. It carries the public table factors, the two scan-step factors, the
random null, and the conditional oracle factors.

**Carrier:** qemu_phase
**Geometry:** N phase/pi cells; mode 5 is an explicit factor tape at 0x8000; the factor is
a rank-1 field `h_i = a_i (S - a_i x_i)` with an O(N) incremental sum
**Repro:** python3 experiments/E187_qemu_hidden_factor.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the qemu_phase_tape mode 5 explicit factor tape; the public score
tables for N=64/128/256/512, each generated twice with the same seed for hidden labels d
and N-d; the five table-derived factors; the two scan-step factors at d and N-d; four
random factors per table; the conditional oracle factor (o_d for the d instance, o_nd for
the N-d instance).

**Verification inputs:** the bit-identity of the d and N-d tables; the full scan; the
device carry of every factor; the paired label accuracy of the public factors, the
scan-step factors, the random null, and the oracle selection; the SHA-256 factor-tape
digest; RESTORE.

**Hypothesis:** the public table is even, so the d and N-d instances are bit-identical and
every public factor scores 0.5 on the paired label; the conditional oracle selection
scores 1.0; the random null scores 0.5; the factor tape restores.

**Predicted outcome:** public table 0.5, public step 0.5, random 0.5, oracle 1.0; SHA-256
unchanged; RESTORE clears.

## The object

```text
device     qemu-phase-tape, mode 5 (explicit factor), BAR0 8 MiB
regions    scores 0x1000, phases 0x3000, factor 0x8000
registers  ITER=30, KAPPA=beta, TEMP=0, SEED, MODE=5
factor     a_i = J[i] in {+1,-1}; h_i = a_i (S - a_i x_i); O(N) per sweep
digest     scores (4N bytes) + factor (N bytes)
label      pred = d if corr(x, o_d) > corr(x, o_nd) else N-d
           o_k = +1 for x <= k, -1 otherwise
paired      the same table and the same public factor are used for both labels, so a
            fixed prediction scores 0.5; the oracle picks o_d or o_nd from the label
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each N: the d and N-d tables are bit-identical.
T3   for each N: the full scan hits the public peak.
T4   for each N: the device carries every factor exactly.
T5   for each N: the public table factors are at paired chance (0.5).
T6   for each N: the public scan-step factors are at paired chance (0.5).
T7   for each N: the random null is at paired chance (0.5).
T8   for each N: the oracle selection labels both orientations (1.0).
T9   for each N: the oracle margin magnitude exceeds 0.5.
T10  for each N: the SHA-256 factor tape is unchanged.
T11  for each N: the public table margins are null-scale.
T12  the score, phase, and factor regions do not overlap.
T13  RESTORE clears the score, factor, phase, and digest tape.
T14  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
