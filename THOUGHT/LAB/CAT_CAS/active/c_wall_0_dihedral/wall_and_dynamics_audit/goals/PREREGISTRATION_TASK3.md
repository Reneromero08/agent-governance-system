# Pre-registration: Task 3 replications (E37, E38)

- **Date:** 2026-12-01
- **Status:** committed BEFORE either cell is run.
- **Scope:** two replications requested by the mission. Neither touches Wall A.

---

## E37. The coupling-point law at a second L and a second n

**What is already done.** `E_B_coupling_replication.py` replicated the **endpoints**
`k = 1` versus `k = 48` at `n = 128 / L = 96` and `n = 256 / L = 160`:

```text
n=128 L=96   20/20 vs 5/20   Fisher 7.7e-07
n=256 L=160  20/20 vs 1/20   Fisher 3.0e-10
```

That is not the law. The law in `FINAL_REPORT` section 4 is the **shape** in `h`, an
inverted U with a peak at one or a few hubs. It was measured only at `n = 128 / L = 80`.
E37 measures the shape at both new cells.

**Design, fixed now.**

```text
cells        (n=128, L=96) 12 seeds      (n=256, L=160) 10 seeds
h in         1, 2, 4, 8, 16, 32, 48
T            600, H = 0.002, random init in [-0.01, 0.01]
invariants   edges = n, rank = n-1, exactly 2 solutions, 2-core = L, in every cell
attachment   round-robin on h distinct cycle nodes, identical rule in both cells
harness      E_B_coupling_replication.py, unchanged build and run
```

**Hypothesis.** `p(h=1) - p(h=48) > 0.5` in both cells, and `p(h<=8) > p(h>=32)` in
both, i.e. the inverted U replicates.

**Falsifier.** No difference between the ends in either cell, or the shape reverses.

**Power.** At `p = 1.0` versus `p = 0.25`, 10 seeds give Fisher `p < 0.001`. The
endpoint comparison is powered at both cells; the intermediate points are descriptive
and their CIs are reported, not tested.

**Decision.** Both cells replicate: the law is replicated. One of two: partially
replicated, reported as such. Neither: withdrawn.

## E38. fix2 softmin at T = 6000, independent inits

**What is already done.** `E_C_horizon.py` ran `fix2` at `T = 2000`, 15 **random**
inits, and found no witness and no trend to `0.5`:

```text
solved 0/15
final violation mean 0.8008  sd 0.0276  min 0.7133  max 0.8193
```

The earlier `T = 6000` run was one deterministic trajectory, so it cannot answer the
asymptote. E38 extends the independent design to `T = 6000`.

**Design, fixed now.**

```text
flow         fix2, softmin tau = 0.05, box = 1
T            6000 (3,000,000 steps), H = 0.002
inits        15 random in [-0.01, 0.01], seeds 910001 + 977 s, as E_C
logging      violation at T = 0, 500, 1000, ..., 6000
early stop   only if a seed reaches violation < 0.5 and accepts; record the step
```

**Hypothesis.** The late-time violation is a **floor**: the mean over T in
`[3000, 6000]` stays in `[0.65, 0.90]` and its slope is smaller than `0.05` per 3000
time units in absolute value.

**Three outcomes, fixed before the run.**

```text
WITNESS          late mean < 0.5, or any seed solved; direction toward 0
RE-SYMMETRIZATION late mean within 0.05 of 0.5, direction toward 0.5
FLOOR            neither, with the band and the slope reported
```

**Falsifier.** A late mean that is not classifiable into the three (this cannot happen
by construction), or a seed that crosses `0.5` without accepting (a near-witness that
the acceptance test rejects, which is reported separately).

**Power.** The `T = 2000` sd is `0.0276`; 15 seeds give a standard error of `0.007`,
so a shift of `0.03` between the early and late windows is detectable at 4 sigma.

## What is not claimed

```text
E37 is a replication of a single-cell law, not a mechanism.
E38 is a horizon extension, not a solution claim.
Neither is a Wall A crossing, and neither is connected to d.
The provenance rule is not involved: no field carries a hidden parameter.
```
