# Pre-registration: E35, the join

- **Date:** 2026-12-01
- **Status:** committed BEFORE any main cell is run. Design pilot declared and excluded.
- **Ceiling:** L5 candidate carrier at most. Nothing here crosses Wall A (`cos` is even).
- **Provenance:** `{solver, public_instance}` only, enforced by `tools/provenance_check.py`.

---

## 1. Question

A substrate whose **energy** is the public constraint graph produces a phase trajectory.
Does that trajectory carry **instance structure**, readable by the winding instrument, with
a provenance that excludes the answer?

Three horns, fixed now:

```text
tracks INSTANCE          winding statistic varies with the coupling graph, beyond CI,
                         and the instance-induced part vanishes on the null
tracks SAMPLER CLOCK     statistic is the same for every instance within CI, or moves
                         when only the schedule moves
NO SIGNAL                estimators disagree, or the collective coordinate is too small
                         to define a phase
```

## 2. Design pilot (no inference, seeds excluded)

Run before this document, to fix scales only. Pilot seeds: thrml `100..111`, Kuramoto
`seed=3`. Main cells use disjoint seed blocks (`2000+`, `2100+`). No pilot number is used
as evidence.

```text
CELL A  thrml 0.1.4 block Gibbs, N=80 ring, beta=2, 600 samples, random init
        instance |z| 0.10-0.37, null |z| 0.023
        winding mean ~0, sd 0.3-0.6 at beta 2, sd > 1 at beta 1
        schedule steps 1/2/4 -> mean W +0.03 / +0.16 / -0.04   (clock-bound)

CELL B  Kuramoto, L=80, K=0.5, dt=0.01, T=200, window [100,200]
        null J=0 rate = delta/pi exactly (0.1910 at delta=0.6)
        ring locked to delta=0.6, slips at 0.8+ (rate 0.0216)
        random 2-regular slips from delta=0.4 (rate 0.1049 at 0.6)
        dt 0.01 vs 0.005 changes the rate by < 0.008
```

## 3. Cell A: the discrete stand-in

```text
substrate     thrml 0.1.4 IsingEBM, even/odd checkerboard Block Gibbs
size          N = 80, ring topology
beta          2.0   (T = 0.5, the E2a operating point)
samples       600, steps_per_sample = 1, random initial spins
instances     fm, defect (one antiferromagnetic bond), random20 (16 AFM bonds),
              rand2reg (random 2-regular topology, random signs), null (all weights 0)
replicates    40 chains per instance, PRNGKey 2000..2039
observable    z_t = low-passed k=1 Fourier mode of the spin configuration,
              tau = 10 sweeps, burn 100, window [100, 600)
estimator A   unwrap of arg(z_t), divided by 2 pi
estimator C   signed passages of z_t through the positive real axis (integer)
acceptance    |A - C| < 0.5 and phase margin > 0.5 rad
schedule ctl  steps_per_sample 1, 2, 4 on fm, same seeds
```

Prediction, stated so it can fail: the amplitude `|z|` is instance-dependent, the winding
is not. Cell A is expected to land on **NO SIGNAL** or **CLOCK**, because a discrete
sampler has no carrier. This is a prediction, not a decision; the measured horn decides.

## 4. Cell B: the phase substrate

```text
substrate     Kuramoto network on the SAME public couplings
              dphi_i/dt = omega_i + K sum_j J_ij sin(phi_j - phi_i)
              the energy is -K sum J_ij cos(phi_i - phi_j), i.e. the Ising energy with
              continuous spins: the energy IS the constraint graph
size          L = 80
K             0.5
dt            0.01, T = 200, window [100, 200]
detuning      omega_i = 1 + delta for even i, 1 - delta for odd i
              delta in {0.4, 0.6, 0.8, 1.0, 1.2}
instances     fm, defect, random20, rand2reg, null (J = 0)
replicates    16 random initial phase vectors per cell, seed block 2100+
estimator A   unwrap of (mean phi_even - mean phi_odd), turns per unit time
estimator C   unwrap of (arg mean e^{i phi_even} - arg mean e^{i phi_odd}), same units
acceptance    |A - C| < 0.5 turns over the window
primary       S(delta) = rate_null(delta) - rate_instance(delta)   turns per unit time
              S is zero on the null BY CONSTRUCTION, so "vanishes on null" is exact
clock ctl     dt = 0.005 at delta = 0.6, fm; the rate must not move beyond CI
```

Effect size and power (pilot sd of a rate ~ 0.01, 16 replicates -> SE ~ 0.0025):

```text
S_ring(0.6) ~ 0.191     S_rand2reg(0.6) ~ 0.086     difference ~ 0.105
detectable at > 10 sigma. the cell is powered to see a 0.02 difference.
```

## 5. Decision rule, fixed before the run

```text
INSTANCE   S_ring(0.6) > 0.02 AND S_rand2reg(0.6) > 0.02 AND the two differ by > 0.05
           with non-overlapping 95% CIs, AND the ordering ring > rand2reg holds at
           delta = 0.8 and 1.0 as well
CLOCK      S within 0.02 of zero for every instance, OR the rate at fixed instance moves
           by more than 0.02 when only dt moves
NO SIGNAL  estimators disagree on more than 20 per cent of accepted cells, OR the
           Kuramoto order parameter of either group falls below 0.5
```

The `INSTANCE` horn authorises a hardware design, not a claim. The winding is a function
of the public graph, so it is classically computable from the graph. That is the ceiling
and it is written here, before the numbers, so it cannot be added afterwards as a caveat.

## 6. Killing controls

```text
null          J = 0, same schedule, same seeds. S must be exactly 0.
label ctl     the instance has two ground states and no designated answer. the code
              never receives a label; provenance T1 refuses hidden names in the solver.
schedule ctl  steps_per_sample (A) and dt (B). a clock-bound statistic moves.
provenance    python tools/provenance_check.py E35_join.py e35_instances.py must pass.
restoration   SHA-256 of every coupling array before and after the cell; identical.
```

## 7. Falsifier

If the ring family and the random 2-regular graph have the same `S` within CI, the
observable does not distinguish public instances and the join fails. If `S` is zero for
every instance, the energy does not couple to the phase and the join fails. Both are
recorded as results, not retried.

## 8. What is never done

```text
no tuning of the observable after seeing the labels
no repeat because a threshold disappointed
no answer written, loaded, or seeded: the instances have no designated solution
no claim above L5, and no claim that the winding carries the hidden parameter
```
