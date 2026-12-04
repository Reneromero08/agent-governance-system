# Ablation result: the freeze is not the clamp, the min, or the init

- **Date:** 2026-11-30
- **Pre-registration:** `PREREGISTRATION_2026_11_30.md` (committed `ef18f22ad`, before any cell)
- **Harness:** `ablation_flow.py`, validated to **0.0** deviation against
  `vector_flow.step` at `box=1, tau=None` before any cell was run
- **Cells:** 6 (baseline, 3 single fixes, 2 combined), 15 seeds each, `T = 600`
- **Verdict:** pre-registered "none works" horn. Three candidate defects eliminated.

> **Status of this file.** It covers the three-defect ablation only (Sections 1-8). The
> later results of batch A-E are reported in:
>
> ```text
> ABLATION_A_RESULT.md    energy ablation A and A2. Withdraws the claim that the
>                         obstruction is the energy function and replaces it with the
>                         claim that it is the update rule.
> RESULTS_BCD.md          coupling-point replication B (p < 0.0001 at two sizes),
>                         horizon C (0/15, violation rises to 0.80), leak test D
>                         (0.511 [0.439, 0.582]).
> RESULTS_3BODY.md        the 3-body generalization: the update-rule effect holds in
>                         direction (p ~ 2e-6) but falls by ~8x in magnitude; the
>                         coupling effect transfers (p = 1.9e-16).
> ```
>
> Where this file and those disagree, they do not: this file's statement that the three
> design defects are not the cause survives. What changes is the *attribution* of the
> failure. Section 7 below records the revision.

## 1. Design

State space and update rule held fixed; one feature changed per cell.

```text
fix 1   box width        [-1,1] hard clamp  ->  [-4,4]
fix 2   smooth the min   hard min / hard argmin mask  ->  log-sum-exp / softmax (tau=0.05)
fix 3   init off threshold   shipped 0.01*(i+1)/n  ->  10x that
```

Object: bare cycle, `n = 128`, every node degree 2, 128 edges, rank 127, exactly 2
solutions related by the global flip. `h = 0.002`, `T = 600` (300,000 steps).

## 2. Results

| cell | solved | p | 95% CI | final max-violation | pinned fraction |
|---|---|---|---|---|---|
| baseline | 0/15 | 0.00 | [0.00, 0.20] | 0.8453 | 0.797 |
| fix1 box=4 | 0/15 | 0.00 | [0.00, 0.20] | 0.8549 | **0.000** |
| fix2 softmin | 0/15 | 0.00 | [0.00, 0.20] | **0.5725** | 0.906 |
| fix3 init x10 | 0/15 | 0.00 | [0.00, 0.20] | 0.8280 | 0.719 |
| fix1+2 | 0/15 | 0.00 | [0.00, 0.20] | 0.6606 | 0.000 |
| fix1+2+3 | 0/15 | 0.00 | [0.00, 0.20] | 0.8238 | 0.000 |

Ranked by final violation: `fix2` 0.5725, `fix1+2` 0.6606, `fix3` 0.8280,
`fix1+2+3` 0.8238, baseline 0.8453, `fix1` 0.8549.

## 3. The hypothesis this falsifies

The previous turn asserted, on the basis of the chatter diagnostic:

> the flow freezes because of a hard clamp on a bounded box, and then rattles on the
> face. An analog oscillator network has no `clip(-1,1)`.

`fix1` removes the clamp. Result:

```text
pinned fraction   0.797  ->  0.000     saturation eliminated entirely
final violation   0.8453 ->  0.8549    slightly worse
solved            0/15   ->  0/15
```

**No saturation, same failure.** The boundary was not the cause. The freeze
hypothesis is withdrawn, and it took one cell to kill it.

## 4. What is now eliminated

| candidate | test | verdict |
|---|---|---|
| the hard clamp | box widened, saturation to 0.000 | **eliminated** |
| the `min` kink | log-sum-exp + softmax, violation improves 0.85 to 0.57 | **eliminated** |
| the threshold-straddling init | init scaled 10x | **eliminated** |
| any of them combined | 1+2 and 1+2+3 | **eliminated** |

Softening the `min` helps the violation most (`0.5725`, within 0.07 of the 0.5
acceptance threshold) and still does not cross.

## 5. The statement this supports

> The clause flow's vector field does not have the witnesses of the bare
> 128-variable cycle as attracting fixed points, and the three candidate design
> defects are not why. No trajectory from these initial conditions reached a
> witness within the horizon across six configurations.

### 5.1 The witness is a saddle, measured

An earlier reading (and two independent reviewer suggestions) held that the
witness must be a fixed point: at a witness the rigidity term vanishes because
`sign - v = 0`, so `dv = 0`. That is wrong at the first step. For an XOR clause the
two literals are complementary, so at `v = +1` the clause `(x_a OR not x_b)` has
defect `0` on `x_a` and defect `2` on `not x_b` because `1 - (-1)(+1) = 2`. Hence
`min = 0` but `min(other) = 2`, and the gradient term is `0.5 * (+1) * 2 = 1.0`.
The rigidity term is indeed zero; the gradient is not.

Measured at `v = all +1`, `short = long = 1`:

```text
raw |dv|                 1.000000 on all 128 coordinates
projected at box = 1     0.000000    <- clip zeroes the outward derivative
projected at box = 4     1.000000    <- interior; it moves outward
voltage Jacobian (finite difference, eps = 1e-7)
  eigenvalues            128
  Re > +1e-6             43      max +1.000
  Re < -1e-6             85      min -3.000
  |Re| <= 1e-6            0
```

**The witness is a saddle with 43 unstable directions, and it is stationary in the
shipped system only because `clip(-1,1)` zeroes the outward derivative at the
boundary.** The clamp manufactures the fixed point. This strengthens rather than
weakens the claim above: the witnesses are not attracting.

Scope: the Jacobian is the voltage block at fixed memory. Memory variables decay
independently and do not push `v` off the witness.

### 5.2 No asymptote at ten times the horizon

`fix2` (softmin) was extended to `T = 6000`, 3,000,000 steps:

```text
step            maxviol   mean|v|   pinned
      0          0.5050    0.0050    0.000
500,000          0.7602    0.9728    0.891
1,500,000        0.7018    0.9728    0.906
3,000,000        0.6510    0.9704    0.906
```

The violation is bounded in a band `0.65 - 0.82` and does not trend toward either
`0` (a witness) or `0.5` (the symmetric manifold). The `0.5725` reported at
`T = 600` was a snapshot during chatter, not a trend. **Defect owned:** the run used
the deterministic shipped initial vector, so the three "seeds" are one trajectory.
The stationarity claim is within-trajectory over 3M steps, which is what it needs
to be, but it is not three independent runs.

### 5.3 Level and bound

**Level: L5.** Six configurations, 15 seeds each at `T = 600`; one trajectory to
`T = 6000`; one Jacobian at one state. Not a theorem.

**Bound:** the reachability statement is bounded by the horizon; the
attracting statement is not, because the Jacobian is a local computation at the
witness and does not depend on any trajectory. `fix2` at a much longer horizon is the one cell worth
extending.

## 5a. Characterisation of the chattering state

The `max|dv|` trace shows the flow never settles (Section 3). To characterise what it does
instead, we logged the **discrete assignment** `sign(v)` over 200,000 steps after warmup.
If the assignment were fixed, the chatter would be jitter inside one corner; if it moved
freely, the flow would be exploring.

| arm | free coordinates | sign flips / 200,000 steps | rate per coordinate per step |
|---|---|---|---|
| baseline | 45 -> 26 | 6,648 | 2.6e-4 |
| `fix2` softmin | 14 -> 12 | 995 | 3.9e-5 |

Each coordinate changes sign roughly once every 3,800 steps in the baseline, and every
25,000 steps under `fix2`. So the state is **not a fixed corner and not a clean limit
cycle**: it performs a slow walk over corner configurations while the violation fluctuates
in a band around `0.83`.

Two earlier diagnostics in this line were invalid and are recorded as such:

```text
Poincare section at maxviol = 0.75    zero crossings; the band is 0.765 - 0.853,
                                      so the level was chosen outside the range
largest Lyapunov exponent             measured -75.7 per unit time, but the twin
                                      trajectories collapse at the clamp, so the
                                      estimate is dominated by boundary projection
                                      and carries no information about the interior
```

Neither is reported as a result. The assignment-flip rate is the diagnostic that survives,
and it says the dynamics is a slow boundary walk rather than a stationary point.

## 6. Why this one is different from every previous negative

Every earlier failure in this record was a confound:

```text
inert 3-CNF padding        192-variable cells were 64 real variables
trap basin                 eps <= 1e-4 fails, eps = 1e-3 solves
UNSAT counted as failure   7/7 timeouts were unsatisfiable instances
truncation                 small-h cells stopped at T = 240
nested seeds               12 "independent" draws were 4
unmodelled coupling         hub count varied per run
```

This one is not. Three specific design defects were removed one at a time, and the
failure persisted through every combination. The survivor is a statement about the
flow itself.

## 7. The constructive edge

E2a already established, on the same instance:

```text
thrml block Gibbs on the Ising energy    T = 0.50  ->  20/20, median 663 sweeps
clause flow, six ablation cells                    ->   0/90
```

Same constraint graph. Same two ground states. Opposite results. So the clause
violation vector field is the wrong dynamics for this class, and the pairwise Ising
formulation is the right one. That is a design conclusion, not a mystery.

It also rules out the last physical hope for the Phenom: a real oscillator network
was proposed as the no-clamp test, and the ablation says there is nothing for a
no-clamp system to fix.

## 8. Update 2026-11-30: the surviving attribution is the update rule

This file concluded that the three design defects were eliminated and left the mechanism
open. Two further experiments closed it, and the answer is neither the clamp, the `min`,
nor the energy.

**A and A2 (energy ablation).** Under a matched single-site Metropolis sampler, the clause
violation energy and a pairwise energy with the same minima are indistinguishable:

```text
A   Gaussian proposals     clause 3/200, 9/200, 5/200     pair 7/200, 14/200, 8/200
                           Fisher p = 0.34, 0.39, 0.57    both fail
A2  sign-flip proposals    clause 164/200, 157/200, 167/200
                           pair   158/200, 160/200, 147/200
                           Fisher p = 0.53, 0.81, 0.020   both succeed
sampler effect, same energy, A versus A2
                           p = 3.9e-71, 8.5e-58, 1.5e-70
```

The energy shows nothing; the update rule shows everything. The claim that the obstruction
is the energy function is withdrawn, and with it the interpretation of the block-Gibbs
result: block Gibbs succeeds because a block update is a coordinated move, not because the
pairwise energy is better shaped.

**B (coupling replication).** The structural result replicated at two new cells:

```text
n=128 L=96   k=1 20/20 vs k=48 5/20    Fisher p < 0.0001
n=256 L=160  k=1 20/20 vs k=48 1/20    Fisher p < 0.0001
```

Full detail in `ABLATION_A_RESULT.md` and `RESULTS_BCD.md`.

## 9. Reproduction

```text
ablation_flow.py -- validate() asserts 0.0 deviation from vector_flow.step
ablation_results.json       baseline, fix1, fix2, fix3
ablation_combined.json      fix1+2, fix1+2+3
```

Cells were run as two batches because the first timed out after four of six; both
batches used identical conditions, seeds, and horizon.
