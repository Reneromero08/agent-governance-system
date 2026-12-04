# An update rule, not an energy, is the obstruction in a continuous relaxation for 2-XOR

**Deliverable 2 of 3. Negative-result paper.**
Date: 2026-11-30. Status: draft for submission.

---

## Abstract

Continuous relaxations of Boolean satisfaction replace the assignment with real variables
and integrate a gradient-like field. Their generic failure mode is well known: the
relaxation introduces stationary points that are not witnesses. We report a controlled
study of that failure on a deliberately trivial instance -- a 128-variable 2-XOR cycle with
exactly two solutions, decidable by one Gaussian elimination pass.

Three plausible design defects are eliminated one at a time and in combination, in a
pre-registered five-cell ablation: a hard clamp on the variable box, a non-smooth `min` in
the violation, and an initial condition sitting on the acceptance threshold. All six
configurations, 90 runs, fail to reach a witness within `T = 600`. Widening the clamp
removes boundary saturation entirely (`0.797 -> 0.000` pinned) and the failure persists.

We then show the witness is a **saddle**, not an attractor: at the witness the raw vector
field is non-zero (`|dv| = 1.0` on all 128 coordinates) and the voltage Jacobian has 43
eigenvalues with positive real part. The witness appears stationary only because the clamp
zeroes the outward derivative at the boundary.

Finally we test whether the obstruction is the energy function. Under a matched single-site
Metropolis sampler, two energies with the same minima -- the clause violation and a pairwise
term -- are indistinguishable: both fail with Gaussian proposals (`p = 0.34, 0.39, 0.57`) and
both succeed with sign-flip proposals (`0.74 - 0.84`). The sampler effect between those two
proposal distributions is `p ~ 1e-70`; the energy shows nothing. **The obstruction is the
update rule.**

The coupling structure matters: at fixed size, rank, edge count and solution count, a
two-solution instance solved `20/20` when the soft part attached at one rigid node and
`1/20` when it attached at 48, replicated at two sizes (`p < 1e-4`).

---

## 1. Introduction

### 1.1 The family

A continuous relaxation of a CNF replaces the Boolean assignment `x in {0,1}^n` with
`v in [-1,1]^n`, maps each clause to a continuous violation, and integrates a descent-like
field [1]. The family includes penalty and Lagrangian methods, Hopfield-style networks with
soft clauses [2], and phase-based selectors. Its known failure is spurious minima: configurations
that minimise the relaxation without satisfying the formula.

### 1.2 Why a trivial instance

The instance studied is a cycle of 2-XOR constraints:

```text
n = 128, edges (i, i+1 mod n), clauses x_i XOR x_{i+1} = 0
128 edges, GF(2) rank 127, exactly 2 solutions, 2-core = 128
```

It is decidable by one Gaussian elimination pass and by unit propagation along the cycle.
It is not a hard instance and no hardness claim is made; hardness in this family is a
separate matter, and finding Ising ground states is NP-hard in general [3]. It is used
because every measured quantity is attributable: there are exactly two correct answers, the graph is homogeneous of
degree two, and any failure is a failure of the dynamics rather than of the problem.

---

## 2. Definitions

**Violation.** For clause `j` with literal defects `d_k = 1 - sign_k v_{i_k}`:

```text
violation_j(v) = 0.5 * min_k d_k
```

so `violation_j = 0` iff some literal is satisfied, and `violation_j = 0.5` at `v = 0` for
every clause.

**Acceptance.** The threshold assignment `v > 0` satisfies the formula.

**Witness.** A state whose threshold assignment satisfies. At a witness the violation is
`0.5 * min(0, 2) = 0` for every clause, and the energies used below are exactly zero.

**Flow.** A vector field on `(v, s, l)` where `s` and `l` are per-clause memories, with

```text
dv_i  = sum_j [ l_j s_j * 0.5 * sign * min(other defects)
              + (1 + zeta l_j)(1 - s_j) * 0.5 * (sign - v_i) * [i is argmin] ]
ds_j  = beta (s_j + eps)(violation_j - gamma)
dl_j  = alpha (violation_j - delta)
```

integrated with projected Euler and clipped to the box.

---

## 3. Artifacts removed before the dynamics was measured

Six confounds were found and removed; they are documented in the companion methods paper.
The two that bear on the present results:

**Inert padding.** A previous family encoded each 2-literal XOR clause as two exact
3-clauses using a free auxiliary, tripling the reported variable count. Brute force at
`n = 3..6` gives exactly `2^(2n+1)` solutions. All cells here use the 2-literal form with
`n` variables.

**Unmodelled coupling.** The construction attached each soft node to a random earlier node,
so the number of distinct rigid nodes receiving soft edges varied per run. That number is
the controlling variable (Section 8).

---

## 4. Adaptive refusal: the flow saturates and walks

At `h = 0.002`, over 200,000 steps:

```text
step      max|dv|   frac |v| > 0.99   max violation
     0     0.0268                 0.000        0.5045
 20000     2.8175                 0.836        0.8350
 60000     4.6282                 0.852        0.8489
100000     0.8539                 0.914        0.8249
160000     2.0781                 0.922        0.7623
200000     4.8261                 0.922        0.7416
```

`max|dv|` never approaches zero; it oscillates in `[0.85, 4.83]`. The fraction of
coordinates pinned at a bound rises to `0.92`. So the flow neither converges nor diverges
freely: it saturates its box and moves within it.

**The discrete assignment moves slowly.** Logging `sign(v)`:

```text
baseline      45 -> 26 free coordinates, 6,648 sign flips per 200,000 steps
              = 2.6e-4 per coordinate per step, one flip per ~3,800 steps
fix2 softmin  14 -> 12 free coordinates, 995 sign flips, one per ~25,000 steps
```

The state is therefore **not a fixed corner** and **not a clean limit cycle**: it performs a
slow walk over corner configurations while the violation fluctuates in a band.

Two diagnostics attempted here were invalid and are not reported as results: a Poincare
section at `maxviol = 0.75` returned zero crossings because the band is
`[0.765, 0.853]`; and a twin-trajectory Lyapunov estimate returned a large negative value
because the twin collapses at the clamp, so it measured boundary projection rather than the
interior.

---

## 5. Three design defects, eliminated

Pre-registered five-cell ablation. State space and update rule held fixed; one feature
varied per cell. `T = 600`, `h = 0.002`, 15 seeds.

| cell | solved | p | 95% CI | final violation | pinned |
|---|---|---|---|---|---|
| baseline | 0/15 | 0.00 | [0.00, 0.20] | 0.8453 | 0.797 |
| clamp widened to `[-4,4]` | 0/15 | 0.00 | [0.00, 0.20] | 0.8549 | **0.000** |
| `min` smoothed (log-sum-exp) | 0/15 | 0.00 | [0.00, 0.20] | **0.5725** | 0.906 |
| init scaled 10x | 0/15 | 0.00 | [0.00, 0.20] | 0.8280 | 0.719 |
| 1 + 2 | 0/15 | 0.00 | [0.00, 0.20] | 0.6606 | 0.000 |
| 1 + 2 + 3 | 0/15 | 0.00 | [0.00, 0.20] | 0.8238 | 0.000 |

**Widening the clamp removes saturation entirely -- pinned fraction `0.797 -> 0.000` -- and
the flow still fails, with marginally worse violation.** The boundary is not the cause. That
hypothesis is withdrawn.

Softening the `min` improves the violation to `0.5725`, within `0.07` of the `0.5`
acceptance threshold, and still does not cross. No combination succeeds.

The horizon was extended to `T = 2000` with 15 independent random initial conditions:

```text
solved            0/15
final violation   mean 0.8008, sd 0.0276, range [0.7133, 0.8193]
change from T=0   positive for all 15 seeds, +0.209 to +0.314
```

The violation **rises** to a plateau at `0.80`; there is no descent toward the threshold.

---

## 6. The witness is a saddle, not an attractor

An earlier reading held that the witness must be a fixed point: at a witness the rigidity
term vanishes because `sign - v = 0`. That is wrong at the first step. For an XOR clause the
two literals are complementary, so at `v = +1` the clause `(x_a OR not x_b)` has defect `0`
on `x_a` and defect `2` on `not x_b`, because `1 - (-1)(+1) = 2`. Hence `min = 0` but
`min(other) = 2`, and the gradient term is `0.5 * (+1) * 2 = 1.0`.

Measured at `v = all +1`, unit memories:

```text
raw |dv|                1.000000 on all 128 coordinates
projected at box = 1    0.000000    <- the clip zeroes the outward derivative
projected at box = 4    1.000000    <- interior; the state moves outward

voltage Jacobian (finite difference, eps = 1e-7), 128 eigenvalues
  Re > +1e-6    43      max +1.000
  Re < -1e-6    85      min -3.000
  |Re| <= 1e-6   0
```

**The witness is a saddle with 43 unstable directions.** It is stationary in the shipped
system only because `clip(-1,1)` zeroes the outward derivative at the boundary. The clamp
manufactures the fixed point.

Scope: the Jacobian is the voltage block at fixed memory; memory variables decay
independently and do not push `v` off the witness.

Consequence for the failure: it is not that the witness is non-attracting (it is, but in a
degenerate way at the corner), and not that there is no gradient toward it. It is that the
dynamics has no mechanism to cross the box interior from the initial condition.

---

## 7. The energy ablation

### 7.1 Design

The natural control is to vary the energy while holding everything else fixed. The earlier
contrast -- block Gibbs on a pairwise Ising energy versus gradient descent on the clause
violation -- confounded three things: the state space (discrete spins versus continuous
voltages), the landscape, and the update rule.

Design: one sampler, two energies. The sampler is systematic-scan single-site Metropolis
with common random numbers [4].

```text
state space    v in [-1,1]^128 continuous, both arms
sampler        systematic-scan single-site Metropolis, common random numbers
energy 1       E_clause(v) = sum_j 0.5 min_k (1 - sign_jk v_ijk)
energy 2       E_pair(v)   = sum_edges (1 - v_i v_j)/2
chains         200, 5000 sweeps, T in {0.05, 0.1, 0.2, 0.4}
```

Both energies are minimised exactly at the two witnesses and nowhere else, verified by
brute force at `n = 8`: 2 of 256 corners accepted, energy exactly `0` at both.

### 7.2 A: Gaussian proposals, both arms fail

| energy | T | reached | p | 95% CI |
|---|---:|---|---:|---|
| clause | 0.05 | 3/200 | 0.015 | [0.00, 0.03] |
| clause | 0.10 | 9/200 | 0.045 | [0.02, 0.07] |
| clause | 0.20 | 5/200 | 0.025 | [0.00, 0.05] |
| clause | 0.40 | 0/200 | 0.000 | [0.00, 0.00] |
| pair | 0.05 | 7/200 | 0.035 | [0.01, 0.06] |
| pair | 0.10 | 14/200 | 0.070 | [0.03, 0.11] |
| pair | 0.20 | 8/200 | 0.040 | [0.01, 0.07] |
| pair | 0.40 | 0/200 | 0.000 | [0.00, 0.00] |

Fisher, clause versus pair: `0.34`, `0.39`, `0.57`. No difference.

**Pre-registered decision: both fail -> the sampler is the binding constraint; the energy
claim is withdrawn.** Applied.

The cause is visible in the harness: a Gaussian proposal of size `0.3` on `[-1,1]` cannot
change the sign of a coordinate whose magnitude exceeds `0.3`. Sign changes therefore
require a multi-step random walk, forbidden by the energetic cost at these temperatures.

### 7.3 A2: sign-flip proposals, both arms succeed

Registered separately rather than amending A.

| energy | T | reached | p | 95% CI | accept rate |
|---|---:|---|---:|---|---:|
| clause | 0.05 | 164/200 | 0.820 | [0.77, 0.87] | 0.278 |
| clause | 0.10 | 157/200 | 0.785 | [0.73, 0.84] | 0.297 |
| clause | 0.20 | 167/200 | 0.835 | [0.78, 0.89] | 0.346 |
| clause | 0.40 | 0/200 | 0.000 | [0.00, 0.00] | 0.547 |
| pair | 0.05 | 158/200 | 0.790 | [0.73, 0.85] | 0.279 |
| pair | 0.10 | 160/200 | 0.800 | [0.74, 0.86] | 0.298 |
| pair | 0.20 | 147/200 | 0.735 | [0.67, 0.80] | 0.362 |
| pair | 0.40 | 0/200 | 0.000 | [0.00, 0.00] | 0.608 |

Fisher, clause versus pair: `0.53`, `0.81`, `0.020` with **clause ahead**. The single
nominal difference goes opposite to the prediction that the pairwise energy should be
better, so it is not evidence for the energy hypothesis.

**Pre-registered decision: both succeed, rates comparable -> the sampler was the
constraint; the energy is not the variable.** Applied.

### 7.4 The two effects, sized

```text
energy effect, A       clause vs pair   p = 0.34, 0.39, 0.57
energy effect, A2      clause vs pair   p = 0.53, 0.81, 0.020 (opposite direction)
sampler effect         A vs A2, same energy
                       T=0.05   3/200 -> 164/200   Fisher p = 3.9e-71
                       T=0.10   9/200 -> 157/200   Fisher p = 8.5e-58
                       T=0.20   5/200 -> 167/200   Fisher p = 1.5e-70
```

The update rule dominates; the energy shows nothing.

### 7.5 What this says about the Ising contrast

Block Gibbs on the pairwise Ising energy solves the same instance `20/20` at `T = 0.5` with
median `663` sweeps and `p90 2042`. That was previously attributed to the energy. It is
attributed here to the **block update**, which flips a coordinated set of coordinates at
once. A single-site sampler with sign-flip proposals reaches `0.74 - 0.84` on the clause
energy too. The contrast with the Gibbs sampler [5], with simulated annealing [6], and with
Ising machines [7] is therefore not primarily a contrast between energies.

---

## 8. Coupling structure

At fixed `n = 128`, `L = 80`, 128 edges, rank 127, exactly two solutions, varying only the
number `k` of distinct rigid nodes receiving soft edges:

| k | 1 | 2 | 4 | 8 | 16 | 32 | 48 |
|---|---|---|---|---|---|---|---|
| p | 1.00 | 0.80 | 1.00 | 0.80 | 0.40 | 0.20 | 0.20 |

With `k = 0` (the bare cycle) `p = 0.00`. Fisher, `k=1` versus `k=48`: `p = 0.0007`.

**Replicated** at two additional cells, `k` the only controlled variable, 20 seeds, every
cell with edges `= n`, rank `= n-1`, exactly 2 solutions:

| n | L | core | p(k=1) | p(k=48) | Fisher |
|---:|---:|---:|---|---:|---|
| 128 | 96 | 96 | 20/20 | 5/20 | **p < 0.0001** |
| 256 | 160 | 160 | 20/20 | 1/20 | **p < 0.0001** |

A concentrated soft part helps; a distributed one does not; no soft part also does not. The
mechanism is not established by this section; Section 9b tests two candidates and finds that
defect heterogeneity suffices.

---

## 9. Controls

### 9.1 Hidden-bit leak test

A two-solution instance cannot encode a preference between its solutions in any fold-even
way, so designating one as "correct" by a hidden bit cannot be leaked. The test confirms the
implementation does not leak it.

```text
instance                n=128, L=80, k=1 (solving known to succeed here)
chains reaching witness 184/200
at acceptance           all-True 184, all-False 0, mixed 0
P(found == b-designated) 94/184 = 0.511   95% CI [0.439, 0.582]
```

The interval contains `1/2`. The test is a null by construction; its only power is to catch
an implementation leak, and none occurred.

### 9.2 Horizon

Section 5, `T = 2000`, 15 random initial conditions: `0/15`, violation rising to `0.80`.

---

## 9a. Arity: the result generalizes in direction, not in magnitude

The 2-body results above rest on one arity. Repeated on 3-body XOR
(`RESULTS_3BODY.md`, pre-registered `d5c16fb78`), the construction is
`n = 126`, cyclic `x_i ^ x_{i+1} ^ x_{i+2} = 0` plus one rank-lifting constraint:
127 constraints, GF(2) rank 125, exactly 2 solutions, matching the 2-body baseline's
structure. Both energies were verified at `n = 6` over all 64 corners to be exactly zero
at the two satisfying corners and at least `1.000` elsewhere.

### Energy ablation at 3-body

| arm | energy | T=0.05 | T=0.10 | T=0.20 | T=0.40 |
|---|---|---:|---:|---:|---:|
| G, Gaussian | clause | 0/200 | 0/200 | 0/200 | 0/200 |
| G, Gaussian | triple | 0/200 | 0/200 | 1/200 | 0/200 |
| S, sign-flip | clause | 0/200 | 0/200 | **19/200** | 0/200 |
| S, sign-flip | triple | 0/200 | 0/200 | **23/200** | 0/200 |

At the only working temperature `T = 0.2`:

```text
proposal effect   clause  0/200 -> 19/200   Fisher p = 2.4e-06
                  triple  1/200 -> 23/200   Fisher p = 1.6e-06
energy effect     arm G   0/200 vs  1/200   Fisher p = 1.00
                  arm S  19/200 vs 23/200   Fisher p = 0.63
```

**The update rule is the variable at 3-body too, at `p ~ 2e-6`, and the energy again shows
nothing.** The falsifier -- no proposal effect at all -- did not fire.

**The magnitude does not transfer at the 5,000-sweep budget.** The sign-flip proposal
recovers `0.095` (clause) and `0.115` (triple) against `0.785 - 0.835` and `0.735 - 0.800`
at 2-body: about one eighth. The horizon control in Section 9b shows this is a mixing-time
difference, not a cap on what the update rule can supply. The pre-registered
decision split had no case for "large and significant but far from reliable", so this is
recorded as a deviation rather than rounded to a horn.

### Coupling structure at 3-body

`n = 126`, core `L = 78`, 48 soft nodes attached at `k` distinct core nodes, arm S,
`T = 0.2`, 1000 trials per arm:

| k | p | 95% CI |
|---:|---:|---|
| 1 | 0.266 | [0.239, 0.293] |
| 48 | 0.121 | [0.101, 0.141] |

Fisher `p = 1.9e-16`. **The coupling effect transfers to a second arity.** Magnitudes are
lower than 2-body at both points but the ordering and significance are the same.

### Revised claim

```text
the obstruction is the update rule, not the energy   holds at 2-body and 3-body,
                                                     p ~ 2e-6, falsifier not fired
its 5,000-sweep leverage falls with arity            about 8x from 2-body to 3-body
                                                     at that budget; at 40,000 sweeps
                                                     the 3-body rate is 0.620
coupling structure matters                           holds at both arities
```

## 9b. The mechanism, and how far the effect reaches

### The mechanism is defect heterogeneity, not edge structure

Section 8 measured that concentrated coupling helps and distributed coupling does not, and
left the mechanism open. Experiment E1 (`RESULTS_BATCH4.md`, pre-registered before running)
separates the two candidates: a hub could act through **defect heterogeneity** -- a
persistent outlier in the defect field giving the argmin a target -- or through the **extra
edges** themselves.

A local field creates heterogeneity with no added edge. On the *unmodified* bare cycle,
clamping one coordinate:

| arm | solved | p | final max-violation |
|---|---|---|---|
| no field | 0/20 | 0.00 | 0.7960 |
| `v_0` pinned to `+1.0` | **20/20** | **1.00** | 0.4938 |
| `v_0` pinned to `+0.5` | **20/20** | **1.00** | 0.4940 |

Fisher `p < 1e-4` against the control for both pins; the two pins are indistinguishable
(`p = 1.00`). **One clamped coordinate, no new edges, turns `0/20` into `20/20`** and drives
the final violation from `0.796` to just under the acceptance threshold.

So heterogeneity is **sufficient**. The field's magnitude does not matter, which is what a
defect-outlier mechanism predicts and what a tuned-resonance mechanism would not.

Scope: this establishes sufficiency, not necessity. The hub may also contribute through its
edges; E1 does not exclude that.

### The effect is not dynamics-specific

Experiment B used the gradient flow; the 3-body result used a sampler, so the cross-arity
comparison was confounded by the dynamics. E2 reruns the 2-body family under the sampler
(`n=128`, core `L=80`, 50 chains x 20 seeds, `T=0.2`):

```text
k=1   974/1000 = 0.974  [0.964, 0.984]
k=48  573/1000 = 0.573  [0.542, 0.604]
Fisher p = 2.1e-117
```

The effect holds under both dynamics. The confound is removed.

### Both arity and size reduce it

E3 extends the arity ladder to 4-body at `n=128` (cyclic 4-XOR plus two rank-lifting
constraints; 130 constraints, rank 127, 2 solutions):

```text
arity   clause energy     quad/triple energy    step ratio
2-body  0.820             0.790                 --
3-body  0.095             0.115                 8.6x / 6.9x
4-body  0.010             0.015                 9.5x / 7.7x
```

Fisher: 2-body vs 3-body `p = 9.7e-53`; 3-body vs 4-body `p = 1.5e-04` and `5.3e-05`.

**Those are 5,000-sweep rates, and a horizon control changes the reading.** E5 reran the
3-body instance with first-hit times recorded:

```text
sweeps          5,000   10,000   20,000   40,000   median first hit
n=126 3-body    0.090    0.175    0.375    0.620    16,378
n=252 3-body    0.005    0.015    0.050    0.155    25,806
```

At `n=126` the corrected run reproduces the old `0.095` within noise (`0.090`), so the
reconstruction is right. At `n=252` it reproduces `0.005` against the old `0.010`. The old
size ratio was 19x; at a matched 40,000-sweep horizon it is about 4x. **The old rates were
truncation, not capability.**

E6 ran the 4-body point: `0.010` at 5,000, `0.015` at 10,000, `0.025` at 20,000, `0.055`
at 30,000, `0.095` at 37,500 (partial; the 40,000 run hit the wall-clock limit). The 4-body
is horizon-limited too. The arity ratio is 9.5x at 5,000, 15x at 20,000 and about 6.5x at a
matched ~40,000 horizon: the gap is real, but it is not a fixed 8x law. The size ratio
falls from 19x to about 4x.

The horizon control does not rescue the Gaussian arm. E7 reran it at 40,000 sweeps:
`0.000` at 5,000, `0.005` at 20,000, `0.010` at 40,000, against `0.620` for sign flips.
E8 reran it at 4-body, 20,000 sweeps: `0/200` against `0.025` for sign flips. **The
update-rule effect is qualitative at both arities and is arity-independent at this budget;
the arity/size decay is not.**

A direct move-repair attempt at 4-body does not close the gap. Block flips of 2, 4 and 8
sites and a registered defect-guided flip are `0/400` at 20,000 sweeps; parallel tempering
is `3/400`. None reaches 0.05, against the sign-flip baseline `12/400` (Fisher
`p = 4.5e-4` for block/defect, `p = 0.034` for PT). The proposal's local shape is the
variable; coordination in general is not. **The 4-body landscape binds the tested moves.**

The correct statement about the decay is mixing time, not a law. **The sign-flip sampler
solves the 3-body instances given time, and arity and size lengthen the time required.**
The "8x per arity step" and "10x per doubling" readings are withdrawn as fixed-budget
artefacts; the "small-instance phenomenon" reading is withdrawn with them.

## 10. Discussion

The result is a change of target. The obstruction was attributed to the energy landscape,
which suggested replacing the objective. It is attributable to the update rule, which
suggests replacing the move.

This is a better place to be, for three reasons.

**It is testable in isolation.** An update rule can be varied at fixed energy, as here. An
energy cannot be varied at fixed update rule without also changing the state space, which is
why the original contrast was uninterpretable.

**It explains the earlier positive result without a new hypothesis.** Block Gibbs succeeds
because a block update is a coordinated move. No claim about landscape shape is needed.

**It is a defect, not a property of the problem.** The instance is trivial; the energy has
its minimum exactly at the two witnesses; the gradient points toward them from a
neighbourhood. What is missing is a move that crosses the interior.

The result does **not** say the flow can be repaired by adding sign flips to a gradient
flow: an ODE has no proposal distribution and no accept step. What it says is that the
capability is present in the energy and absent in the dynamics, and the missing ingredient
is a move type rather than an objective.

---

### The solver baseline

These instances are not hard. On the same CNF family a commodity CDCL solver
(kissat 4.0.4) returns a witness in `0.09 ms` at 152 variables and `0.13 ms` at 192;
a 3,072-variable parity instance takes `1.06 ms`. The flow in this paper fails on the
128-variable cycle after 300,000 steps, and the best sampler configuration reaches `0.97`
after 5,000 sweeps over 50 chains.

Nothing here is a head-to-head speed comparison: kissat is global search with clause
learning, and the objects under study are local dynamics. The baseline is included for one
purpose, which is to fix the units of the claim.

**The flow is therefore orders of magnitude slower than a commodity solver on the same
instances.** A solver reaching a witness in `0.09 ms` against a flow that fails after
300,000 steps is not a comparison of two methods; it is a statement that the flow is not a
solver for this family at all. **The obstruction studied here is a property of the dynamics
on instances that a classical solver disposes of in a tenth of a millisecond.** It is not
evidence about difficulty, and the paper should never be read as though the flow's failure
implies anything about the hardness of 2-XOR.

## 11. Limitations

```text
1  Three arities, one family each, at two sizes, with a horizon control at 3-body and a
   20,000-sweep point at 4-body. Above 4-body is not tested. The 5,000-sweep rates are not
   a capability boundary: at 40,000 sweeps 3-body reaches 0.620 at n=126 and 0.155 at
   n=252, and the size ratio falls from 19x to about 4x. The 4-body rate is 0.025 at
   20,000 and still rising. The claim is about mixing time, not a decay law.
2  one size for the dynamics (n=128); the coupling replication uses n=128 and n=256.
3  the boundary-walk characterisation is one trajectory per arm; the sign-flip counts are
   within-trajectory statistics, not replicated across seeds.
4  the coupling-point mechanism is not explained, only measured and replicated.
5  no scaling claim. No exponent is fitted anywhere in this paper.
```

---

## Appendix A: reproduction

```text
flow, ablation, Jacobian     ABLATION_RESULT.md, ablation_flow.py,
                             ABLATION_A_RESULT.md
energy ablation A, A2        E_A_energy_ablation.py, E_A2_signflip.py,
                             E_A_energy_ablation.json, E_A2_signflip.json
coupling replication B       E_B_coupling_replication.py, E_B_coupling_replication.json
horizon C                    E_C_horizon.py, E_C_horizon.json
leak test D                  E_D_hidden_bit.py, E_D_hidden_bit.json
Ising reference              E2_stochastic.py
```

## Appendix B: claim ledger for this paper

| claim | level | basis |
|---|---|---|
| flow saturates and walks | L5 | one trajectory per arm, 200k steps |
| clamp is not the cause | L5 | 6 cells, 90 runs, pre-registered |
| `min` kink is not the cause | L5 | same |
| init is not the cause | L5 | same |
| witness is a saddle | L5 | Jacobian at one state, 43 positive eigenvalues |
| energy is not the variable | L5 | matched sampler, 8 cells, 1,600 chains, 2 arities |
| update rule is the variable | L5 | sampler effect `p ~ 1e-70` at 2-body, `p ~ 2e-6` at 3-body |
| coupling structure matters | L5 | 2-body: 3 cells, `p < 1e-4`. 3-body: `p = 1.9e-16` |
| the effect weakens with arity | L5 | 0.80 at 2-body falls to 0.10 at 3-body |
| **the mechanism is defect heterogeneity** | **L5** | E1: one clamped coordinate, no added edge, `0/20` to `20/20`, Fisher `p < 1e-4`; pin magnitude irrelevant (`p = 1.00`). Tests sufficiency only |
| **the effect is not dynamics-specific** | **L5** | E2: under the sampler, `k=1` 0.974 vs `k=48` 0.573, Fisher `p = 2.1e-117` |
| **the 5,000-sweep rate falls with arity** | **L5** | E3: 0.820, 0.095, 0.010 at 2/3/4 body |
| **the 5,000-sweep rate falls with size** | **L5** | E4: `n=126` 0.095 vs `n=252` 0.010 |
| **both 3-body falls are horizon effects** | **L5** | E5: `n=126` 0.090 at 5k to 0.620 at 40k; `n=252` 0.005 to 0.155 |
| **the 4-body is horizon-limited too** | **L5** | E6: 0.010, 0.015, 0.025, 0.055, 0.095 at 5k/10k/20k/30k/37.5k (partial) |
| **the arity gap is 6-15x, not a fixed law** | **L5** | 9.5x at 5k, 15x at 20k, ~6.5x at ~40k |
| "8x per arity" as a law and "10x per doubling" | **withdrawn** | the arity ratio is 6-15x; the size ratio falls from 19x to ~4x |
| **coordination does not close the 4-body gap** | **L5** | E9: block2/4/8 and defect `0/400`, PT `3/400` at 20,000; none reaches 0.05 against sign-flip `12/400` |
| the advantage is a small-instance effect | **withdrawn** | the 3-body rate rises to 0.620 at 40,000 sweeps |
| no leak | L4 | null by construction |
| mechanism of coupling | open | not established |
| any scaling law | not claimed | no exponent fitted |

## References

1. Gu, Jun. Global optimization for satisfiability (SAT) problem. *IEEE Transactions on Knowledge and Data Engineering* **6** 361-381. (1994). doi:10.1109/69.334864
2. Hopfield, J J. Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences* **79** 2554-2558. (1982). doi:10.1073/pnas.79.8.2554
3. Barahona, F. On the computational complexity of Ising spin glass models. *Journal of Physics A: Mathematical and General* **15** 3241-3253. (1982). doi:10.1088/0305-4470/15/10/028
4. Metropolis, Nicholas, Rosenbluth, Arianna W., Rosenbluth, Marshall N., et al. Equation of State Calculations by Fast Computing Machines. *The Journal of Chemical Physics* **21** 1087-1092. (1953). doi:10.1063/1.1699114
5. Geman, Stuart, Geman, Donald. Stochastic Relaxation, Gibbs Distributions, and the Bayesian Restoration of Images. *IEEE Transactions on Pattern Analysis and Machine Intelligence* **PAMI-6** 721-741. (1984). doi:10.1109/tpami.1984.4767596
6. Kirkpatrick, S., Gelatt, C. D., Vecchi, M. P. Optimization by Simulated Annealing. *Science* **220** 671-680. (1983). doi:10.1126/science.220.4598.671
7. Mohseni, Naeimeh, McMahon, Peter L., Byrnes, Tim. Ising machines as hardware solvers of combinatorial optimization problems. *Nature Reviews Physics* **4** 363-379. (2022). doi:10.1038/s42254-022-00440-8

Every entry was verified against Crossref by `verify_references.py`. Across the three
documents 20 of 22 candidates were accepted, and the two rejections are the AAAI
proceedings papers on GSAT and WalkSAT,
which Crossref does not index. Neither is cited and no sentence in this paper depends on
them; stochastic local search is not part of this argument. Continuous relaxation for
satisfiability is cited to [1], a Lagrangian global-optimisation method for SAT. Years,
venues, volumes and pages are taken from the Crossref record.
