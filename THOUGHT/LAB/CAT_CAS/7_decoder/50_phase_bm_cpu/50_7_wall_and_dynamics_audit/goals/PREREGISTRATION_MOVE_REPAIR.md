# Pre-registration: move repair at 4-body

Registered before any chain runs. This file is the contract; deviations are recorded in
the results report, not silently folded in.

## Question

Can a better move reach `0.095` at 4-body, `n=128`, by `10,000` sweeps, where sign flips
need `37,500`? If no tested move does, the 4-body landscape binds and the "move type"
claim is arity-limited.

## Instance

E3 4-body construction: cyclic 4-XOR `{i,i+1,i+2,i+3}` plus rank-lifting `(0,1,2,4)` and
`(0,1,2,5)`. 130 constraints, GF(2) rank 127, exactly 2 solutions.

## Fixed variables

```text
chains            400 per arm
energy            clause
temperature       0.2 for single-temperature arms
seed              20261201
sweeps            20,000
checkpoints       every 2,500, first-hit times recorded
common random     same seed and initial condition across arms where the move permits
```

## Arms

```text
1  sign-flip baseline: E6's arm S, 400 chains. Must reproduce the E6 200-chain curve
   (0.010, 0.015, 0.025 at 5k, 10k, 20k) within its confidence interval before the
   other arms are read.

2  block flip, b in {2, 4, 8}: systematic scan over n/b contiguous blocks per sweep;
   flip all b signs; Metropolis on the union of constraints touching the block.
   Symmetric proposal. Free parameter: b.

3  defect-guided greedy: each sweep, compute the per-site defect for every chain,
   flip the three-site neighbourhood of each chain's maximum-defect site, accept
   unconditionally, with a 10 percent random single-site perturbation. The
   state-dependent selection makes this a heuristic, not a reversible sampler.
   Free parameter: the perturbation rate.

4  parallel tempering: 100 chains at each of T in {0.1, 0.2, 0.4, 0.8} (400
   trajectories), sign-flip sweeps, swap attempts every 100 sweeps with the standard
   Metropolis swap. Free parameters: the temperature ladder and the swap interval.
```

## Effect, power, falsifier

```text
baseline          0.025 at 20,000 sweeps (E6, 200 chains)
target            0.075 at 20,000, or 0.095 by 10,000
effect            3x at 20,000
n                 400 chains per arm
power             Fisher p < 0.01 for 0.025 against 0.075 at 400 chains
falsifier         no move reaches 0.05 at 20,000 (2x baseline)
```

## Decision rule

```text
a move reaches 0.095 by 10,000, or 0.075 by 20,000
    -> the kinetic obstruction is movable at 4-body; the move type is actionable.

no move reaches 0.05 by 20,000
    -> the 4-body landscape binds; the "move type" claim is arity-limited.
    -> that is the result, not a failure.

a move only works at a different temperature
    -> report the temperature as a free parameter, not as a headline win.
```

## Deviations clause

If an arm is too slow, shorten the horizon and record the achieved horizon. Never reduce
the chain count silently. If the baseline does not reproduce the E6 curve, stop and
investigate before reading the other arms.

## Secondary thread

Case 3 of the preparation hinge: is the hidden-orientation preparation problem equivalent
to DCP, strictly weaker, or strictly stronger? Time-boxed; a sharper question with a
precise stopping point is an acceptable outcome. It must not block the repair goal.
