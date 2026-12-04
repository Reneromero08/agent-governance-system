# Goal v2

Seated 2026-11-30. Supersedes `GOAL.md`, which was met.

## Goal

Generalize the negative result of `DELIVERABLE_2_NEGATIVE.md` from 2-body XOR to 3-body
XOR, or bound it honestly. The paper's central claim -- that an update rule rather than an
energy is the obstruction -- currently rests on one arity, and its own Limitations section
says so. Close that gap.

## Established baseline (2-body)

```text
n=128 cycle, 128 edges, rank 127, exactly 2 solutions
three design defects eliminated, 90/90 fail, pre-registered
witness is a saddle: raw |dv| = 1.0 on all 128 coordinates, 43 positive-real eigenvalues
energy ablation: both fail with Gaussian proposals (clause 3/9/5 of 200, pair 7/14/8);
  both succeed with sign-flip proposals (0.74-0.84); sampler effect p ~ 1e-70
coupling: k=1 20/20 vs k=48 5/20 at n=128/L=96, and 20/20 vs 1/20 at n=256/L=160
```

## Work, in order

```text
1  pre-register, then run the energy ablation on 3-body XOR at n=126 with the matched
   single-site Metropolis sampler and two energies sharing the same two minima, under
   both a Gaussian and a sign-flip proposal
2  run the coupling-structure test on the 3-body family, k=1 versus k=48 at matched size
3  update DELIVERABLE_2_NEGATIVE.md with the outcome; the sentence "3-body constraints
   are not tested" must go either way
4  resolve the taxonomy crosswalk in DELIVERABLE_1_METHODS.md
```

## Definition of done

```text
the 3-body experiment is pre-registered before it runs and reported against its
  decision rule including any falsification
3-body results written into DELIVERABLE_2_NEGATIVE.md, "not tested" removed
crosswalk resolved
THE_WALL_report and ABLATION_RESULT consistent with the new results
critic clean, committed, tree clean
every new claim levelled
```

## Falsifier

The sampler ablation shows no effect on 3-body: both energies succeed or both fail
regardless of the proposal distribution. That narrows the claim to 2-body, and is reported
as a result rather than a failure.

## Explicitly not the goal

```text
crossing the wall; installing Lean; arXiv submission; the QEC closed-form problem;
any scaling exponent; any claim that a hypergraph core explains the coupling effect
before it is measured
```

## Blocked on the user, not required for this goal

```text
arXiv submission
the VRM scope measurement on the Phenom
```

## Status

| item | state | evidence |
|---|---|---|
| goal document | committed | `GOAL_V2.md` |
| 3-body construction verified | rank 125, 2 solutions; both energies 0 at satisfying corners | inline check, n=6 all 64 corners |
| pre-registration | committed | `PREREGISTRATION_3BODY.md`, `d5c16fb78` |
| experiment 1 (energy ablation) | **done, deviation recorded** | `RESULTS_3BODY.md`; proposal p~2e-6, energy p=1.0/0.63 |
| experiment 2 (coupling) | **done, transfers** | `RESULTS_3BODY.md`; 0.266 vs 0.121, p=1.9e-16 |
| deliverable 2 update | **done** | section 9a added, "not tested" limitation removed |
| crosswalk | **done** | `DELIVERABLE_1_METHODS.md` section 8 |

Goal met: the 3-body experiment was pre-registered before it ran and is reported against
its decision rules including the deviation; both results are in Deliverable 2 and the
"not tested" limitation is gone; the crosswalk is resolved; reports consistent; critic
clean; committed.
