# V23: Arithmetic Features and Fast-Trajectory Rank

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-fourth pass; arithmetic feature table and trajectory
  compression
- **Claim ceiling:** measured features and ranks. No arithmetic selector
  claim; no `P = NP`, no `P = BQP`.

## 0. What was run

Two tests:

```text
1. arithmetic features for N=21, 35, 55, 77, 91
2. SVD rank of the N=21 fast trajectory and a slow control
```

The fast foliation is the V21 best:

```text
h=0.005, selector_rate=40, boundary_release_rate=20,
truth_gain=4, alpha=10, beta=20, gamma=0.49, delta=0.1,
zeta=0.2, cap=1e4, perturbation=0.01, exact_product
```

## 1. Arithmetic features

```text
N   p   q   r_p  r_q   r    r/N   r_p/p  r_q/q  div   cf
21  3   7    2    3    6  0.286  0.667  0.429   4   [0,10,2]
35  5   7    4    3   12  0.343  0.800  0.429   4   [0,17,2]
55  5  11    4   10   20  0.364  0.800  0.909   4   [0,27,2]
77  7  11    3   10   30  0.390  0.429  0.909   4   [0,38,2]
91  7  13    3   12   12  0.132  0.429  0.923   4   [0,45,2]
```

The features are constant within an N. They can select a cross-N class, not a
foliation of the same formula. Five N values are too few for a cross-N
predictor.

There is no clean monotonic relation with the best steps:

```text
N=21: r/N=0.286, best 330
N=35: r/N=0.343, best 9,023
N=55: r/N=0.364, best 5,498
N=77: r/N=0.390, best 1,395
N=91: r/N=0.132, no success in 10 trials
```

The fast N=21 and N=77 paths do not share an obvious arithmetic feature.

## 2. Fast trajectory rank

The N=21 fast run:

```text
steps: 330
witness: (7,3), canonical (3,7)
factor_ok: true
T=330 snapshots
D=2,866
D_pr=1.2
k95=2
top1=0.906
```

The fast trajectory is extremely low-rank: two modes explain 95% of the
variance, and one mode explains 90.6%. The compression ratio is `2,866/2 =
1,433x` for 95% variance.

## 3. Slow control

A random full foliation that fails at the 10,000-step cap:

```text
steps: 10,000
witness: (5,3), factor_ok=false
T=1,001 snapshots (sampled every 10 steps)
D=2,866
D_pr=1.0
k95=1
top1=0.979
```

The slow trajectory is also low-rank: one mode explains 97.9% of the
variance.

## 4. What this says

| Claim | Result |
|---|---|
| The fast trajectory is low-rank | **Yes**, `k95=2`, `top1=0.906` |
| The slow trajectory is high-rank | **No**, `k95=1`, `top1=0.979` |
| Rank separates fast from slow | **No**, both are low-rank |
| Arithmetic features select the fast foliation | **Not with this table** |
| Arithmetic features select within an N | **No**, constant within N |
| Cross-N predictor is possible | **Not with 5 N values** |

The fast path is compressible. The slow path is even more compressible. The
low rank is generic: both trajectories are dominated by a single collective
direction (the phase/selector state), not by the fast/slow distinction.

The compression result is real but not a selector. It says the Bennett tape can
be compressed for this trajectory, not that the compressed object identifies
the fast foliation.

## 5. The verdict

The arithmetic feature table is too coarse to select the fast foliation. The
fast trajectory is low-rank, but the slow trajectory is also low-rank, so rank
is not the invariant.

This does not refute the arithmetic-polytope hypothesis. It shows that the
tested arithmetic features are constant within an N and the cross-N sample is
too small. A real arithmetic selector needs:

```text
a direct arithmetic encoding of the modular multiplication into the phase
selector, not a Tseitin SAT formula
a richer arithmetic feature vector per instance
many N values, with a held-out set
```

The SAT formula remains the shadow. The arithmetic features tested here are
another shadow: they are constant within an N and do not separate foliations.

## 6. Reproduction

```text
python3 v23_arithmetic_rank/exp_v23_arithmetic_rank.py
```

Results in `v23_arithmetic_rank/exp_v23_arithmetic_rank_results.json`.
