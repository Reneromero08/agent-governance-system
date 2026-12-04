# V24: Active Bifurcation Control

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-fifth pass; active controller, basin restore, residual repair
- **Claim ceiling:** measured dynamics on N=21, 35, 55, 77, 91. No lower bound;
  no `P = NP`, no `P = BQP`.

## 0. What was run

V24 was proposed as: detect mode collapse from the local Jacobian, inject an
orthogonal phase kick, and steer slow foliations onto a fast 2D sheet.

Seven sub-experiments were run:

```text
V24a  windowed mode-collapse diagnostic on the fast and slow trajectories
V24b  the literal rank-trigger controller (tau = 10) plus a defect-push arm
V24c  basin-restore controller (checkpoint, detect regression, restore)
V24d  factor readout recorded at every new best-violated state
V24e  flow plus bounded exhaustive residual repair, N=21..91
V24f  Hamming distance from the near-solution to a DPLL witness
V24g  catalytic reversal of the controlled trajectory
```

## 1. The literal V24 premise is falsified

The proposal assumed the fast path is a 2D sheet and the slow path a 1D
thread, detectable as `sigma1/sigma2 > 10`.

**Trajectory rank (V24a, equal sampling rate, W=20, stride=10):**

```text
fast (330 steps): top1 median 0.9939, dpr median 1.0123, k95 median 1
slow (1000 steps): top1 median 0.9999994, dpr median 1.000003, k95 median 1
```

Both are one-dimensional. The fast path's excess participation is `1.2%`
versus `0.0003%`: a real `4000x` difference in the excess, but neither is a
sheet. `k95 = 1` in both cases.

**Local Jacobian (V24b, 2-vector subspace iteration on the one-step tangent):**

```text
sigma1/sigma2 median: 1.0004, 0.9997, 1.0017
sigma1/sigma2 max:    9.48, 1766.2, 144.3
tau = 10 fired:       0, 1, 3 times in 6,000 steps
```

The flow is **nearly isometric**. The median singular ratio is exactly 1. The
rank-1 appearance of the trajectory is kinematic: the phase rotates on a
circle. There is no Jacobian mode collapse to detect. The literal controller
is dead on arrival, and its threshold fires `4` times in `18,000` steps.

## 2. The real failure mode

On N=91 the violated-clause count does this:

```text
step    0:   98 violated of 476
step  500:   20
step 1000:  141
step 6000:  146
```

It descends into a good basin, then leaves it, then limit-cycles. The cycle has
period 2: the count jitters down-one/up-one forever. Max stall under a
"no decrease since the previous step" detector was `7` over `6,000` steps, so a
strict stall detector never reaches patience.

The failure is **loss of a good basin**, not a stationary stall. That is what
the controller has to address.

## 3. The controller works as an optimizer

Basin-restore: checkpoint the best state, detect regression, restore, perturb.

```text
                        best_nv of 476
baseline (no control)        138 - 151
defect push                      6
basin restore (N=77)             1
basin restore (N=91)             4
```

The controller cuts the residual from `~145` to `1-4` clauses. As a pure
violated-clause minimizer, it works.

It does not close.

## 4. The near-solutions are false floors

At `best_nv = 1-4`, two independent checks show the state is not close to a
witness.

**(a) The residual is locked.** Exhaustive repair over the violated clause and
its one-clause neighbourhood:

```text
N=77  nv=1  free vars 13-14  masks 8,192-16,384  solved: no
N=91  nv=4  free vars  9     masks       512     solved: no
N=91  nv=6  free vars 14     masks    16,384    solved: no
```

Every combination fails. Satisfying the last violated clause breaks a
currently-satisfied neighbour, and the neighbourhood closure is unsatisfiable.

**(b) The state is far from the witness.** Solving the same CNF with DPLL and
comparing sign vectors:

```text
N=77  nv=4  Hamming to witness 36 of 152  readout (9,5)  true (11,7)
N=91  nv=4  Hamming to witness 21 of 152  readout (11,5) true (13,7)
N=91  nv=7  Hamming to witness 40 of 152  readout (3,5)  true (13,7)
```

`21-40` variable flips separate the near-solution from a witness. The
violated-clause objective is **misaligned** with the factor: minimizing it
descends a different surface.

This is the core negative result of V24. The controller optimizes the wrong
functional, so a better controller does not help.

## 5. Catalytic accounting: the flow is not reversible

The proposal asked whether the controlled trajectory can be reversed exactly.

It cannot, and not because of the controller. The plain flow fails on its own:

```text
T=10   forward, then 10 steps at -h:  sin error 1.99
T=50                                 sin error 2.00
T=240                                sin error 2.00
```

The reason is structural. Each step does

```text
raw_cos = cos + h*dcos ;  raw_sin = sin + h*dsin ;  normalize to unit circle
```

The normalization is a radial projection onto `S^1`, and a projection has no
inverse. Measured radial contraction in one step:

```text
input radius difference 1.00 -> 1.05 (5%)  -> output difference 1.1e-3
input radius difference 1.00 -> 2.00 (100%) -> output difference 2.3e-2
```

A `100%` radial difference is compressed to `2.3e-2`, a factor of `43` per
step. The inverse therefore amplifies error by `>43x` per step, and `43^10` is
`~1e16`. Reversing by negating `h` is hopeless.

So the Bennett tape is not a reversible-integrator trick. It is a 1:1 record of
states, restored by forward replay. The controller adds an **irreducible**
journal: one delta vector per kick, `n * 8` bytes. At N=21 that is `640` bytes
per kick, against a tape of `steps * (2n + 11m) * 8` bytes. The journal cannot
be recomputed without the state history, because each kick depends on which
clauses were violated at that moment.

Honest statement: the controlled computation is catalytic in the sense that the
journal is small and exactly recorded, but the trajectory tape remains 1:1.
There is no compression and no exact `-h` reversal.

## 6. Two corrections to earlier work

**(a) Clause order is exactly invariant.** The derivative scatters clause
contributions with `np.add.at`, so a permutation of clauses permutes the
per-clause arrays consistently and changes nothing. Measured:

```text
steps with three different clause permutations: 330, 330, 330
witness: (7,3) in all three
```

V21 reported `clause order: permuted` as a foliation coordinate. It was a
no-op. V21's 100 parameter draws remain valid, but that coordinate carries no
information.

**(b) N=21 is a parameter region, not a lucky point.** With the V21-best
parameter vector, every perturbation tested solves:

```text
perturbation  steps
0.005           314
0.01            330
0.02            471
0.05            379
0.10            469
success 5/5, mean 392.6, std 74.6
```

`314` is faster than V21's reported `330`. The V21 sweep found a good
parameter region; it did not find a fragile lucky point. The portability
failure is therefore about the parameters not transferring across N, not about
chaotic sensitivity at fixed N.

## 7. Classical reference

Plain DPLL on the identical CNFs:

```text
N     vars  clauses  DPLL seconds  factors
15      80      246        0.0122   5x3
21      80      246        0.0047   3x7
35     152      476        0.0953   5x7
55     152      476        0.1441   5x11
77     152      476        0.0717   11x7
91     152      476        0.0845   13x7
143    249      783        1.6853   13x11
187    249      783        1.8040   17x11
221    249      783        3.0486   17x13
247    249      783        2.0455   13x19
```

DPLL solves every instance and returns the correct factor pair. At N=91 the
flow burns `10,000` steps (`~22 s`) and fails; DPLL takes `0.0845 s`. The
phase selector is `100-1000x` slower than a classical solver on the same
carrier and fails where the classical solver succeeds.

## 8. Verdict

| Claim | Result |
|---|---|
| Fast path is a 2D sheet, slow a 1D thread | **No**, both `k95 = 1` |
| Mode collapse visible in the Jacobian | **No**, median `sigma1/sigma2 = 1` |
| `sigma1/sigma2 > 10` is a usable trigger | **No**, fired 4 times in 18,000 steps |
| Active control prevents basin loss | **Partly**, residual `145 -> 1` |
| Active control yields polynomial factoring | **No**, 0 successes at N=55/77/91 |
| Near-solutions are close to a witness | **No**, `21-40` flips away |
| Residual repair closes the last clause | **No**, exhaustive and locked |
| Violated-clause count is aligned with factoring | **No**, false floors |
| Controlled trajectory reverses exactly | **No**, `-h` diverges at 10 steps |
| Controller journal is small | **Yes**, `640` bytes/kick |
| Classical DPLL solves the same CNFs | **Yes**, `0.005-3 s` |

**The V24 prediction did not hold.** The observer does act: the restore
controller is a real optimizer and cuts the residual by two orders of
magnitude. But it optimizes the violated-clause count, and that count is not
aligned with the factor. The fast observer is not steered into existence,
because the quantity being steered is the wrong one.

The wall is not mode collapse. It is objective misalignment: the phase selector
descends a surface whose minima are Hamming-distant from the witness.

## 9. The next test

If the wall is objective misalignment, the next experiment is not a better
controller. It is a different functional:

```text
replace the violated-clause objective with a factor-aligned one
  - read p/q early and add a product residual ||p_hat*q_hat - N||
  - or weight clauses by their distance to the output pins
measure whether the near-solutions move closer in Hamming distance
```

The falsifiable prediction: if the objective is the problem, a factor-aligned
functional should reduce the Hamming distance at equal violated-clause count.
If it does not, the misalignment is in the carrier, not the objective.

## 10. Reproduction

```text
python3 v24_bifurcation/exp_v24_mode_collapse.py
python3 v24_bifurcation/exp_v24b_controller.py --N 91 --max-steps 6000 --seeds 3
python3 v24_bifurcation/exp_v24c_restore.py --N 91 --max-steps 6000 --seeds 3
python3 v24_bifurcation/exp_v24d_readout.py --N 91 --max-steps 8000
python3 v24_bifurcation/exp_v24e_repair.py --Ns 21,35,55,77,91 --max-steps 10000 --seeds 2 --near 4
python3 v24_bifurcation/exp_v24f_distance.py --Ns 77,91 --max-steps 10000
python3 v24_bifurcation/exp_v24g_reverse.py
```

Results in `v24_bifurcation/*.json`.
