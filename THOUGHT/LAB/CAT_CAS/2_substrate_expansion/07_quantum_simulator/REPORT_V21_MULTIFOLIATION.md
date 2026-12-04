# V21: Multi-Foliation Sweep on the Factoring SAT

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-second pass; 100 foliations on N=21 and N=35
- **Claim ceiling:** measured steps and witness pairs on two instances. No
  polynomial scaling theorem; no `P = NP`, no `P = BQP`.

## 0. What was run

The phase selector's `2n + 11m` derivative was vectorized and validated
against the reference implementation:

```text
vectorized derivative max error vs reference: 1.485e-15
```

Then 100 foliations were sampled on the N=21 multiplier 3-CNF:

```text
N=21: 80 variables, 246 clauses
```

and 100 foliations on the N=35 multiplier 3-CNF:

```text
N=35: 152 variables, 476 clauses
```

Each foliation samples:

```text
step size h
selector rate
boundary release rate
truth gain
alpha, beta, gamma, delta, zeta
long-memory cap factor
initial perturbation
gradient mode (exact_product / selector_min)
clause-order permutation (half the runs)
```

The step cap is 10,000.

## 1. N=21: 15 of 100 foliations succeed

```text
successes: 15/100
witness pair: (3, 7) in every success
steps: 330, 399, 583, 3132, 3269, 3274, 3305, 3305,
       5211, 6669, 7079, 7418, 8833, 9261, 9834
min steps: 330
max steps: 9834
```

The best foliation:

```text
steps: 330
h: 0.005
selector_rate: 40
boundary_release_rate: 20
truth_gain: 4
alpha: 10, beta: 20, gamma: 0.49, delta: 0.1, zeta: 0.2
long_memory_cap_factor: 1e4
perturbation: 0.01
mode: exact_product
clause order: permuted
```

`330` steps is `8.4x` fewer than the V19 N=15 default `2,773`. The comparison
is not exact (different N), but the foliation effect is large.

Causal invariance: every successful foliation returned the same canonical
factor pair `(3, 7)`. No false factor was returned.

## 2. N=35: 1 of 100 foliations succeeds

```text
successes: 1/100
witness pair: (5, 7)
steps: 9023
```

The best (and only) foliation:

```text
steps: 9023
h: 0.001
selector_rate: 40
boundary_release_rate: 20
truth_gain: 8
alpha: 2.5, beta: 20, gamma: 0.25, delta: 0.02, zeta: 0.2
long_memory_cap_factor: 1e6
perturbation: 0.01
mode: exact_product
clause order: permuted
```

The other 99 foliations hit the 10,000-step cap.

## 3. The N=21 fast foliation does not transfer

The best N=21 foliation was run on N=35 with 20 clause-order permutations:

```text
0/20 successes
all 20 hit the 10,000-step cap
```

So the fast observer is instance-specific. The N=35 success came from a
different foliation, and it is slow (`9,023` steps, near the cap).

## 4. What this says

| Claim | Status | Evidence |
|---|---|---|
| Different foliations reach the same semantic witness | **Yes** | N=21 all `(3,7)`; N=35 `(5,7)` |
| Some foliation is much faster than others | **Yes** | N=21 min `330`, max `9,834` |
| The fast N=21 foliation transfers to N=35 | **No** | `0/20` |
| The fast observer scales with N | **No** | success rate `15/100 -> 1/100`; steps `330 -> 9,023` |
| The barrier is observer-independent | **Not established** | the foliation family is finite and the cap is 10,000 |
| The multiway graph contains a fast observer | **At N=21, yes** | `330` steps |
| The fast observer is portable | **No** | transfer `0/20` |

The Ruliad prediction of causal invariance holds at the semantic level: all
successful foliations agree on the factor pair. The fast observer exists at
N=21, but it is a basin/luck effect, not a portable rule. At N=35 the success
rate collapses to 1/100 and the one success is near the cap.

## 5. The honest verdict

The multi-foliation sweep is a real experimental protocol, and it found a
330-step observer for N=21. That is the strongest positive result for the
Ruliad angle so far.

It is not a polynomial factoring algorithm:

```text
N=21: 15/100 successes, min 330 steps
N=35: 1/100 successes, 9,023 steps
transfer of the N=21 best: 0/20
```

The fast observer is not portable. The next test is not more N=21 samples; it
is a transfer/learning test:

- can a foliation be selected from public features of the formula?
- does the selected foliation scale to N=55, 77, 91?
- is there a foliation family with a bounded step count across N?

If no foliation family scales, the barrier is observer-independent for this
carrier. If one does, the multiway graph contains a portable fast observer.

## 6. Reproduction

```text
python3 v21_multifoliation/exp_v21_multifoliation.py
python3 v21_multifoliation/exp_v21_multifoliation_35.py
python3 v21_multifoliation/scale_best.py
```

Results:

```text
v21_multifoliation/exp_v21_multifoliation_results.json
v21_multifoliation/exp_v21_multifoliation_35_results.json
v21_multifoliation/exp_v21_scale35_results.json
```
