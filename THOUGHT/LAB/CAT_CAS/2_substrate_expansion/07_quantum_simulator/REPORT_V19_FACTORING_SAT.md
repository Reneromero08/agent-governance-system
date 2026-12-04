# V19: The Factoring SAT Connection, N=15

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-first pass; the factoring SAT instance through the phase
  selector
- **Claim ceiling:** one completed small instance. No polynomial factoring
  claim; no `P = BQP`, no `P = NP`.

## 0. What finished and what did not

The first all-case run was launched with a 900-second timeout and `tail -40`.
It produced no output because `tail` buffers until EOF, and the timeout killed
the process before the later cases finished. No result file was written by
that run.

The script was then patched to:

```text
save the JSON after every case
accept a single N on the command line
```

The single-case `N=15` run completed. The `N=21` and larger cases did not
complete within the 900-second all-case budget; they remain open.

## 1. The encoding

The factoring instance is a schoolbook binary multiplier in 3-CNF:

```text
p and q bits are the public variables
partial products p_i AND q_j
ripple-carry adders
product bits constrained to N
p and q odd, p != 1, q != 1
```

For `N=15`, the Tseitin circuit has:

```text
80 variables
246 clauses
```

The encoding was verified on the known factor `p=3, q=5`: the simulated
gate assignment satisfies every clause.

## 2. The result

```text
N = 15
p = 3, q = 5
variables = 80
clauses = 246
encoding verified on known factor = true

phase selector:
  steps = 2,773
  converged = true
  witness = true
  p_hat = 5
  q_hat = 3
  factor_ok = true
  status = POLYNOMIAL_PHASE_SELECTOR_FLOW_REACHED_VERIFIED_PUBLIC_SOLUTION

Bennett tape:
  dim = 2*80 + 11*246 = 2,866
  bytes = 2,773 * 2,866 * 8 = 63,579,344 (63.58 MB)
```

The phase selector found the factor pair `5 x 3 = 15` in 2,773 Euler steps.
The witness is a full assignment of the 80 variables; the p/q bits decode to
5 and 3.

## 3. The cost

```text
steps: 2,773 (below the 30,000 cap)
tape: 63.58 MB
```

The tape is the Bennett record of the pre-projection state at every step. It
is 1:1, not compressed. The `.holo` eigenbasis is the compressed boundary
(`268x` in 20.11); the phase-selector trajectory was not compressed in this
run.

The 80 variables and 246 clauses are much larger than the 3-variable census
(50 coordinates, 74-208 steps, 29-83 KB tape). The multiplier circuit's
auxiliary variables dominate the cost.

## 4. The verdict

This is a real connection between the phase selector and factoring:

```text
N = 15
-> 3-CNF multiplier circuit
-> 80-variable public formula
-> 2,773-step phase-selector flow
-> verified witness 5 x 3 = 15
-> 63.58 MB Bennett tape
```

It is not a polynomial factoring algorithm. It is one small instance, and the
tape is large. The `N=21+` cases did not finish in the time budget. The
uniform polynomial trajectory bound remains open.

The result is consistent with the earlier boundary:

```text
3-variable census: 1,990 max steps
12-variable, 51-clause campaign: 0.86-1.82 first passage
parity-32: no solution by t=5, 198k evaluations, long memory 79,841.87
factoring N=15: 80 variables, 246 clauses, 2,773 steps, 63.58 MB tape
```

The phase selector scales with the circuit size. The SAT encoding is correct;
the trajectory is not proven polynomial.

## 5. Reproduction

```text
python3 v19_factoring_sat/exp_v19_factoring_sat.py 15
```

The script saves `exp_v19_factoring_sat_results.json` after each case. The
`N=15` run completes within the 300-second single-case budget. The `N=21+`
cases require a longer budget and were not completed.

## 6. Files

```text
v19_factoring_sat/exp_v19_factoring_sat.py
v19_factoring_sat/exp_v19_factoring_sat_results.json
```

The encoding is a standard Tseitin multiplier. The phase selector is the
`2n + 11m` carrier from `constraint_relational_trace_v1`.
