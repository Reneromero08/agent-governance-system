# V18: The Bennett Tape Is the Real Catalytic Method

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** eighteenth pass; applies the 42-lab Bennett-tape discipline to
  the phase selector
- **Claim ceiling:** measured restoration errors and tape sizes. No claim that
  the uniform polynomial trajectory bound is established; no `P = NP`.

## 0. What the 42 report actually says

`6_frontier_phases/42_computational_event_horizon/REPORT.md` is a consolidated
honest audit of 24 experiments. Its conclusion is explicit:

```text
The dominant pattern across exp42 is: the computational mechanism is usually
real and runs; the physics claim attached to it is almost always metaphor.
```

The one through-line it calls genuinely established is:

```text
The catalytic / Zero-Landauer discipline (XOR braid, Bennett tape,
SHA-256 restore) is the one through-line that is consistently and correctly
implemented, and it is the strongest real contribution of the lab.
```

The strongest concrete cases:

```text
42.14  Rule-110 over a random mantissa: real zlib complexity collapse
42.16  WASM-nested reversible Feistel engine: exact round-trip
42.17  reversible genetic algorithm: permutation tape, exact initial SHA-256
42.27  Feistel-XOR forward/backward: exact restore, timing gap confounded
42.28  XOR braid + 256-byte tape: 80/80 SHA-256 restores
```

The `PUSHED_REPORT_INFINITY.md` "five violations" are not supported by the
42 audit. The 42 report classifies most of those headlines as metaphors or
overclaims. The real, reusable mechanism is the Bennett tape, not the physics
labels.

## 1. The catalytic pattern

The 42.17 reversible GA is the clearest template:

```text
forward:
  compute fitness
  sort the population (irreversible)
  record the permutation indices on a history tape
  reversible crossover (XOR)
  reversible mutation (XOR mask)

backward:
  read the permutation indices from the tape
  un-mutate (XOR the same mask)
  un-crossover (XOR the same strong parent)
  un-permute (use the tape indices)
  hash the population
```

The tape is not a snapshot of the answer. It stores only the classically
irreversible step (the sort permutation). The carrier returns to its exact
initial SHA-256, the tape is fully consumed, and the result is extracted
before the inverse.

That is the method to apply to the phase selector.

## 2. The phase selector is dissipative

The phase selector's Euler step is:

```text
raw = q + h f(q)
q_next = project(raw)
```

where `project` does:

```text
phase:            normalize (cos, sin) to the unit circle
short memory:     clamp to [0, 1]
long memory:      clamp to [0, cap]
clause selectors: clip negatives, normalize the simplex
pair selectors:   clip negatives, normalize each pair simplex
```

The projection discards information. A negative step is not the inverse, and
the cotangent lift restores the primal state only by growing an exponential
momentum.

## 3. The Bennett-tape phase selector

The tape stores the pre-projection vector `raw` at every step. The inverse
solves

```text
q_prev = raw - h f(q_prev)
```

by fixed point, consuming the tape entries in reverse. The projection is not
reapplied on the inverse because the discarded data is on the tape.

Measured on the same two formulas as V17:

```text
formula1: n=3, m=4, dim=50
  steps: 74
  witness: x=False, y=True, z=True
  tape entries: 74
  tape bytes: 29,600
  restoration error: 1.110e-16
  tape remaining: 0

formula2: n=3, m=4, dim=50
  steps: 127
  witness: x=True, y=True, z=True
  tape entries: 127
  tape bytes: 50,800
  restoration error: 1.110e-16
  tape remaining: 0

formula3: n=3, m=4, dim=50
  steps: 0 (the public seed already satisfies)
  tape entries: 0
  tape bytes: 0
  restoration error: 0.0
  tape remaining: 0

formula4: n=3, m=4, dim=50
  steps: 208
  witness: x=False, y=True, z=False
  tape entries: 208
  tape bytes: 83,200
  restoration error: 1.110e-16
  tape remaining: 0
```

Across the four instances:

```text
n = 4
mean restoration error = 8.327e-17
std restoration error = 5.551e-17
mean tape bytes = 40,900
std tape bytes = 35,061
```

The carrier restores exactly, the tape is fully consumed, and the witness is
read before the inverse. This is the lab's catalytic law, not a snapshot. The
zero-step case is the control: the public seed already satisfies the formula,
so no tape is needed.

## 4. The tape size

The tape is one pre-projection state vector per step:

```text
tape bytes = steps * (2n + 11m) * 8
```

Projections:

```text
256-formula census max:
  1,990 steps at n=3, m=4 (dim 50)
  1,990 * 50 * 8 = 796,000 bytes (about 0.8 MB)

16-seed 12-variable, 51-clause campaign:
  dim = 2*12 + 11*51 = 585
  ~4,622 function evaluations
  4,622 * 585 * 8 = 21,630,960 bytes (about 21.6 MB)
```

For comparison, the 42.17 GA tape is one permutation per generation:

```text
50,000 generations * 100 indices * 8 bytes = 40 MB
```

The tape is the catalytic cost. The 42 report's "0.0 J" claim is narrow: it
counts the bits erased in the measured reversible op, not the memory or energy
of the tape. The same caveat applies here.

## 5. The verdict

| Claim | Status | Evidence |
|---|---|---|
| The 42 Bennett-tape discipline is real | **Yes** | 42.14/16/17/27/28 |
| The phase selector's Euler step is irreversible | **Yes** | naive reverse error `5.887e-04` |
| A Bennett tape restores the carrier exactly | **Yes** | `1.110e-16` |
| The tape is fully consumed | **Yes** | `0` remaining |
| The tape is polynomial in the trajectory length | **Yes, linear** | `steps * dim * 8` |
| The trajectory length is polynomial | **No** | 256 census max 1,990; parity-32 fails by t=5 |
| The selector is a learner | **No** | it is a public deterministic flow |
| The uniform polynomial trajectory bound is established | **No** | still the open theorem |

The Bennett tape makes the phase selector catalytic in the lab's exact sense:
borrow, use, restore, reuse. It does not make the selector a learner, and it
does not prove the uniform polynomial trajectory bound. The tape is linear in
the number of steps; the number of steps is the open piece.

## 6. The next test

The catalytic engineering is now correct. The next question is the theorem:

```text
does the phase selector reach a verified witness in poly(n, m) steps
from the public seed, with poly(n, m) tape and poly(n, m) precision?
```

The current evidence:

```text
256 census: 1,990 max steps at n=3, m=4
16 seeds: 0.86-1.82 first passage, 1.8k-4.6k evaluations
parity-32: no solution by t=5, 198k evaluations, long memory 79,841.87
```

The Bennett tape does not answer that question. It makes the cost visible:
`steps * (2n + 11m) * 8` bytes. The 42.17 GA's tape is the same kind of object.
The catalytic method is real; the polynomial bound is the frontier.

## 7. Reproduction

```text
python3 v18_bennett_selector/exp_v18_bennett_selector.py
```

NumPy only. Results in
`v18_bennett_selector/exp_v18_bennett_selector_results.json`.

Source references:

```text
6_frontier_phases/42_computational_event_horizon/REPORT.md
6_frontier_phases/42_computational_event_horizon/02_ultra/17_self_evolving_singularity/rust/src/main.rs
6_frontier_phases/42_computational_event_horizon/04_cosmos/27_arrow_of_time/42_27_arrow_of_time.py
docs/REPORTS/PUSHED_REPORT_INFINITY.md
```
