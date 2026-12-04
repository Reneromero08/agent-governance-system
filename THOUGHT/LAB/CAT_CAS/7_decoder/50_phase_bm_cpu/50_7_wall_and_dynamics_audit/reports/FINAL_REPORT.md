# Final Report: what the clause flow can and cannot do

- **Date:** 2026-11-30
- **Harnesses:** `vector_flow.py` (validated to `0.0` deviation against the scalar
  reference flow), `four_experiments.py`, `n_sweep.py`, `finer_L_sweep.py`,
  `core_sweep.py`, `scaling_sweep.py`, `sealed_foliation.py`, `expander_xorsat.py`.
- **Audits:** Qwen (ten questions plus five follow-ups) and
  `gemini-4-hydrogen-xhigh` (four passes). Every claim below survived a hostile
  pass or was withdrawn and is listed in section 10.
- **One-line answer:** the controlling variable is **how many distinct nodes of
  the rigid cycle the soft part couples to**, not the size of either part. One
  coupling point gives `p = 1.00`; 48 give `0.20`; and zero coupling points (a bare
  cycle) also gives `p = 0.00`.

## 1. The family

```text
Every cell has n variables, n edges, GF(2) rank n-1, exactly 2 solutions.
Clauses are 2-body XOR: x_a XOR x_b = 0. Two clauses per edge.
The single linear dependency is the cycle for L >= 3, the doubled edge for L = 2.
There is UNIFORM RANK DEFICIENCY of one, not "no redundancy".
```

`L` nodes form one cycle. The remaining `n - L` nodes attach by single edges,
forming a forest. **How they attach is a variable, and it was uncontrolled until
section 4.**

## 2. Two questions settled

### The doubled edge is not special

30 seeds per arm, `n = 128`, `T = 600`, `L = 2` (tree plus one duplicated edge,
core 2) versus `L = 3` (first genuine cycle, core 3):

| L | solved | p | 95% CI |
|---:|---|---:|---|
| 2 | 19/30 | 0.63 | [0.46, 0.78] |
| 3 | 23/30 | 0.77 | [0.59, 0.88] |

Fisher `p = 0.40`. Pre-registered effect size was 0.20; observed difference 0.13.

**Settled: there is no double-weight failure mode.** The earlier 0.50-versus-0.90
contrast at 10 seeds was noise, and the claim that `L = 2` falsified the anchor
hypothesis is withdrawn for the second and final time.

### Tree shape does not matter at fixed `L`

`L = 64`, 20 seeds each, both shapes with 128 edges, rank 127, core 64:

| shape | leaves | solved | p |
|---|---:|---|---:|
| path | 1 | 20/20 | 1.00 |
| star | 64 | 20/20 | 1.00 |

Fisher `p = 1.00`. Escape *routes* (leaves) are not the variable. This test is
ceiling-limited, which is why section 4 was run.

## 3. The `L` sweep, and why it was a mixture

`n = 128`, `T = 600`, `h = 0.002`, init uniform in `[-0.01, 0.01]`, 10 seeds:

| L | 2 | 3 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p | 0.50 | 0.90 | 0.70 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 0.20 | 0.00 |

The certain cells are `L` in [16, 48]. Outside that the values are high but not
certain, and at 10 seeds individual cells should not be over-read.

An earlier draft treated this curve as a function of `L`. **It is not.**
`build_cycle_forest` attaches each tree node to a random earlier node, so the
number of distinct cycle nodes receiving tree edges varies from run to run. That
number turns out to be the controlling variable (section 4), so the curve above is
an average over an uncontrolled nuisance parameter. It is retained only as history.

## 4. The variable: coupling points

`n = 128`, `L = 80`, 48 tree nodes, 128 edges, rank 127, core 80, exactly 2
solutions in every arm. Only the number `h` of distinct cycle nodes receiving tree
edges varies. 10 seeds per point, `T = 600`.

| hubs h | h / L | solved | p | 95% CI |
|---:|---:|---|---:|---|
| 1 | 0.013 | 10/10 | 1.00 | [0.72, 1.00] |
| 2 | 0.025 | 8/10 | 0.80 | [0.49, 0.94] |
| 4 | 0.050 | 10/10 | 1.00 | [0.72, 1.00] |
| 8 | 0.100 | 8/10 | 0.80 | [0.49, 0.94] |
| 16 | 0.200 | 4/10 | 0.40 | [0.17, 0.69] |
| 32 | 0.400 | 2/10 | 0.20 | [0.06, 0.51] |
| 48 | 0.600 | 2/10 | 0.20 | [0.06, 0.51] |

Fisher: `h = 1` vs `h = 48` `p = 0.0007`; `h = 8` vs `h = 48` `p = 0.023`;
`h = 16` vs `h = 48` `p = 0.63`.

The flow tolerates coupling at up to about 10 percent of the cycle nodes and fails
beyond about 20 percent. With `h = 0` -- a bare cycle with no tree at all -- `p = 0`.
So the full shape in `h` is an inverted U with its peak at one or a few hubs.

**This is what makes the cycle-plus-tree family easy.** A concentrated tree seeds a
local asymmetry that the flow can propagate. A distributed tree imposes many
simultaneous conditions on the cycle. And no tree at all removes the asymmetry
source entirely.

## 5. The disagreement that exposed it

The `L = 80` cell gave `5/8` in one sweep and `20/20` in another. That looked like a
seed or horizon artifact. It was neither. Holding seeds and horizon fixed and
changing only the attachment pattern:

| attachment | solved | p |
|---|---|---:|
| path, all 48 edges at one cycle node | 20/20 | 1.00 |
| star, all 48 edges at one cycle node | 20/20 | 1.00 |
| random recursive tree | 10/20 | 0.50 |
| round-robin, one tree node per cycle node | 3/20 | 0.15 |

Same seeds, same `T = 600`, same `n`, `L`, edge count, rank, and core.
`path` vs `round-robin` Fisher `p < 0.0001`. The earlier contradiction was the
nuisance parameter being unmodelled, and that is why section 3's curve is a mixture.

## 6. Absolute length versus fraction: neither

`n` was pinned at 128 before, so "collapse at `L >= 96`" and "`L/n >= 0.75`" were
the same data. Varying `n`, `T = 400`, same construction:

| L/n | n=64 | n=128 | n=256 | n=512 |
|---:|---|---|---|---|
| 0.500 | 0.88 | 1.00 | 0.50 | 0.33 |
| 0.625 | 1.00 | 0.62 | 0.38 | 0.17 |
| 0.750 | 0.75 | 0.12 | 0.12 | 0.00 |
| 0.875 | 0.75 | 0.12 | 0.00 | 0.00 |

Absolute is falsified: at `n = 256` there is no collapse between `L = 64` and `96`.
Fixed fraction is falsified: at `L/n = 0.75` the value runs `0.75, 0.12, 0.12, 0.00`.
At fixed fraction, larger `n` is worse.

But section 4 shows this table inherits the same nuisance parameter, so it should
be read as "no single-variable law in `L` and `n`", not as a size law. The only
clean statements are the ones at fixed attachment topology.

## 7. Arity probe: 3-body XOR

`n = 128`, 10 draws per density, `T = 600`, unsatisfiable draws excluded.

| alpha | hypergraph 2-core fraction | solved | p |
|---:|---:|---|---:|
| 0.60 | 0.00 | 10/10 | 1.00 |
| 0.70 | 0.00 | 10/10 | 1.00 |
| 0.80 | 0.22 | 8/10 | 0.80 |
| 0.85 | 0.51 | 3/10 | 0.30 |
| 0.90 | 0.58 | 0/7 | 0.00 |

The collapse sits near a rigid fraction of 0.55, lower than the 2-body value near
0.69. **This is not a controlled comparison**: density and rigid fraction co-vary,
and attachment topology is uncontrolled in random 3-XORSAT. It is an arity probe,
not evidence that arity changes the threshold.

## 8. What this does not do

```text
does not cross Wall A      p_m(d) = p_m(N-d) exactly, cos is even. Untouched.
                           A random initial condition is public data plus fresh
                           coins; it leaks no orientation.
does not beat CDCL         kissat 4.0.4 runs in 0.09-0.13 ms at 152-192 variables,
                           1.06 ms at 3,072, on the same CNF family.
does not establish        a scaling law. Every exponent claimed in this line
                           (n^2.11, n^0.87) is withdrawn.
does not establish        an OGP connection. No overlap was measured.
does not establish        that arity changes the threshold (section 7).
does not explain          why a bare cycle with zero coupling points is impossible
                           for the flow, given that one coupling point is trivially
                           enough.
```

## 8a. Update 2026-11-30: the three candidate defects are eliminated

The five-cell ablation in `ABLATION_RESULT.md` (pre-registered `ef18f22ad`) tested
the clamp, the `min` kink, and the threshold-straddling initial condition, one at
a time and combined. All six cells returned `0/15` on the bare 128-variable cycle.

```text
fix1 box widened     pinned 0.797 -> 0.000    still 0/15, violation slightly worse
fix2 softmin         violation 0.8453 -> 0.5725    still 0/15
fix3 init x10        no change in outcome
1+2, 1+2+3           still 0/15
```

The freeze-is-the-clamp hypothesis stated in an earlier turn is **withdrawn**: with
no saturation at all, the flow still fails. E2a remains the contrast: block Gibbs
on the Ising energy solves the same instance 20/20 in a median 663 sweeps.

Live statement, L5: the clause flow's vector field does not have the witnesses of
the bare cycle as attracting fixed points, and the three obvious design defects are
not the reason. Bound: `T = 600`, `h = 0.002`, 15 seeds per cell.

## 9. What is open

```text
1  reproduce section 4 at a second L and a second n, with attachment topology as
   the controlled axis and everything else fixed. Until that replicates, the
   coupling-point law is a single-cell result.
2  the h=0 case. A bare cycle has 2 solutions and no soft part, and the flow never
   finds either. That is a cleaner failure than any of the mixed cases and it has
   never been studied on its own.
3  whether the coupling-point effect survives in 3-body XOR, where a controlled
   attachment construction does not yet exist.
```

## 10. Corrections carried forward

Every claim below was made in this session and withdrawn.

```text
"the multiplier is the hard family"        compared two flows at different h
"parity exponent n^2.11"                   non-nested single runs
"V21 solved N=35 in 9,023 steps"           sole success in 100 draws, 1% rate
"0/60 sealed refutes the 1/100"            P(0/60 | 0.01) = 0.547, it does not
"no foliation transfers"                   design had 0.27 expected co-solves
"size is not the ordering variable"         N=35/55/77 all have 152 variables
"gap = 1"                                  gap >= 1, ground state degenerate
"selection is an answer cache"             inside the quotient; uncounted restarts
"odd under conjugation = orientation"      fails at the input layer with complex W
"the SoS route is publishable"             a 1D cycle has a degree-2 refutation
"the wall dissolved"                       Wall A is a theorem and did not move
"flow failures track the 2-core monotonically"    inverted U, falsified
"clause count was fixed in the core sweep"        c=0 cell had 127 edges, not 128
"any short cycle anchors"                  L=2 is a doubled edge, not a small cycle
"L=2 falsifies the anchor hypothesis"      p=0.14 then p=0.40, underpowered twice
"the peak is at L=32"                      no peak; a mixture over coupling points
"10/10 across L in [3,64]"                 certain cells are [16,48] only
"the threshold moves with h"               conflated a collapse with an onset
"collapse at a fixed fraction L/n"         0.75/0.12/0.12/0.00 at L/n=0.75
"collapse at an absolute length"           n=256 is 8/8 at L=128 and 5/8 at L=96
"tree shape (leaves) controls difficulty"  path 20/20 and star 20/20, p=1.00
"L is the controlling variable"            coupling-point count is, section 4
```

## 11. Reproduction

```text
vector_flow.py        vectorised flow, validated 0.0 against the scalar one
four_experiments.py   sections 2, 5, 7
n_sweep.py            section 6
finer_L_sweep.py      section 3
core_sweep.py         the first controlled topology experiment
scaling_sweep.py      standard families
sealed_foliation.py   the foliation and restart result
expander_xorsat.py    XORSAT baseline with GF(2) ground truth
external_baseline.py  kissat/cadical on the same CNFs
```

Raw rows: `four_experiments_results.json`, `n_sweep_results.json`,
`finer_L_sweep_results.json`, plus the earlier JSON files in this directory.
