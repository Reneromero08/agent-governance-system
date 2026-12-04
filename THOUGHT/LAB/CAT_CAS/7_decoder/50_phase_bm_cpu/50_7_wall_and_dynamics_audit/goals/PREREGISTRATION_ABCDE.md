# Pre-registration: A, B, C, D, E (2026-11-30, batch 2)

Committed before any cell is run. Deviations are recorded in the result documents,
not silently applied.

## Naming

`k` = number of distinct rigid nodes receiving soft edges. `h` is step size and is
used for nothing else.

## A. Energy ablation at fixed state space and update rule

**Why.** The Ising-versus-clause contrast confounds energy with update rule (block
Gibbs versus gradient descent) and with state space (discrete spins versus continuous
voltages). Three variables moved at once.

**Design.** One sampler, two energies, everything else identical.

```text
state space    v in [-1, 1]^n, continuous, for both arms
sampler        single-site Metropolis, Gaussian proposals, same proposal sd,
               same temperature grid, same seeds, same chains
energy 1       E_clause(v) = sum_j 0.5 * min_k (1 - sign_jk v_ijk)     [the lab's]
energy 2       E_pair(v)   = sum_edges (1 - v_i v_j) / 2              [pairwise]
both           minimised exactly at v = all +1 and all -1; E = 0 on the witness
chains         200 in parallel, 20,000 sweeps
temperatures   {0.05, 0.1, 0.2, 0.4}
```

**Hypothesis.** If the energy function is the variable, `E_pair` reaches a witness at
some temperature while `E_clause` does not, under the identical sampler.

**Falsifier.** Both arms succeed, or both fail, at every temperature.

**Decision rule.**

```text
E_pair succeeds, E_clause fails   -> energy is the variable, as claimed
both succeed                      -> the earlier contrast was the sampler, not the energy
both fail                         -> the sampler is the binding constraint; the
                                     energy claim is withdrawn
```

## B. Coupling-point replication

**Why.** The `k = 1` versus `k = 48` contrast is a single cell. A referee will reject
it, correctly.

**Design.** Extremes only, topology the controlled axis:

```text
n = 128, L = 96    k = 1 and k = 48
n = 256, L = 160   k = 1 and k = 48
20 seeds each, T = 600, h = 0.002, random init in [-0.01, 0.01]
edge count = n, rank = n-1, exactly 2 solutions, in every cell
```

**Hypothesis.** `p(k=1)` exceeds `p(k=48)` in both new cells.

**Falsifier.** No difference in either cell.

**Decision rule.** Both cells replicate at `p(k=1) > p(k=48)` with Fisher `p < 0.05`:
the regularity is replicated. One of two: partially replicated, reported as such.
Neither: withdrawn.

## C. Horizon extension of the min-smoothed cell

**Why.** `fix2` ends at violation `0.5725` at `T = 600` and the earlier `T = 6000` run
used the deterministic shipped init, so it is one trajectory. Both the horizon and the
independence need fixing.

**Design.** `fix2` (softmin, `tau = 0.05`), `T = 2000` (10^6 steps), **random** init in
`[-0.01, 0.01]`, 15 seeds, violation logged every 50,000 steps.

**Hypothesis.** The violation either trends toward `0` (approaching a witness) or holds
in a band (a floor).

**Falsifier.** Any seed crosses `0.5`.

**Decision rule.**

```text
any solve                    -> the L5 reachability statement is horizon-bounded and
                                must be restated
no solve, mean trend < 0     -> a floor; report the band
no solve, trend indistinguishable from 0 -> undetermined over this horizon
```

## D. Hidden-bit leak test

**Why.** Section 9.5 of `THE_WALL_report.md` distinguishes selection from
discrimination. This makes the distinction a measurement.

**Design.** Instantiate at `k = 1` on `n = 128`, `L = 80`, where solving is known to
succeed. The instance has exactly two solutions `{x, not x}`. A hidden bit `b` designates
one as correct; `b` is drawn independently and enters through no input.

```text
chains     150 independent runs, random init
record     which of the two solutions was found
report     P(found == b-designated) with a Wilson interval
```

**Hypothesis.** `P = 1/2`, independent of `k`. Selection is free, discrimination is
priced.

**Falsifier.** A Wilson interval excluding `1/2`.

**Power.** At `n = 150`, a deviation of `0.08` or larger is detectable at `alpha = 0.05`.

**Decision rule.** Interval contains `1/2`: consistent, reported as a leak test passed.
Interval excludes `1/2`: something in the construction leaks; find it before any further
claim.

## E. Sample-complexity trichotomy

**Status.** Theory, drafted alongside A-D, no compute.

**Statement to be established.** For `d` and `sigma(d) = N - d` with orthogonal states
`|g_d>`, `|g_{N-d}>`:

```text
(i)   optimal measurement (projector onto the pair)   error 0 with ONE copy
(ii)  antisymmetric observable A, bias 2s/N           Theta(N / s^2) copies
(iii) any fold-even measurement                       no finite copy count
```

(i) is Helstrom. (ii) is a bias-versus-variance computation: bias `mu = 2s/N`, variance
`sigma^2 ~ 2/N`, so the sample mean needs `m >~ sigma^2/mu^2 = N/(2 s^2)`. (iii) is
Proposition 1.

**What is claimed.** The trichotomy as a single statement indexed by access model. Each
part is elementary; the packaging is the contribution, and it is the only positive result
available in this programme.

**Falsifier.** Any access model whose sample complexity is neither `1`, `Theta(N/s^2)`,
nor infinite, at these parameters.

## Out of scope

Wall A crossing, M272, complexity classes, any claim that DCP has a polynomial algorithm.
