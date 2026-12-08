# Pre-registration: A2 (2026-11-30)

Registered after A's result and before A2 runs. A is not amended; A2 is a separate
experiment with a stated reason.

## Why

Experiment A returned "both fail" against its decision rule, which withdrew the claim
that the energy function is the variable. The cause is visible in the harness: A used
Gaussian single-site proposals with `sd = 0.3` on `v in [-1, 1]`. A proposal of that size
**cannot change the sign of a coordinate** whose magnitude exceeds 0.3. Changing a sign
therefore requires a random walk of several accepted steps, and at the temperatures tested
(`0.05 - 0.4`) the energetic cost of a sign flip is large. The sampler, not the energy,
was the binding constraint.

## Design

Identical to A except for the proposal distribution.

```text
state space   v in [-1, 1]^n, continuous         same as A
sampler       systematic-scan single-site Metropolis, same accept rule
energy 1      E_clause                            same as A
energy 2      E_pair                              same as A
proposal      with prob 1/2  v_i <- -v_i          sign flip, crosses zero
              with prob 1/2  v_i <- clip(v_i + 0.5 * N(0,1), -1, 1)
chains        200
sweeps        5000
temperatures  {0.05, 0.1, 0.2, 0.4}
seeds         common random numbers across the two energies
```

Both energies have their minima at exactly the two witnesses (verified by brute force at
`n = 8`; energy exactly 0 on both accepted corners).

## Hypothesis

If the sampler was the constraint in A, then with sign-flip proposals **both** energies
reach a witness at comparable rates.

## Falsifier

Neither energy reaches a witness at any temperature.

## Decision rule

```text
both energies succeed, rates comparable   -> the sampler was the constraint; the
                                             energy is not the variable. The earlier
                                             Ising-versus-clause contrast is then
                                             attributed to block Gibbs, not to the
                                             energy, and Section 6.5 of the report is
                                             rewritten accordingly.
E_pair succeeds, E_clause fails           -> the energy IS the variable after all, and
                                             A's failure was a sampler artifact that
                                             A2 removes. The claim is restored, with
                                             both experiments reported.
neither succeeds                          -> both sampler and energy are implicated;
                                             reported as undetermined with the
                                             acceptance rate as evidence.
```

## Additional recorded diagnostic

Per-sweep acceptance rate for each arm, so that "the sampler cannot move" is
distinguishable from "the energy landscape is hard" without inference.
