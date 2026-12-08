# The readout boundary: three points and the continuum between them

The trichotomy gives three access models:

```text
projector onto the pair        1 copy
fixed antisymmetric A          Theta(N / s^2)
fold-even POVM                 infinity
```

Those are boundary points, not the whole boundary. This note maps the continuum between
the middle and the last row.

## Visibility model

Let

```text
A_eta = eta A + (1 - eta) B
```

where `A` is the fixed antisymmetric observable and `B` is fold-even, independent of the
hypothesis. Then

```text
E[A_eta]   = eta * 2s/N
Var(A_eta) = eta^2 Var(A) + (1-eta)^2 Var(B) + 2 eta (1-eta) Cov(A,B)
```

With `Cov(A,B) = 0` and `Var(A) = 2/N - 4s^2/N^2 = Theta(1/N)`, the sample complexity is

```text
Var(B) = c/N   ->   m = Theta(N / (eta^2 s^2))
Var(B) = c     ->   m = Theta(N^2 / (eta^2 s^2))   for small eta
```

So the approach to the fold-even wall is model-dependent. A noisy orientation observable
with matched variance keeps the `Theta(N)` scaling and interpolates continuously to the
middle row. A fold-even replacement with `O(1)` variance costs an extra factor of `N`.
At `eta = 0` both are infinite, but they approach infinity differently.

## Adaptive strategies

For a fixed instrument the observations are i.i.d. given `d`. An adaptive strategy chooses
the next measurement from past outcomes, but the per-copy distribution is unchanged, so
the bias-variance bound applies to the likelihood ratio and the `Theta` bound survives. No
adaptive strategy using the same fixed instrument moves the row. This is why the
trichotomy is indexed by access model, not by algorithm.

## Collective fold-even measurements

A joint fold-even POVM on `m` copies is still fold-even; case (iii) applies at every `m`.
A joint measurement that is not fold-even is a different access model, and its cost is the
subject of the visibility model above.

## What this changes

The boundary is not three isolated points. The middle row is stable under visibility noise
with matched variance, but a different noise model changes the `N`-scaling. The access
model must specify how the orientation sensitivity degrades, not just which observable is
used. That is the precise sense in which the trichotomy is not exhaustive.

## Machine check

`readout_boundary_check.py` computes the two predicted sample complexities for
`N = 101`, `d = 25`, `k = 0`, `k' = 1`, `z = 1.96`, over `eta` in {1, 0.5, 0.1, 0.01}, and
simulates the variance of the mixture at `eta = 0.5` to confirm the formula.
