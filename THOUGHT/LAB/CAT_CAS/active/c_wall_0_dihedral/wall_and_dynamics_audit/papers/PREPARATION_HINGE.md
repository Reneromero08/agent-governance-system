# The preparation hinge: a trichotomy

The Wall's load-bearing proposition is about preparation: a state prepared as a function
of the public description cannot carry the quantity the readout excludes. This note maps
that hinge into three cases and shows there is no fourth.

## Setup

```text
N odd, d in Z_N, sigma(d) = N - d
|g_d> = N^{-1/2} sum_m e^{2 pi i m d / N} |m>
R |m> = |N - m>, so R |g_d> = |g_{sigma(d)}>
orientation observable A = i(|k><k'| - |k'><k|)
```

A preparation is a CPTP map `Lambda` from a public classical register `X` to the
N-dimensional state. `X` is a random variable whose distribution may depend on `d`.
`Lambda` is **fold-even** if it commutes with `R`:

```text
R Lambda(x) R^dagger = Lambda(Rx)   for every x
```

## Case 1: fold-even public data

If the distribution of `X` is `R`-invariant, then

```text
rho = sum_x p(x) Lambda(x)
R rho R^dagger = sum_x p(x) R Lambda(x) R^dagger
              = sum_x p(x) Lambda(Rx)
              = sum_x p(Rx) Lambda(x)
              = rho
```

so the prepared state is `R`-invariant. An `R`-invariant state has zero expectation for
every fold-odd observable, in particular for `A`, at every copy count. This is
Proposition 2 of the Wall report for this class, and it is information-theoretic. No
instrument, algorithm, simulation or sensitivity improvement escapes it.

## Case 2: orientation-carrying public data, efficiently readable

If the distribution of `X` is not `R`-invariant and the orientation can be read from `X`,
the problem is classical. A test on `X` distinguishes `d` from `sigma(d)` with advantage,
and the quantum state adds nothing. There is no Wall here; there is a classical
distinguisher.

## Case 3: orientation-carrying public data, computationally hidden

If `X` is not `R`-invariant but the orientation cannot be extracted efficiently, the data
carries the orientation and hides it. This is the dihedral coset family. The obstruction
here is computational, not information-theoretic: a preparation that computes the phase
`m -> e^{2 pi i m d / N}` from `X` would invert the hiding function. That is the open
problem, and the DCP family is its formal home.

## Why there is no fourth case

`X` is either `R`-invariant or not. If it is, case 1. If it is not, the orientation is
either efficiently readable from `X` or not: case 2 or case 3. The three cases exhaust
the possibilities.

## What this changes

The Wall's preparation proposition is not one statement but a boundary between an
information-theoretic wall (case 1) and a computational assumption (case 3). The report's
language -- "not escaped by any instrument, algorithm, simulation, or improvement in
sensitivity" -- is correct for case 1. It does not apply to case 3, where the orientation
is present in the data and the obstruction is computational. This is why Shor does not
cross the Wall: the period `r = ord_N(a)` is orientation-free, so Shor's public data is
case 1.

## What is not claimed

```text
no proof that case 3 is hard; that is the DCP assumption
no construction of |g_d> from public data
no reduction from DCP to the preparation problem; the relation is a family
resemblance, not a reduction
```

## Machine check

`preparation_hinge_check.py` verifies the fold-even lemma on the state space for
`N = 5, 7, 9`:

```text
1  build R and the orientation observable A
2  draw random R-commuting unitaries U and random R-invariant distributions
3  check R (U |x><x| U^dagger) R^dagger equals the state, and <A> = 0
4  draw a non-commuting U and show <A> can be nonzero
```

The check is a sanity check on the algebra, not a proof of the trichotomy. The
trichotomy is the case split above; the check confirms that the fold-even condition is
the one that kills the orientation observable.
