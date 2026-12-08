# Track B no-go: DCP is the readout door, not the preparation door

The goal names the dihedral HSP or the specific DCP as the theoretical door. That is the
**readout** door. A DCP algorithm consumes a state that already carries the orientation;
it does not prepare that state from public data. The Wall's load-bearing hinge is the
public preparation `P`. A polynomial DCP algorithm would make the recovery free, not the
preparation. This note records the correction and the no-go in the defined public-data
model.

## Model

```text
N odd, d in Z_N, sigma(d) = N - d
|g_d> = N^{-1/2} sum_m e^{2 pi i m d / N} |m>
f       a public bijection; X = f(d)
P       given X, prepare |g_d>
DCP     given |g_d>, recover d
```

## Candidate map

Every candidate falls into one of three cases by the invertibility of `f`.

```text
f poly-invertible      a poly algorithm computes d from X, then prepares |g_d>.
                       The orientation is efficiently readable: case 2. A poly
                       preparation exists, but the wall is not crossed because
                       the orientation was never hidden.

f quantum-hard         no poly inversion known. P is open. A candidate would have
                       to invert a quantum-hard f or prepare the state without
                       inverting it. None is in the survey.

f fold-even public     case 1. A fold-even preparation cannot carry orientation
                       (DPI, proved). No candidate.
```

The dihedral-HSP/DCP algorithms are in none of these as preparation algorithms. They
start from a state that already carries the orientation.

## The no-gos

### Case 1: fold-even public data

If the public distribution is `R`-invariant, the prepared state is `R`-invariant and
every fold-odd observable has zero expectation, at every copy count. This is
Proposition 2 of the Wall report and the fold-even lemma in `PREPARATION_HINGE.md`.
No instrument, algorithm or sensitivity improvement escapes it.

### Classical-query model

A machine with `q` classical queries to a random permutation `f` has a state supported on
at most `q + 1` basis states; each has overlap `1/sqrt(N)` with `|g_d>`, so the overlap is
at most `(q + 1)/sqrt(N)`. Constant success needs `q = Omega(sqrt(N))`, or inversion of
`f`. The finite check at `N = 5, 7` confirms the overlap exactly `1/N` and the
`ceil(N/2)` query count:

```text
N=5: norm err 1.11e-16, overlap err 2.78e-17, q=3 -> bound 0.600
N=7: norm err 3.33e-16, overlap err 2.78e-17, q=4 -> bound 0.571
PASS
```

### A DCP oracle does not help

The stated oracle "on `|g_d>`, return `d`; undefined otherwise" is ill-posed. The unitary
extension is the public Fourier-basis CNOT; the measurement extension succeeds with
probability equal to the preparation overlap. In neither extension does the oracle
prepare the state. See `PREPARATION_VS_DCP.md`.

## Candidate survey

```text
Kuperberg sieve            recovers d from the state; 2^{O(sqrt(log N))};
                           does not prepare the state.
Gauss-sum sign             the orientation is the sign of a Gauss sum; the
                           fold-even public data has the sign absent; no candidate.
Lattice / LLL              the public lattice is fold-even; no orientation; no candidate.
Quantum walk on cosets     needs the state; no preparation.
Discrete log (Shor)        f = a^d is poly-invertible by a quantum computer; the
                           orientation is case 2, not hidden; not a crossing.
Poly DCP algorithm         makes recovery free; the state still has to be prepared;
                           not a crossing.
```

No candidate in the public-data model survives the case-1 theorem or the query bound.
The one candidate that does prepare, discrete log, is case 2 and was never walled.

## What this changes

```text
1  the theoretical door is P, not DCP. A poly DCP algorithm is not a crossing.
2  the public-data model has a no-go: case 1, the classical-query bound, and the
   oracle ill-posedness. The full quantum-query P problem is open.
3  the only open route to a crossing is a non-public physical preparation
   (Track A), or a quantum-query algorithm for P.
```

## Disposition

```text
Track B, public-data model   no-go; no candidate
Track B, quantum-query P     open; no candidate
Track B, DCP/HSP             readout door; a poly algorithm does not cross the
                             preparation hinge
Track A, physical phase      pre-registered; blocked on probe, scope and authority
```

## Claim ledger

| claim | level | basis |
|---|---|---|
| DCP is the readout door, not the preparation door | proof | DCP's input is the state; P's input is X |
| a poly DCP algorithm does not prepare the state | proof | the oracle is ill-posed; both extensions need the state |
| case 1 has no preparation | proof | DPI / fold-even lemma |
| the classical-query model needs Omega(sqrt(N)) | proof sketch + finite check | overlap `(q+1)/sqrt(N)`; `N=5,7` pass |
| no candidate in the public-data model | survey + no-gos | the five candidates above |
| a quantum-query P algorithm exists | open | no candidate; not claimed |
| a physical hidden phase exists | open | Track A, blocked |
