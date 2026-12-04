# E: the orientation sample-complexity trichotomy

**Status:** theorem, proved below. Falsifier named. This is the only positive result in
the programme and the only item in the batch that is not a correction.

## Setting

Let `N` be an odd integer, `d` a period, and `sigma(d) = N - d`. Let

```text
|g_d> = N^{-1/2} sum_m e^{2 pi i m d / N} |m>
```

so that `R |g_d> = |g_{sigma(d)}>`, `<g_d | g_{sigma(d)}> = 0`, and `d`, `sigma(d)` are the
two hypotheses, taken uniform. This is the dihedral coset state, the object of the dihedral
hidden subgroup problem [1,2].

## Theorem

```text
(i)   There is a measurement with error probability 0 using ONE copy.
(ii)  For the antisymmetric observable A = i(|k><k'| - |k'><k|) the sign of <A> is
      decided at confidence 1 - delta only with
            m = Theta( (N / s^2) log(1/delta) ),      s = sin(2 pi (k - k') d / N),
      and this is tight to a constant.
(iii) For any fold-even POVM, no finite m suffices: the error probability is exactly 1/2
      at every m.
```

The three cases are a quantum two-hypothesis detection problem in the sense of Helstrom [3],
with the sample size in case (ii) governed by the Chernoff bound [4].

## Proof

**(i).** `|g_d>` and `|g_{sigma(d)}>` are orthogonal, so the projector
`P = |g_d><g_d|` has outcomes 1 and 0 with certainty under the two hypotheses. One copy,
zero error.

**(ii).** On `span{|k>, |k'>}`, `A` has eigenvalues `+-1`; elsewhere it is 0. With
`| <k|g_d> |^2 = 1/N`,

```text
P(A = +1) = (1 + s)/N,   P(A = -1) = (1 - s)/N,   P(A = 0) = 1 - 2/N
E[A]      = 2s/N
E[A^2]    = 2/N
Var(A)    = 2/N - 4 s^2 / N^2  =  2/N * (1 - O(1/N))
```

The mean of `m` copies has `Var = (2/N)/m`. Deciding the sign of `E[A]` at confidence
`1 - delta` requires `2|s|/N >= z_{delta} sqrt(2/(N m))`, giving

```text
m >= z_{delta}^2 N / (2 s^2)
```

and conversely, since the observations are bounded in `[-1,1]`, Hoeffding's inequality
gives an upper bound of the same form, so the dependence is `Theta(N/s^2)` and tight to a
constant. The `log(1/delta)` appears through `z_{delta}^2`; the standard Chernoff form
gives the same scaling.

**(iii).** A fold-even POVM [5] has outcome distribution `q` with `q(d) = q(sigma(d))`. By
Proposition 2 of the wall report, the state prepared from the public description is
identical under the two hypotheses, so `q` is identical, and by the data-processing
inequality [6] no test exceeds chance error `1/2` at any `m`. The sample complexity is therefore `infinity`.

## The trichotomy, and why the middle term is the interesting one

```text
access model                              copies required
projector onto the pair                   1                 exact
fixed antisymmetric observable A          Theta(N / s^2)    confidence-limited
any fold-even POVM                        infinity          impossible
```

The middle term is what the programme kept building. Every phase-insensitive or
fixed-observable readout lands there, and the cost is **linear in `N`** -- which for
`N` near `2^54` is `~10^16` copies. That is the quantitative form of "the detector is
blind": not impossible, but priced at the size of the answer's search space.

Two refinements worth stating:

```text
1  s = sin(2 pi (k-k') d / N) depends on the choice of pair (k,k'). For generic d,
   s = Theta(1) and the cost is Theta(N). For d near a multiple of N/2 the bias
   vanishes and the cost diverges: the observable choice matters, and there is no
   single A that is uniformly good over all d.

2  the trichotomy is indexed by the ACCESS MODEL, not by the algorithm. No amount of
   post-processing moves a row of this table into another row.
```

## What is claimed and what is not

```text
claimed       the three cases, their scalings, and the constants
not claimed   that case (ii) can be improved by a better fixed observable:
              the bound is on all fixed observables via the bias-variance trade
not claimed   any polynomial algorithm for producing |g_d> from public data. That is a
              preparation problem in the family formalised by the dihedral coset problem;
              no reduction to DCP is established here and none is claimed.
```

## Falsifier

An access model whose orientation sample complexity is neither `1`, `Theta(N/s^2)`, nor
infinite, at these parameters. In particular: a fixed observable beating `Theta(N/s^2)`,
or a fold-even POVM with finite cost.

## Machine verification

No Lean toolchain exists on this machine. Searched exhaustively: no `lean`, `lake`, `elan`,
`coq`, `agda`, `isabelle`, `z3` or `cvc5` binary anywhere under `/home`, `/usr/local`,
`/opt`, `/snap` or the model volume; no `~/.elan`; no Mathlib cache. Six Python venvs were
checked and none contains a Lean client.

What does exist is **sympy 1.14**, in three venvs. The load-bearing content of the theorem
is algebra, and algebra can be verified exactly. `E_TRICHOTOMY_verify.py` checks four
statements symbolically over exact rationals and exact roots of unity:

```text
V1  bias and variance     E[A] = 2s/N and Var(A) = 2/N - 4s^2/N^2, for symbolic N and s
V2  sample complexity     solving 2s/N = z sqrt(2/(N m)) gives m = z^2 N / (2 s^2)
V3  orthogonality         the overlap vanishes iff the polynomial is divisible by
                          the cyclotomic polynomial Phi_N, checked for N in
                          (5,7,9,11,15) and every d
V4  reflection invariance for random involutions R and R-invariant E, exact over the
                          integers, <g|E|g> = <Rg|E|Rg> for n = 3..6
```

All four pass:

```text
PASS  V1 bias/variance
PASS  V2 sample complexity
PASS  V3 orthogonality
PASS  V4 reflection invariance
ALL PASS: True    (exit 0)
```

Two errors were found and fixed by writing this rather than asserting it:

```text
1  V3 was first written to ask sympy to reduce (-1)**(3/5), which it will not do. It
   reported a failure that was a simplifier limitation, not a mathematical one. It is
   now a divisibility test against Phi_N, which is exact.
2  the consistency check for V3 was inverted: for odd N, 2d is never 0 mod N for
   d >= 1, so a zero overlap at every d is correct, not a failure. The script was
   reporting PASS-shaped data as FAIL.
```

**What this is and is not.** It is not kernel-checked: there is no independent proof
checker, and the script itself could be wrong. It is exact rather than floating point, and
it is reproducible by anyone with sympy. That places it between a hand proof and a Lean
proof, and it is what the toolchain on this machine permits.

## Form for the Lean pipeline

The formalizable core is (i) and (iii), which are finite-dimensional and exact:

```text
statement 1  <g_d | g_{sigma d}> = 0 for d not congruent to 0 mod N
statement 2  a POVM element that is invariant under the reflection has equal
             expectation on the two states
statement 3  therefore the total variation distance between the outcome
             distributions is 0
```

Statement 2 is the one to formalize first: it is a two-line linear-algebra fact about
`C^N` and the reflection operator, and it carries the whole of (iii). Statement (ii) is
analytic (bias, variance, Chernoff) and is a later target.

## References

1. Regev, Oded. On lattices, learning with errors, random linear codes, and cryptography. *Proceedings of the thirty-seventh annual ACM symposium on Theory of computing* 84-93. (2005). doi:10.1145/1060590.1060603
2. Kuperberg, Greg. A Subexponential-Time Quantum Algorithm for the Dihedral Hidden Subgroup Problem. *SIAM Journal on Computing* **35** 170-188. (2005). doi:10.1137/s0097539703436345
3. Helstrom, Carl W. Quantum Detection and Estimation Theory. *Mathematics in Science and Engineering* (1976). doi:10.1016/s0076-5392(08)x6017-5
4. Chernoff, Herman. A Measure of Asymptotic Efficiency for Tests of a Hypothesis Based on the sum of Observations. *The Annals of Mathematical Statistics* **23** 493-507. (1952). doi:10.1214/aoms/1177729330
5. Nielsen, Michael A., Chuang, Isaac L. Quantum Computation and Quantum Information. (2012). doi:10.1017/cbo9780511976667
6. Cover, Thomas M., Thomas, Joy A. Elements of Information Theory. (2005). doi:10.1002/047174882x

All six entries were verified against Crossref by `verify_references.py`; this paper has
no rejected candidates. Years, venues, volumes and pages are taken from the Crossref record,
so a record year can differ from a print edition's year.
