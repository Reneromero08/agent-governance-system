# V26: Character-Structure Estimator Search

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-seventh pass; honest classical baseline and the character
  ladder
- **Claim ceiling:** measured operation counts and demonstrated reductions on
  small instances. The two reductions below are theorems (Rabin, and the
  phi(N) equivalence). The claim that no character beyond Jacobi is computable
  in `poly(log N)` is a structural argument, not a proof.

## 0. What was run

V25 established that the aligned objective costs `O(N^1.5)` samples and loses
to trial division. V26 asks the remaining question:

```text
can any character-based functional computable in poly(log N) from (N, a)
alone recover the order r, without factoring N?
```

Six parts:

```text
A  honest classical baseline with measured operation counts
B  which structure each algorithm uses
C  the character ladder (Jacobi, square roots, phi(N), higher-power symbols)
D  verification versus search for the order identity
E  the spectral budget against the measured baseline
F  where NFS actually overtakes rho
```

Operation counts are modular multiplications. Trial division and Fermat are
counted analytically from the factorization (their costs are deterministic);
rho and p-1 are measured.

## 1. The honest baseline is rho, not trial division and not NFS

```text
bits              N          trial       Fer      rho     p-1    NFS est
32       2343905033         45,502        93      823  17,441     81,786
40     501970889429        645,502     3,073      765  24,215    348,612
48  161176907875829     10,213,362   301,626    8,701  29,440  1,389,604
56 35760075950128633   149,463,466 5,256,535    4,605  34,480  4,481,578
```

Two things stand out.

First, **Fermat wins at 32 bits** (`93` ops). The primes are generated at equal
bit length, so `p` and `q` are close and `N = a^2 - b^2` factors almost
immediately. This is a real threat, not a toy: poorly chosen RSA moduli with
close factors fall to Fermat.

Second, **rho wins from 40 bits upward**, and it beats the NFS estimate at
every size tested. The NFS column is the `L[1/3]` law, not a measurement, and
its constant is punishing at small `N`.

### 1.1 The NFS crossover

```text
bits      NFS est      rho ~ sqrt(p)   NFS wins
32      9.727e+04         2.560e+02       False
64      1.547e+07         6.554e+04       False
96      6.408e+08         1.678e+07       False
128     1.352e+10         4.295e+09       False
160     1.872e+11         1.100e+12        True
256     1.115e+14         1.845e+19        True
```

NFS overtakes rho at roughly `160` bits. So "the bar is NFS" is true
asymptotically but false operationally for every instance this lab has ever
run. At the sizes in V19-V25 the bar is rho, and before that Fermat. Both sit
about `10^11` to `10^21` below the spectral method.

## 2. The character ladder is blocked at depth one

### C1: the Jacobi symbol is free

```text
N              Jacobi ops (38 bases)   log2 N
91                                139      6.5
851                               169      9.7
1909                              171     10.9
1046527                           160     20.0
1609564669                        177     30.6
```

The cost is flat while `log2 N` grows by a factor of `4.7`. That is
`O(log N)` per symbol, hence `poly(log N)`. Computing it never produced a
factor.

### C2: a square-root oracle alone factors N (Rabin)

```text
N       recovered   method
91              7   nontrivial-sqrt-of-one
77              7   nontrivial-sqrt-of-one
713            23   nontrivial-sqrt-of-one
2021           47   nontrivial-sqrt-of-one
10403         103   nontrivial-sqrt-of-one
```

Given an oracle that returns a square root of any quadratic residue, choose
random `x`, set `a = x^2 mod N`, ask for `y`. With probability `1/2`, `y` is not
`+-x`, and then `gcd(x - y, N)` is a factor. Five for five.

Since factoring also gives square roots (roots mod `p` and `q`, then CRT),

```text
square-root extraction  <=>  factoring
```

This is Rabin's theorem, and the direction that matters is demonstrated above.

### C3: phi(N) factors N in closed form

```text
N       phi(N)   recovered   true
91           72           7   7, 13
851         792          23   23, 37
1909       1804          23   23, 83
```

From `N` and `phi(N)`: `p + q = N - phi(N) + 1`, and `pq = N`, so `p, q` are
the roots of a quadratic. The discriminant is a perfect square on all
instances. Hence

```text
phi(N)  <=>  factoring
```

### C4: the k-th power symbol needs the factors to even be nontrivial

```text
N       k=2  k=3  k=4  k=5  k=7  k=11
91       Y    Y    Y    n    n    n
851      Y    Y    Y    n    n    Y
1909     Y    n    Y    n    n    Y
```

The symbol is nontrivial exactly when `gcd(k, p-1) > 1` or `gcd(k, q-1) > 1`.
Deciding nontriviality therefore requires `p-1` and `q-1`, which is the
factorization. And evaluating the symbol uses the exponent `phi(N)/k`, which
requires `phi(N)`.

So the higher-power rung has a circular dependency:

```text
symbol  ->  phi(N)  ->  p + q  ->  p, q
```

## 3. Why `k = 2` is the only free rung

Quadratic reciprocity computes `(a/N)` from `a` and `N` alone, with no
knowledge of the prime factors. That is a genuine accident of the quadratic
case, and it is why the Jacobi symbol is free.

There is no analogue for `k >= 3`. Cubic and quartic reciprocity live in the
ring of integers of `Q(zeta_k)`, and evaluating the symbol at a composite `N`
requires the factorization of the ideal `(N)` in that ring. For rational `N`
that means factoring `N`.

So the ladder is:

```text
rung 0   Jacobi symbol                 free, poly(log N), does not factor N
rung 1   Legendre symbol mod p         requires p
         equivalently, the QR bit      a square-root oracle, <=> factoring
rung k   k-th power symbol             requires phi(N) or p, q
```

There is one free rung, and it does not carry factorization information.

## 4. Verification versus search

```text
N        r   verify ops   search ops   search/verify
91      12            4           12             3.0
143     60            6           60            10.0
391     88            7           88            12.6
851    396            9          396            44.0
1909   902           10          902            90.2
2021   322            9          322            35.8
```

Given `r`, checking `a^r = 1 mod N` is `O(log r)`. Finding `r` costs `O(r)`.
The gap grows with `r`, reaching `90x` at `N=1909`.

The Ramanujan closed form `c_q(d) = mu(q/g) phi(q)/phi(q/g)` with
`g = gcd(q, d)` needs `q`. It is a verification identity, exactly as V23 found
for the Gauss sum: it confirms a candidate and cannot search for one.

## 5. The spectral method against the real baseline

```text
bits              N     M_min est      trial      rho    M_min/rho
32       2343905033     1.603e+14     45,502      823    1.947e+11
40     501970889429     5.473e+17    645,502      765    7.154e+14
48  161176907875829     3.454e+21 10,213,362    8,701    3.969e+17
56 35760075950128633    1.244e+25 149,463,466   4,605    2.702e+21
```

At 56 bits the aligned spectral method needs about `10^25` samples; rho needs
`4,605`. The ratio is `2.7e21`. This is not a close call, and it confirms that
V25's alignment result, while real, has no algorithmic value against a
competent classical baseline.

## 6. Which structure each algorithm uses

| Algorithm | Structure used | Character-computable without factoring |
|---|---|---|
| Trial division | divisibility only | none |
| Fermat | `N = a^2 - b^2` | none |
| Pollard rho | multiplication, birthday bound | none |
| Pollard p-1 | smoothness of `p-1` | requires `p-1` |
| ECM | smoothness of a random curve order | requires the curve order |
| QS / NFS | smoothness + ring / number field | none |
| Spectral period | periodicity of `x -> a^x` | requires `O(N^1.5)` samples |
| Jacobi | quadratic reciprocity | yes, free |
| QR bit / sqrt oracle | group structure | no, `<=> factoring` |
| `k`-th power symbol | full group structure | no, requires `phi(N)` |

Every algorithm in the list uses multiplicativity. None uses a character
functional that is both `poly(log N)`-computable and factor-revealing. The one
that is `poly(log N)`-computable, Jacobi, is factor-blind by construction.

## 7. Verdict

| Claim | Result |
|---|---|
| The honest baseline is NFS | **No at these sizes**, rho wins below ~160 bits |
| The honest baseline is trial division | **No**, rho and Fermat beat it |
| Jacobi is computable in `poly(log N)` | **Yes**, flat cost measured |
| Jacobi determines the factorization | **No**, never produced a factor |
| A square-root oracle factors N | **Yes**, 5/5, Rabin |
| `phi(N)` factors N | **Yes**, closed form |
| `k`-th power symbols are free for `k >= 3` | **No**, need `gcd(k, p-1)` and `phi(N)` |
| A `poly(log N)` character recovers `r` | **No known construction**; the ladder is circular |
| The spectral method beats rho | **No**, `10^11` to `10^21` worse |
| This is the character analogue of data processing | **Yes**, at the ladder level |

**The residuosity pattern does not determine `r` without factoring.** For the
natural character functionals the obstruction is theorem-level: the next rung
requires `phi(N)` or a square-root oracle, and both are provably equivalent to
factoring. The one free rung, Jacobi, is factor-blind.

This is the character-structure analogue of the data-processing bound, with an
important qualification: it is a statement about the *known ladder*, not a
proof that no clever `poly(log N)` functional exists. A proof of the latter
would be a proof that factoring is hard, which is open.

## 8. What this leaves

The character route now has a precise status:

```text
free rung:      Jacobi                     yes, factor-blind
first wall:     Legendre mod p / QR bit    <=> factoring (Rabin)
second wall:    k-th power symbol          <=> phi(N) <=> factoring
search/verify:  Gauss, Ramanujan           verify O(log r), search O(r)
```

So any future character-based estimator must do one of two things:

```text
1  compute a poly(log N) functional that is not a Dirichlet character mod N
   (a different algebraic object, not a residue symbol)
2  evaluate the Gauss period without knowing its index
   (a sublinear-index algorithm for a specific period family)
```

Option 1 is where a real theorem would live: it would have to leave the
character group entirely. Option 2 is the Gauss-period problem, and V23 already
showed the closed form needs the index.

Neither is a parameter search. Both are well-posed algebra questions, which is
the point V26 was meant to establish.

## 9. Reproduction

```text
python3 v26_character/exp_v26_character.py
```

Results in `v26_character/exp_v26_character_results.json`.

Notes on scope: QS and ECM are cited, not implemented; NFS is an `L[1/3]`
estimate, not a measurement. Trial division and Fermat counts are analytic.
Dixon was implemented and works at `N=91` but was too slow to be a useful data
point at these sizes, so it is not reported.
