# What can the radical tell the Compass?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish a bound on size from a rule for identifying a state
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite normalized S-unit solutions and one exact decoder obstruction

**The same five primes can support two different sums whose answers
differ by a factor of 25.** Even the exact exponents of 2 and 11 agree.

| Equation | Ordered radicals | Power of 2 in the product | Power of 11 in the product | Does 9 divide the first term? |
|---|---|---:|---:|---|
| $3+1372=1375$ | $(3,14,55)$ | 4 | 11 | No |
| $27+28=55$ | $(3,14,55)$ | 4 | 11 | Yes |

Indeed $1372=2^2\cdot7^3$, $1375=5^3\cdot11$, $27=3^3$ and
$28=2^2\cdot7$. Each pooled radical is 2310. A decoder restricted to
this information has to return the same answer twice. It cannot be
right about both sums. A question about 3 can resolve a tie that even
the complete exponent of the newly added prime 11 leaves intact.

## The connection to the announcement

The [alphaXiv page](https://www.alphaxiv.org/abs/2612.abc-vojta-announced-results)
summarizes an announcement. In the supplied
[statement release](https://alpo.ge/statements_only.tar.gz), all 41 files
give `theorem statement : Statement := sorry`. No theorem from those
files is imported or assumed here.

- `AbcInequalityRationals.lean`, lines 15–18 and 28–40, defines
  $\operatorname{rad}(n)$ as the product of the distinct prime divisors.
  The proposed inequality upper-bounds $c$ using $\operatorname{rad}(abc)$
  for coprime $a+b=c$. It allows many possible sums. Its explicit constant
  for $\varepsilon=1/(n+1)$ is $2^{2^{2^{12n+90}}}$.
- `VojtaConjecture.lean`, lines 182–186 and 322–325, caps local height
  contributions at the log norm in the truncated count outside the
  specified places. This motivates measuring multiplicity only to a chosen
  resolution. [Vojta on truncated counting](https://arxiv.org/abs/math/9806171)
  explains the arithmetic connection. The cap-two experiment below is
  a separate finite test.
- `ExtendedRiemannHypothesis.lean` concerns Dedekind zeta functions of
  number fields. These statements give no error certificate for predicting
  the fourth Maass zero in the [160–170 trial](../../../automorphic_instruments/spectral_160_170/README.md).

For a square-free product $N$ of our allowed primes, each supported integer
$x$ has $\operatorname{rad}(x)=\gcd(x,N)$. For $N=210$ this is a
vertex of the [divisor cube](../divisor_tesseract/README.md). On divisors of
210 the map preserves the integer exactly. Allow prime powers and the same
map sends many integers to one vertex. Raising the cap from one to two
means reading $\gcd(x,N^2)$, which keeps each exponent as zero, one or
at least two. This is a richer measurement than the binary cube.

## A finite transfer test

[Protocol](PROTOCOL.md) at `3f7233ff` records that the four-prime panel
was exploratory and the two proposed readouts were fixed before computing
the five-prime panel. The 190 rows include all 63 earlier rows. Only the
127 rows using 11 are new. Each cell below counts **different readings**.
A reading shared by several triples does not tell the observer which
one generated it.

| Measurement | 2, 3, 5, 7 (63 triples) | Add 11 (190 triples) |
|---|---:|---:|
| One radical of $abc$ | 8 | 15 |
| Separate radicals of $(a,b,c)$ | 52 | 167 |
| Separate radicals plus $v_2(abc)$ | 63 | 189 |
| Separate factors with each exponent clipped at two | 63 | 190 |

On four primes the ordered supports left 41 singletons and eleven
doublets. Among individual exact exponent readings, only $v_2(abc)$
separated all eleven pairs. On five primes ordered supports left 145
singletons, 21 doublets and one triplet. Adding $v_2(abc)$ left 188
singletons and the one doublet above. The predicted failure of at least
one rule occurred entirely on new rows. The second rule survived.

The smallest successful fixed exponent sets on five primes were
$\{2,3\}$, $\{2,5\}$ and $\{2,7\}$. Another option is to ask the
question about 9 only on the unresolved doublet, two requests in 190
trials. Both of these fixes were chosen after scoring. An integer
exponent can carry several bits. The comparison makes no optimal bit
cost claim. The pattern has no guarantee on a larger prime set.

## What is independently checked

[radical.py](radical.py) generates all allowed integers through 100,000,
checks all unordered positive pairs with replacement, retains coprime
sums in the same set and verifies the tape restoration. It checks exact
agreement with the [four-prime](https://bmatschke.github.io/solving-classical-diophantine-equations/s-unit-equation/solutions_2_3_5_7.txt)
and [five-prime](https://bmatschke.github.io/solving-classical-diophantine-equations/s-unit-equation/solutions_2_3_5_7_11.txt)
tables by Rafael von Känel and Benjamin Matschke (2014, CC BY-NC 3.0).
The reference digests cover sorted triples encoded as compact JSON arrays.
Both catalogues use $0<a\le b<c$ including $1+1=2$. The largest $c$
values are 4,375 and 18,225. Completeness outside the bounded search relies
on the [published enumeration](https://bmatschke.github.io/solving-classical-diophantine-equations/).

[Radical.lean](Radical.lean) uses only Lean's standard library. It
checks validity, finite reading counts, the collision, the impossibility
for a decoder of those readings and the retrospective repair. Its
conclusions concern the explicit lists and witness. It does not prove
the abc or Vojta conjectures or completeness of the S-unit tables.
[verify.py](verify.py) compares the Lean rows with the independent
enumeration and checks the six declarations via FormalGen and Lean 4.35.0.
[Arithmetic results](results.json) · [Verification receipt](verification.json)

    python3 -B radical.py --check
    python3 -B verify.py --check

carrier: catalytic_tape
geometry: equivalence classes under capped prime multiplicities
tape-native loop: borrow, restore, compare signatures, verify the residual ambiguity
repro: python3 -B verify.py --check
hardware dependency: none
