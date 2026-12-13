# Which Fourier modes can matter to a gas measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fold196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [numerical intervention](BAND196.md) suggests that dropping
weights 41, 43 and 47 barely affects gas ratios after fitting
the spectral parameter. Here is a sufficient bound for a
different, idealized observer. It uses exact input quantities
and the modular reflection law.

**Claim.** Consider a normalized odd level-one Hecke–Maass
state with $196\le r\le198$. Take $\sigma=\Re s$ in
$\{5/2,7/2,9/2\}$ and $|\Im s|\le100$. Use the exact parameter
$r$ and exact weights on primes through 31. Reconstruct the
coefficients through term 36 by the Hecke recurrence and
integrate those terms on $y\ge1$ with the reflected kernel.
The resulting ratio approximates $L(s)/L(5/2)$ with relative
error below $2\cdot10^{-7}$, uniformly on those three segments.

This result controls deleting terms from the folded integral.
The parameter is significant extra information. It was inferred
from twelve rounded inputs in the [experiment](TRANSFER196.md).
The bound alone says nothing about how to find it or how many
primes are necessary.

## Fold before truncating

Write $c_1=1$ and $c_n$ for the Fourier–Hecke weights in
[Hartnoll and Yang, sections 3 and 6](https://arxiv.org/html/2502.02661v2).
Assume the classical bounds $|c_p|\le\sqrt p+1/\sqrt p$ and
the usual Euler factors. For each prime the two local roots
have magnitudes at most $\sqrt p$. At $p^k$ the coefficient
is a sum of $k+1$ products of $k$ roots. Thus
$|c_n|\le\sqrt n\,\tau(n)\le2n$, where $\tau$ counts divisors.
Prime weights up to 31 determine every $c_n$ for $n<37$.

Define $R(y)=\sqrt y\sum_{n\ge1}n c_n K_{ir}(2\pi n y)$.
The normal derivative of the modular eigenfunction at $x=0$
is proportional to $R$. Inversion $z\mapsto-1/z$ has normal
derivative $-1/y^2$ there, so $R(1/y)=-y^2 R(y)$. By the
[Bessel Mellin integral](https://dlmf.nist.gov/10.43#E19)
and this change of variables,

$$
L(s)=C(s)\int_1^\infty e^{\pi r/2}R(y)
                 (y^{s-1/2}-y^{1/2-s})\,dy,
\quad
C(s)=\frac{4\pi^{s+1}e^{-\pi r/2}}
{\Gamma((s+1+ir)/2)\Gamma((s+1-ir)/2)}.
$$

The unfolded sum and integral interchange absolutely here.
For fixed $r$ use $|K_{ir}(x)|\le K_0(x)$ and
$\sum |c_n|n^{-\sigma}<\infty$. The truncation is made only
after this folding step. For arbitrary independent weights
the inversion identity need not hold. This is precisely where
the [independent product model](COMPLEX194.md) and the modular
model part ways.

## Exponential suppression

In the [integral representation](https://dlmf.nist.gov/10.32#E9)
write $K_{ir}(x)$ as half the integral of
$\exp(-x\cosh t+irt)$ over the real line. Shift to
$t+i(\pi/2-\delta)$ for $0<\delta<1$. On the joining vertical
segments the real decay is at least that from
$x\cosh(\Re t)\sin\delta$, so the segments vanish. Taking
absolute values and using $\cosh t\ge1+t^2/2$ gives

$$e^{\pi r/2}|K_{ir}(x)|
\le e^{r\delta}K_0(x\sin\delta)
\le \sqrt{\frac{\pi}{2x\sin\delta}}\,
  \exp(r\delta-x\sin\delta).$$

Take $a<2\pi\sin\delta$. Put $y=e^u$ and use $e^u\ge1+u$.
The absolute difference of the two powers in the integrand
is bounded by $2y^{\sigma-1/2}$. With $|c_n|\le2n$, bounding
the square-root prefactor at $y=1$ and integrating in $u$
bounds the contribution of term $n$ before $C(s)$ by

$$ F_n=\frac{4n^2}{an-11/2}\sqrt{\frac{\pi}{2an}}
                     \exp(198\delta-an),\qquad an>11/2. $$

For $n\ge N$ the majorants decrease at least geometrically,
$F_{n+1}/F_n\le q=(1+1/N)^2 e^{-a}$. When $N=37$ or $41$,
$|c_N|<7$ improves the first term by a factor $b_N=7/(2N)$.
Otherwise take $b_N=1$. The tail is bounded by
$F_N(b_N+q/(1-q))$.

## Controlling the normalization

Write $b=(r+\Im s)/2$, $c=(r-\Im s)/2$. Both are at least
48, their product is at least 7104 and their sum is $r$.
By the [gamma product](https://dlmf.nist.gov/5.8#E3),
$|\Gamma(x+iv)|/\Gamma(x)$ increases with positive $x$ at
fixed nonzero $v$. Compare with the [half-integer and
integer lines](https://dlmf.nist.gov/5.4#E4) and use
$\Gamma(1+iv)=iv\Gamma(iv)$. In particular the ratios there
are $1/\sqrt{\cosh\pi v}$ and
$\sqrt{\pi v/\sinh\pi v}$, respectively.

For an exponential variable of mean one, Jensen's inequality
applied to its powers $-1/4$ and $5/4$ gives
$\Gamma(3/4)\ge1$ and $\Gamma(9/4)\ge1$. Hence
$\Gamma(5/4)\ge4/5$. For $v\ge48$,
$\cosh(\pi v)\le.51e^{\pi v}$ and $\sinh(\pi v)\le e^{\pi v}/2$.
Let $B=4\pi^{7/2}$. Using the recurrence once, once and twice
on the three lines gives the following upper bounds on $|C|$.

| $\sigma$ | Bound | Numerical ceiling |
|---|---|---:|
| $5/2$ | $.51 B/(bc)$ | .01581 |
| $7/2$ | $\pi B/((4/5)^2 bc\,2\pi\sqrt{bc})$ | .000529 |
| $9/2$ | $.51\pi^2 B/(bc)^2$ | .000023 |

In the middle row the comparison is at $x=1$ after one
recurrence leaves $5/4$. In the other two it is at $x=1/2$
after the remaining argument has real part $3/4$. All three
are below .016.

## Passing to a ratio

The local roots give $|1/L(s)|\le\prod_p(1+p^{-2})(1+p^{-3})
\le\zeta(2)\zeta(3)<2$. The last comparison uses ten terms
of each series and integral upper bounds. Set
$e=2(.016)F_N(b_N+q/(1-q))$. This bounds the relative error
in each $L$ value separately. The denominator stays nonzero
and the relative error in the ratio is at most $2e/(1-e)$.

| Weights through | Retain terms through | $N$ | $\delta$ | $a$ | Relative error below |
|---:|---:|---:|---:|---:|---:|
| 31 | 36 | 37 | .55 | 3.28 | $2\cdot10^{-7}$ |
| 37 | 40 | 41 | .69 | 3.99 | $10^{-12}$ |
| 47 | 47 | 48 | .85 | 4.71 | $10^{-24}$ |

[The calculation](fold196.py) uses $3.141<\pi<22/7$, a
degree-seven alternating lower bound for sine, reciprocal
positive Taylor sums through degree 159 to bound $e^{-x}$
from above, and integer square roots rounded outward. The
[receipt](t196_fold.json) stores exact thresholds and approximate
displays. [Lean](Fold.lean) and FormalGen checked the geometric
majorant and quotient inequalities. The contour shift, Mellin
identity, special-function estimates and applicability to an
exact state are arguments on this page.

The table does not bound the errors in the collocation
solutions, the estimated $r$, the supplied six-place readings,
the numerical quadrature or the quantized wave. The first row uses **eleven
prime weights through the prime 31**. No lower bound on that number is claimed.

carrier: catalytic_tape
geometry: a shifted Bessel contour for the tail of the reflected Mellin integral
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B fold196.py --check
hardware dependency: none
