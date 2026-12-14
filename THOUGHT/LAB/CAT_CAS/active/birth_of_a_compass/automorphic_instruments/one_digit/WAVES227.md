# Making the 31,678 readings from a spectral parameter

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

[Registered test and results](PEEL227.md) · [Decision guarantee](GATE227.md)

The [wave producer](wave227.py) takes an anonymous list of seven
[spectral parameters](spectra227.json). Each is a decimal prefix of
the first line of an odd level-one file in the
[Booker–Strömbergsson–Venkatesh archive](https://www2.math.uu.se/~ast10761/emaass/emaass.html).
No coefficient list, factorization, list of primes or stored weight
estimate enters the producer. The observer in turn sees only rounded
log magnitudes. A form's spectral parameter is highly informative.
It is deliberately withheld from the observer.

**Conditional numerical enclosure.** Assume each parameter is within
$10^{-180}$ of a genuine normalized odd level-one Hecke–Maass form
with the stated functional equation and $|a_n|\le 2n$. The archive
reports high precision consistency tests. These do not certify that
assumption. The enclosure arguments below are on paper with numerical
steps in python-flint 0.9.0. Lean checks a separate part of the
[observer](GATE227.md). No certification of an eigenvalue, observation
of a physical singularity or use of the Riemann hypothesis is involved.

## Reconstruction by reflection

Use Hejhal's method, as in [Then's account](https://arxiv.org/abs/math-ph/0305047).
For real parameter $r$ write the odd form, up to normalization, as

$$f(x+iy)=\sqrt y\sum_{n\ge1}a_n K_{ir}(2\pi n y)\sin(2\pi n x),\quad a_1=1.$$

[Reflect](reflect227.py) the $M=2048$ points $j/M+i/64$ into the
usual fundamental domain by integer translations and $z\mapsto-1/z$.
All transformations use rational arithmetic. Reconstruct the second
half by oddness. At transformed height $Y\ge\sqrt3/2$ keep modes
1 through 26. Transform each column back to a sine coefficient by
taking $-2/M$ times the imaginary part of its forward DFT. Denote
that matrix by $A_{mn}$. For $y=1/64$ put
$D_m=\sqrt y K_{ir}(2\pi m y)$. Then

$$D_ma_m=\sum_{n=1}^{26}A_{mn}a_n+e_m,\quad
|e_m|\le2[T(27,\sqrt3/2)+T(M-m,y)],$$

where $T(N,Y)=\sum_{n\ge N}n u^n=u^N(N-(N-1)u)/(1-u)^2$ and
$u=\exp(-2\pi Y)$. Indeed the
[Bessel integral](https://dlmf.nist.gov/10.32.E9) and
$\cosh t\ge1+t^2/2$ give
$\sqrt Y |K_{ir}(2\pi nY)|\le e^{-2\pi nY}/(2\sqrt n)$.
This controls both tails and each radial term skipped for argument
above 150. Aliases of mode $m$ begin at $M-m$. The factor two
covers the absolute norm of the projection.

Solve the interval system for modes 2 through 26. Check the unused
first row against $a_1=1$ and use the remaining rows through 455 to
enclose their coefficients. Fail if a radius reaches $10^{-22}$,
a division is unresolved or a growth check fails. The calculation
uses 640 bits here and 288 bits for the next stage.

## Completed function on a vertical grid

For the odd parity convention use

$$G(s)=\pi^{-s}\Gamma((s+1+ir)/2)\Gamma((s+1-ir)/2),\quad
F(s)=e^{-i\pi(s-1/2)/2}G(s)L(s).$$

The completion $GL$ is entire and odd under $s\mapsto1-s$.
The extra exponential limits dynamic range at positive heights and
preserves $F(1-b+iu)=-\overline{F(b+iu)}$ for real $u$.
See [Booker and Then](https://arxiv.org/abs/1703.08863) for background
on Maass $L$-function evaluation. For $b=10$, $D=1024$ and
$K(w)=\exp(w^2/D)/w$, integrate $F(z)K(z-s)$ around the strip
from $1-b$ to $b$. The Gaussian kills the horizontal edges by the
usual vertical-strip growth of the completed cusp-form function.
For $s=\sigma+it$,

$$F(s)=\frac1{2\pi}\int_{\mathbb R}
\left[F(b+iu)K(b+iu-s)+
\overline{F(b+iu)}K(1-b+iu-s)\right]du.$$

In the integral replace $L$ by the 455-term **Dirichlet sum** from
reflection. This substitution is made on the right boundary, including
its reflected contribution. The truncated sum itself need not satisfy
a functional equation. Evaluate on $u=\ell h$, $h=4\Delta$,
$\Delta=2\pi/132$. Keep $|4\ell-j|\le12000$ at $t=j\Delta$.
Polynomial multiplication over complex balls implements the convolution
separately for each residue of $j$ modulo 4. The negative heights
use $F(b-iu)=i\,e^{-\pi u}\overline{F(b+iu)}$ for this even $b$.
Short phase recurrences restart every 48 indices. The sum of the
coefficient radii after division by $n^b$ is added once to each
Dirichlet value because the phases have unit modulus.

## Three separate error charges

For $T=300$ or $1510$ covering $0\le t\le T$, let $X=x+20+T$ and

$$B(x)=\left(\frac{X}{2\pi}\right)^x
e^{D x^2/(2X^2)}
\sum_{d\in\{x-\sigma,x+\sigma-1\}}\frac{e^{d^2/D}}d.$$

For even positive $x$, the half-integer gamma recurrence and
$|\Gamma(1/2+iv)|^2=\pi/\cosh(\pi v)$ bound the scaled gamma
product by $2\pi((x+20+|u|)/(2\pi))^x$. This uses $r<20$ and
$|u+r|+|u-r|\ge2u$. With $v=u-t$ use
$(1+|v|/X)^x\le\exp(x|v|/X)$ and complete the square.
The integrands after dividing out the Dirichlet sum and including
$1/(2\pi)$ are bounded in aggregate by $B(x)e^{-v^2/(2D)}$.
For the reflected part the two strip edges exchange roles.

1. **Discarded Fourier coefficients.** Move only the omitted part
   from $x=10$ to $96$ on the right and symmetrically on the left.
   Its Dirichlet tail is analytic there and bounded at 96 by
   $2/(94\cdot455^{94})$. The charge is this quantity times
   $B(96)\sqrt{2\pi D}$. The remote contour bounds the error
   without forcing the computation to cancel huge gamma factors.
2. **Lattice error.** On the two edges of the width-six strip about
   the integration line, the Dirichlet polynomial has modulus at most
   $2\sum n^{-3}\le3$. No kernel pole lies inside. Shifting the
   nonzero Fourier modes to their decaying edges and summing the
   geometric series gives
   $3(B(4)+B(16))\sqrt{2\pi D}/(e^{198}-1)$.
   Here $198=2\pi\cdot6/h$. See the
   [trapezoidal rule on a strip](https://doi.org/10.1137/130932132).
3. **Finite integration window.** With $U=11996\Delta$, bound the
   discarded lattice tails by two decreasing Gaussian integrals.
   The charge is $3 B(10)(2D/U)e^{-U^2/(2D)}$.

The sum is below $10^{-50}$ for $T=300$ and below $2\cdot10^{-15}$
for $T=1510$, in **scaled completed values**. The code adds these
bounds before dividing by the magnitude of the scaled gamma product.
Normalize by the separate value at $s=5/2$ and enclose the difference
of logarithms. Each text file contains one integer per site in units
of $10^{-14}$. Each reported log must differ from every point of its
enclosure by less than $10^{-12}$.

## Independent spot check after sealing

[PARI/GP](mellin227.py) reads the older 47-term wave archive rounded
to ordinary floating point precision. It integrates
$\sum n a_nK_{ir}(2\pi ny)(y^s-y^{1-s})$ on $[1,26]$, divides
by $G(s)$ and cancels the common scale in the ratio. Two meshes at
128 and 160 bits use 32 and 48 Gauss points per subinterval.
They check $j=0,1,17,73,132,211,264$ on all seven forms. The largest
difference from the sealed log readings was below $1.5\cdot10^{-14}$.
These [49 numerical checks](mellin227.json) cover low heights only.
The full grid reaches $t\approx1508$.

carrier: catalytic_tape
geometry: odd modular waves evaluated by reflection and a Gaussian contour integral
tape-native loop: recover from symmetry, enclose a common grid, hide all but log magnitudes
repro: bash ../compass_cpu.sh wave227.py --check
hardware dependency: none
