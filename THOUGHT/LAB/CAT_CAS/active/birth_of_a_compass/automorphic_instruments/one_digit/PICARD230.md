# Recovering Gaussian prime weights from an odd Picard wave

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention

**On six held-out spectral levels, all 18 forecasts from a reconstructed
Hecke branch landed within .03 of the independent even-sector intervals.**
The same eight-reading algorithm missed all 18 when handed the pure odd
signal. It expects a single Euler product. The physical odd combination
subtracts two branches.

![The odd wave and worst errors by input on each of six levels](PICARD230.png)

The strongest conclusion is about **what can survive a change of
representation**. An odd wave gives access to a pair of prime weights.
Exchanging the two Hecke branches leaves its normalized coefficients and
every odd magnitude unchanged. A convention orders the recovered pair.
To learn which branch another observer was handed, we need data that
change under that exchange. The [two-height experiment](CLOCKS230.md)
makes exactly that distinction.

### What was tested

The scalar Gaussian example in [De Clerck, Hartnoll and Yang, section 5,
equations 87–93](https://arxiv.org/pdf/2507.08788#page=21) separates
the reflection-odd wave from the two underlying Hecke forms. This is
the weight-zero Picard case in their five-dimensional near-singularity
model. We measured the angular gas of a lift at $n=12,\ \Re s=6$.
The [scaling representation](https://arxiv.org/pdf/2507.08788#page=18)
involves the critical axis $\Re s=1$. No data here measure a black hole
or reconstruct that axis.

* **14ce5a89** locked [the protocol](PICARD_PLAN230.md) and both solvers.
  From [Aurich, Steiner and Then, Table 1](https://arxiv.org/pdf/gr-qc/0404020#page=18)
  the G mode at 17.45131992 served only as a pilot. The remaining six
  entries, in table order, made the test set.
* **da768be6** sealed [the readings](picard230.json). **df3bcae4** sealed
  [the estimates](predict230.json) before opening any held-out cosine
  reference. Each estimate used one transcript, without the seed,
  the other branch, the gain or any even-sector coefficients.
* **90404f64** recorded the [reference boxes and decisions](grade230.json)
  and [numerical audit](audit230.json). The later [timing comparison](CLOCKS230.md)
  uses the same six levels retrospectively and a fresh 48-product panel.

| Input and rule | Hits out of 18 | Worst absolute error, rounded up |
|---|---:|---:|
| Primary branch, original eight | 18 | .005511 |
| Primary, positive 9.5 ppm pattern | 18 | .007550 |
| Primary, negative 9.5 ppm pattern | 18 | .006980 |
| Conjugate, reverse split labels | 18 | .007358 |
| Primary, original short four | 8 | .205550 |
| Pure odd difference, original eight | 0 | 3.703062 |

The counts are weights, three per level. Reusing levels in different
conditions adds no independent modes. A hit requires the entire reference
interval within .03. A miss requires its closest point farther than .03.
There were no undecided scores. The odd control tests this particular
decoder. It does not exclude recovering unordered weights from other
statistics of the wave.

For the [Figure 4 example](https://arxiv.org/pdf/2507.08788#page=25)
at 25.72392169, the eight magnitudes predicted
$(1.351396,\ .629040,\ -1.697828)$ for $1+i,2+i,2-i$.
The independent interval midpoints were $(1.350825,\ .630392,\ -1.703057)$.
The figure above is our numerical slice at height one, normalized
by its maximum absolute amplitude on the plotted quarter torus.

### How the odd wave supplies a branch

Write $\nu=2+i$, $a=c_\nu$, $b=c_{\bar\nu}$, $A=(a-b)/2$ and fix
$A>0$. Following [Appendix C](https://arxiv.org/pdf/2507.08788#page=36),
normalize the odd coefficients to $g_\nu=1$, so
$g_\mu=(c_\mu-c_{\bar\mu})/(2A)$. The prime-square and mixed-product
recurrences give $g_{\nu^2}=a+b$ and $g_{5\nu}=1+ab$. Hence

$$ A^2=1-g_{5\nu}+g_{\nu^2}^2/4,\qquad
D_\mu=\tfrac12(g_{\nu\mu}+g_{\nu\bar\mu}+g_{\mu/\nu}+g_{\bar\mu/\nu}). $$

Use zero for nonintegral subscripts. The divisor terms make the
translated products valid even for multiples of $\nu$. The two
coefficient lists are $D_\mu\pm A g_\mu$. Reversing the exchange
changes the signs of both the original difference and $A$. The
smallest lower bound for $|a-b|$ exceeded 1.903. At .03 tolerance no
single ordered estimate can cover both assignments.

The [odd solver](picard230.py) fits an antisymmetric sine basis
through radius 17 on two triangular grids of width 44, at heights
.52 and .61. It folds samples by translations and inversion, takes
one linearized spectral correction and checks two other heights.
The Bessel table interpolates scaled values computed with 128-bit
ball arithmetic. A separate sine transform at two heights extends
the coefficients through the translated disk, selecting the stronger
radial response in each mode.

The [producer](produce230.py) then sums
$\sum c_\mu e^{-12i\arg\mu}|\mu|^{-6-it}$ directly over 3,626
Gaussian integers modulo units through radius 68. The common gain
on level $j$ is $2^{j-3}$ for $1\le j\le6$. It also sums the other
lift and the pure odd part $Ag$. The [observer](predict230.py) uses
the [unchanged decoder](angular229.py) from 60f45422. Eight counts
only the angular magnitudes supplied to the decoder. Constructing
them takes many spatial samples. The producer already knows enough
to construct the branch, so this experiment tests transfer through
a compressed representation.

### Independent reference and conditions

Assume a paired, normalized, unramified cuspidal Hecke family with
real local weights in $[-2,2]$ and spectral parameter within
$\delta=10^{-7}$ of the printed seed $r_0$. These assumptions imply
$|c_\mu|\le\tau(\mu)$ by the prime-power recurrence. The grade does
not establish existence, uniqueness or the local bound. The two
computations share the printed seeds, model assumptions and Bessel
library. They share no numerical mode fits or wave samples.

The [even solver](even230.py) uses only a cosine basis, $D_1=1$ and
one inversion per point at heights .571 and .642 on two triangular
grids of width 21. It encloses $d=D_{1+i},m=D_\nu,v=D_{\nu^2}$.
The independent targets are $d$ and $m\pm\sqrt{1+v-m^2}$.
The square comes from $2v=a^2+b^2-2$. All six radicands exclude zero.

For the radius-22 cosine matrix $M(r)$ a floating least-squares
solve only proposes rows $L$. Recompute the action of those rows
in 144-bit balls. For coefficient $j$ center at $-(LM)_{j1}$ and
include the following errors, with $M,M'$ evaluated at $r_0$.

* Sum $|(LM)_{jk}-\delta_{jk}|\tau(k)$ over all retained $k\ne1$.
* Add $\delta\sum_k|(LM')_{jk}|\tau(k)$ and the Cauchy remainder
  $\delta^2/(1-\delta)\sum_k(|L|E)_{jk}\tau(k)$ over all columns.
* Multiply the omitted spatial tail per equation by the absolute
  row sum. In $m<|\mu|\le m+1$ at most $(2m+3)^2$ lattice points
  occur and $\tau(\mu)\le4|\mu|$ by divisor pairing. At either
  height $y\in[.571,2]$, the integral bound for $y|K_{ir}(2\pi
  |\mu|y)|$ is at most $e^{-2\pi m\cdot.571}$ for $m\ge22$.
  Include both images, the fixed scaling and the geometric majorant
  starting at $m=22$.

For the radial envelope at argument $z>0$, shift the full-line
integral for $K_{i(r_0+u)}$ by $i\theta$ with $\theta=\arctan(r_0/z)$.
For $|u|\le1$ use $\cosh t\ge1+t^2/2$ and integrate the Gaussian
with its linear term. With $b=z\cos\theta$ this gives

$$ E_z=e^{\pi r_0/2} y e^{(1-r_0)\theta-b+1/(2b)}
\sqrt{\pi/(2b)}. $$

Combine these envelopes with the absolute cosine factors for $E$.
Evaluating at $u=i2^{-46}=ih$ encloses the constant and derivative
by the real part and imaginary part divided by $h$, each enlarged by
$E_z h^2/(1-h^2)$ using real Taylor coefficients.

### What could still fail

The [second grid](audit230.py) changes the basis radius to 18, grid
width to 47, both fitting heights and the Fourier extension. At fixed
radius the largest log change was at most $1.1\,10^{-14}$.
Extending to radius 84 changed lift logs by at most $2.85\,10^{-10}$
and odd logs by at most $2.11\,10^{-8}$. The 4,896 multiplicativity
checks per mode had maximum residual at most $1.94\,10^{-13}$.
These are consistency tests. They cannot certify the odd solve.

For the ideal lift, set $N(u)=|u|^2$ and
$T(L)=\sum_{N(u)>L}N(u)^{-3}$ modulo units. Split the divisor
convolution into two large norms or one small norm to bound the
absolute tail beyond radius $R$ by

$$ T(R)^2+2\sum_{N(u)\le R}N(u)^{-3}T(\lfloor R^2/N(u)\rfloor). $$

The square cutoff 400 adds at most $1/(2\cdot400^4)$ to each $T$.
The product lower bound is $|L_n|\ge T(0)^{-2}$. At radius 68 this
gives an ideal log error below $2.083\,10^{-7}$ under the coefficient
assumption. This relative bound applies to the branches. Cancellation
in their difference requires a separate lower bound.

See [replay and formal scope](CLOCKS230.md#replay). The next independent
target is to enclose the odd reconstruction itself or challenge the
same coefficient intervals with external wave samples.

carrier: catalytic_tape
geometry: reflection parity and translation at a split prime of the Gaussian integers
tape-native loop: solve the odd sector, seal the readings and estimates, then grade from an even inversion
repro: bash ../compass_cpu.sh verify230.py --check
hardware dependency: none
