# Recovering 38 prime weights from one grid of gas magnitudes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_filter224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**One set of 31,678 magnitude readings suffices to recover all
38 real prime weights through 163 to within .03**, assuming
the product, local-root and measurement bounds below.
The same instrument works for an infinite product in this
class. It needs no previously known weight. This is an
existence bound for one design. Smaller grids may work.

On this same grid the [best possible worst-case error](BRACKETS224.md)
is at least .012458 in the stated Euler-product class. The
constructed observer comes within a factor of 2.4 of that bound.

![A bound and a simulation for each coefficient](SHARED_LOG.png)

### What changed?

In the [previous experiment](PREFLIGHT224.md) the numerator
lay in $\Re s\ge 2.5$. Even the entire allowed half-plane
cannot always distinguish two values of one free weight at
37 to the required accuracy. The new observer buys a
different set of measurements at $\Re s=1.4$. The denominator
remains at 2.5.

Taking a log magnitude turns the product into a sum of
cosines. Each missing factor now has to repeat its own
frequency pattern at all sites. A weighted projection onto
$\log p$ largely cancels the other frequencies, including
the unknown normalization. The [single-reading gate](SIGMA224.png)
paid for all of them individually at their worst magnitude.
The trade is many new heights, reaching $t\approx1508$.
The seven sites from the earlier experiment do not provide
this information.

### Model and assumptions

Let the local factors of $L$ be
$[(1-\alpha_q q^{-s})(1-\beta_q q^{-s})]^{-1}$.
Require real power sums, $\alpha_q\beta_q=1$ for included
factors, and $|\alpha_q|,|\beta_q|\le q^{7/64}$. Target
$a_p=\alpha_p+\beta_p$. For the finite simulations set
the coefficients of all absent terms of the logarithm
to zero. The same proof works with any growth exponent
at most $7/5-9/7=4/35$.

The finite-place [Kim–Sarnak bound](https://arxiv.org/abs/2011.09054)
for unramified Maass forms motivates this choice. See also
[Kim, Appendix 2 with Sarnak](https://doi.org/10.1090/S0894-0347-02-00410-1).
The derivation uses the local-root inequality as an explicit
input. It does not require unit local roots or any
hypothesis about critical-line zeros. A numerical list
of coefficients is not by itself a certified Maass form.

Set $\sigma=7/5$, $T=10^{-5}$, $A=132$,
$r=6$, $M=80$ and $L_0=AM=10560$. The true magnitude is

$$Y(t)=\left|\frac{L(\sigma+it)}{L(5/2)}\right|.$$

Require positive reports $Z_j$ with $|Y(t_j)-Z_j|<TZ_j$ at
$t_j=2\pi j/A$ for $0\le j\le31677$. An analogous complex
reading suffices by taking its magnitude. The errors may be
adversarial. They need not average to zero. The reports must
approximate the **same** underlying product. The computation
below is exact in the mathematical model. Additional
arithmetic errors in the estimator require their own budget.

### The readout

Let $w_j$ be the probability mass of the sum of six
independent uniform integers from $0$ through $L_0-1$ after
subtracting $r(L_0-1)/2=31677$. These are deterministic
weights. The generating function is the sixth power of a
finite geometric sum. Reflect the reported magnitudes by
$Z_{-j}=Z_j$ since the true magnitude is even. Calculate

$$\widehat a_p=2p^\sigma\sum_j w_j\cos(t_j\log p)\log Z_j.$$

The weights have total mass one and frequency response

$$H(x)=\sum_j w_j\cos(t_j x)
=\left(\frac{\sin(\pi L_0 x/A)}{L_0\sin(\pi x/A)}\right)^r.$$

At removable singularities use the continuous extension.
In particular $H(0)=1$. Its modulus is at most one. For
$0<|x|\le A/2$ concavity of sine gives
$|H(x)|\le (2M|x|)^{-r}$. If $|x|\le A/6$ the stronger
$(3M|x|)^{-r}$ holds by the chord ending at $\pi/6$.

### Where the error bound comes from

Put $n=q^k$ and
$c_n=(\alpha_q^k+\beta_q^k)n^{-\sigma}/k$.
Only prime powers contribute. Since $\sigma-7/64\ge9/7$,

$$\log Y(t)=C+\sum_{n=q^k} c_n\cos(t\log n),
\quad |c_n|\le 2n^{-9/7}/k.$$

Absolute convergence follows by summing over all integers.
Both $\sum |c_n|$ and $|C|=|\log |L(5/2)||$ are at most
$2\int_1^\infty x^{-9/7}dx=7$. We use 8 for convenience.
After projection the two frequencies for each term are
$\log(n/p)$ and $\log(np)$. The first part of the $n=p$
term gives the target exactly after rescaling. Here are
bounds for everything else before rescaling.

1. **Measurement error.** Each logarithm changes by at
   most $-\log(1-T)\le T/(1-T)$. The projection costs
   at most $2T/(1-T)$ in total since the weights are
   nonnegative and normalized.
2. **Very high frequencies.** For $n>2^{84}$ bound both
   responses by one. Including all integers costs at most
   $4\int_{2^{84}}^\infty x^{-9/7}dx=14/2^{24}$. This
   includes all aliases from the periodic sampling grid.
3. **Distant terms.** For $n\le2^{84}$, the absolute
   log frequencies are at most $84\log 2+\log 163<65<A/2$.
   The sum frequencies, the constant projected at $\log p$
   and the difference frequencies with $n>2p$ have magnitude
   at least $\log 2>1/2$. Their combined contribution is
   at most $(8+16+8)M^{-r}$.
4. **Nearby prime powers.** When $2\le n\le2p$ and $n\ne p$,
   $|\log(n/p)|<6<A/6$. Using
   $|\log(n/p)|\ge 2|n-p|/(n+p)$ from the integral for
   the logarithm or the series for the inverse hyperbolic
   tangent gives the bound below.

Combining these contributions gives

$$|\widehat a_p-a_p|\le p^{7/5}
\left[
\frac{2T}{1-T}+\frac{14}{2^{24}}+\frac{32}{M^r}
+\sum_{\substack{n=q^k\le2p\\n\ne p}}
\frac{2}{k n^{9/7}}
\left(\frac{n+p}{6M|n-p|}\right)^r
\right].$$

The [standalone checker](shared_log.py) uses exact integers
and outward rounding. For each even order from 2 through 16
it finds the first integer width passing this bound at all
38 primes. It checks the preceding width too. The smallest
query count in this family is 31,678. The largest upper
bound is .029839 rounded upward, at 127. The largest
nearby contribution there is $128=2^7$. The corresponding
bound at 163 is below .02616.

The [independent arithmetic audit](verify_filter224.py)
enumerates prime powers by trial division and recomputes
the sums without rounding each summand. [FormalGen](verify_filter224.json)
checked 204 scalar comparisons through Lean along with
[three general lemmas](FilterLaw.lean) covering the
single-phase obstruction, mixtures and error composition.
The Fourier expansion, the kernel inequalities, analytic
tail estimates and reduction to those comparisons are
paper arguments. The checker does not certify the source
of the wave data. Run `python3 -I -S -B shared_log.py`
without the rest of the Lab to check the scalar bounds.

### Simulation with Lab inputs

I [fixed the design](FILTER_PLAN224.md) before generating
the simulated readings. The [simulation](filter224.py)
built 34 finite products with recorded coefficients through
163 and alternating extreme weights through 211. All
1,292 estimates were within .03 on clean data and on each
of four deterministic perturbations. They share states
and do not constitute independent trials.

| Input | Worst absolute error | Misses out of 1,292 |
|---|---:|---:|
| Clean | .002929 | 0 |
| Either sign biased toward 139 | .012749 | 0 in each |
| Either sign biased toward 163 | .015920 | 0 in each |
| Clean short control, 394 readings | 9.242 | 1,266 |

Errors in the table are rounded upward. Each bias changes
the reported ratios by 9.999 ppm relative to the report,
with signs chosen according to the target cosine.
[All estimates](filter224.json) remain available, including
the unclipped failures. The control is intentionally far
below the sufficient width. It establishes no lower bound
on the number of readings.

### Can one recovered prime explain another's error?

![Predicting the error at 127 from prime 2](HARMONIC224.png)

The clean peak at 127 suggested an intervention after
the simulation. The seventh harmonic of 2 contributes
at $\log128$. Estimate its signed effect **from the
recovered weight at 2** by computing
$S_0=2,S_1=\widehat a_2,S_k=\widehat a_2 S_{k-1}-S_{k-2}$.
Subtract

$$\frac{S_7}{7}\left(\frac{127}{128}\right)^{7/5}
[H(\log(128/127))+H(\log(128\cdot127))]$$

from the original estimate at 127. The [correction](harmonic224.py)
uses no new reading and no reference coefficient. The worst
clean error fell from .00292817 to .00003635, a factor of
80.6. Subtracting the contribution at $125=5^3$ instead
left .00292155. [Every one of the 34 estimates improved](harmonic224.json)
under the 128 correction on the clean data and in each
of the four perturbations. The perturbations targeted
139 and 163. They were not selected to stress the correction
at 127. The .03 guarantee above applies to the original readout.

### What would make this a wave test?

The missing experiment is an independent supply of bounded
$L$-values at these heights. The existing [seven direct
wave measurements](BAND224.md) are at other sites. Evaluate
the new grid from the wave side with a proven joint allowance
for state uncertainty, integration tails and arithmetic.
Reserve a separate error budget for evaluating the readout.
Use independent coefficient enclosures for grading.

[Lowry-Duda](https://arxiv.org/html/2502.01442v1) describes
rigorous Maass data and the numerical and spectral arguments
behind their enclosures. [Booker and Then](https://arxiv.org/abs/1703.08863)
give a precedent for rigorous Maass $L$-function computation
on the critical line. Ball arithmetic alone does not show
that an approximate state is an eigenstate. See the
[replay](REPLAY224.md) for evidence boundaries.

carrier: catalytic_tape
geometry: shared log-magnitude frequencies and explicit leakage bounds
tape-native loop: construct an instrument, project each frequency and bound interference
repro: bash ../compass_cpu.sh verify_filter224.py --check
hardware dependency: none
