# What six decimal places supply to the wave experiment

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [five seeds](seeds228.json) are spectral parameters from the
[LMFDB snapshot](https://zenodo.org/records/15490636). **Assume**
there is a genuine normalized odd level-one Hecke–Maass form with
parameter in each interval of radius $5\cdot10^{-7}$, the usual
functional equation and $|a_n|\le 2n$. The computations below
constrain such a form if it exists. Small residuals alone would
not certify its existence or multiplicity. We do not infer the
parameter from the magnitude grid. Its producer refines the
coarse parameter using modular symmetry before making the grid.

### Narrowing by necessary equations

Use the odd series and the tail $T$ in [the previous derivation](WAVES227.md).
At $x_j=(j+1/2)/(2N)$ for $0\le j<N$, $N=53$ and $y=.63$ form the
difference of the first $N$ columns at $x_j+iy$ and its negative
reciprocal. This gives a matrix $A(r)$. The reflected height is
higher. The true coefficients $a=(1,a_2,\ldots,a_N)$ obey
$|A(r)a|\le 2T(N+1,y)$ entrywise.

[Collocation](collocate228.py) first chooses a numerical center $t$
by secant iteration. The subsequent containment calculation starts
with the whole original interval, using radius $R=|t-r_0|+5\cdot10^{-7}$
around $t$. For $z=2\pi n y$ use the
[Bessel integral](https://dlmf.nist.gov/10.32.E9)
in the whole-line form
$K_{i(t+u)}(z)=\frac12\int_{\mathbb R}e^{-z\cosh x+i(t+u)x}\,dx$.
For $|u|\le1$ shift the line by $iv$, $v=\arctan(t/z)$.
The vertical sides decay since $v<\pi/2$. Put $b=z\cos v$.
Bounding $\cosh x$ below by $1+x^2/2$ and integrating the
Gaussian with linear term $-\Im(u)x$ gives

$$ |K_{i(t+u)}(z)|\le
 \sqrt{\pi/(2b)}\exp((1-t)v-b+1/(2b)). $$

Include $\sqrt y$ and the sine amplitudes of both points to form
the entrywise envelope $W$. By Cauchy's estimate the remainder after
the linear term is bounded by $W R^2/(1-R)$. For arguments up to 96
the imaginary part at $u=i2^{-106}$ divided by $2^{-106}$
encloses the derivative after adding $W 2^{-212}/(1-2^{-212})$,
using reality on the real line. At larger arguments use the full
derivative envelope. For $z>230$ bound the real radial term by
$e^{-z}$ using the real integral.

Let $m=(1,4,6,\ldots,2N)$ and let $d$ be the sum of the omitted
tail and $Wm R^2/(1-R)$. The submatrix dropping the first row and
column at $t$ is invertible in the ball calculation. Solve those
rows for $a_2,\ldots,a_N$ with first coefficient one, enlarging by
the entrywise absolute inverse times $d+R|A'(t)|m$ on the retained
rows. Intersect with the coefficient caps. For a fixed approximate
left null vector $v_0$ computed at the midpoint, recompute every
entry of $v_0 A(t)$ as a ball. With the refined coefficient intervals,
a nonzero lower bound on the slope gives

$$ |r-t|\le
 \frac{\sum_j |(v_0 A(t))_j|m_j + |v_0|d}
 {|v_0 A'(t)a|} .$$

Repeat with any smaller radius. The calculation includes errors
in the approximate null vector through its measured defect.
The resulting [wave producer](wave228.py) checks a final radius
below $10^{-65}$ including rounding the printed center.
The displacement from the six-place seed ranges from about
$2.24\cdot10^{-8}$ to $4.62\cdot10^{-7}$.

As a [separate diagnostic](drift228.json), an 18-mode solve at
$y=.7$ excludes the seed center itself and both signs of $10^{-7}$
and $10^{-5}$ displacements from the refined center on all five
forms. Each trial tests a point represented at working precision.
Four secant updates bring all 25 starting points within $10^{-20}$
of the refined value. These offsets violate necessary equations.
We did not treat them as alternative physical waves or measure
performance from noisy observations of an unknown spectrum.

### Producing and checking the estimates

* **Producer.** Reuse [the 455-mode reflection and Gaussian contour](WAVES227.md).
  Replace the spectral envelope 20 by 24 in the gamma bound.
  For real $r$, differentiating the real integral gives
  $|\partial_r K_{ir}(z)|\le\int_0^\infty x e^{-z\cosh x}dx
  \le e^{-z}/z$. Add that charge times the parameter radius and
  $\sqrt y$ when evaluating a midpoint radial term. Recheck each
  rounded log magnitude against its ball with tolerance $10^{-12}$.
* **Observer.** The [estimator](joint228.py) receives integer log
  values in units of $10^{-14}$ and the common sampling geometry.
  It has no code path for a spectral parameter or a table weight.
* **Comparison.** [Hecke translates](hecke228.py) start separately
  from the same coarse seed, with 29 modes, $y=.7$ and offset .4.
  They use the resulting coefficient and spectral intervals to
  evaluate the function at rational points reduced to the modular
  domain. For $w=(10+78i)/65$ evaluate
  $a_p=(f(pw)+\sum_{j=0}^{p-1}f((w+j)/p))/(\sqrt p f(w))$.
  This follows by summing the sine series and using the normalized
  Hecke relation. A second point $(11+53i)/43$ checks 31, 109, 127,
  149 and 163. Check all available low coefficients through 29.
  The returned radii including rounding are at most $10^{-18}$.
* **External check.** All 190 values agree with the published
  six-place data within $4.999\cdot10^{-7}$ including radii.
  The [raw comparison subset](public228.json) contains the label,
  row digest and 38 weights per form. The public data can detect
  gross discrepancies but cannot check the smallest reported errors.

The comparison avoids the magnitude grid, filtering and contour
integral. It shares the input seeds, modular assumptions, collocation
implementation and ball library with the producer. A common error
can survive both routes. For results and replay see [the joint test](JOINT228.md).

carrier: catalytic_tape
geometry: modular collocation, a common wave grid and independent evaluation of Hecke translates
tape-native loop: refine six-place seeds, seal the readings and predictions, compare via Hecke operators
repro: bash ../compass_cpu.sh wave228.py --check
hardware dependency: none
