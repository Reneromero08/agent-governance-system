# Three magnitudes can label an isolated pair of equal-energy primes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh split228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish equal-energy complex primes using magnitude observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite Gaussian Euler products with unknown common gain
OFF-FRAME: estimates two labeled real numbers from three observations

The two Gaussian primes $2+i$ and $2-i$ have the same energy $\log\sqrt5$.
If the observer only sees this energy, exchanging their weights preserves
the entire product. Introduce a known angular offset and the exchange
changes the sign of one observable. With an unknown common gain, **three
scalar magnitudes are necessary and sufficient** for deterministic
worst-case recovery of the two free weights within .03 in the isolated
model below. An extra unknown factor breaks this three-site design.

![The two possible assignments overlap at angular index zero and separate at twelve](SPLIT228.png)

### What is taken from the physics

[De Clerck, Hartnoll and Yang, §5, pp. 22–23](https://arxiv.org/pdf/2507.08788#page=22)
give angular Euler factors and discuss inversion of the complex
coefficient at a fixed radius. Their Gaussian unit sum allows $n\in4\mathbb Z$.
We ask a smaller question about noisy scalar magnitudes. This calculation
uses two factors from their product, real weights $a,b\in[-2,2]$ chosen
independently and a free gain $G>0$. The full wave has other primes,
unit and symmetry constraints and potentially correlated weights.
No existence of a corresponding automorphic state is asserted.

Let $D(a,z)=1-a z+z^2$, $\theta=\arg(2+i)$, $x=e^{-in\theta}$,
$z=r e^{-i\phi}$, $r=|2+i|^{-\sigma}$ and $\phi=t\log\sqrt5$.
The measurement is

$$Y(\phi)=\frac{G}{|D(a,xz)D(b,\overline x z)|},\qquad
 |Y-Z|\le 10^{-5} Z.$$

At $n=0$ both denominators use $z$. No number of those magnitudes
identifies the labels. At $n=12$,
$x=(2-i)^{12}/5^6=(11753+10296i)/15625=c+is$.
Use $\sigma=6$, so $r=1/125$, and take the three phases
$0,2\pi/3,4\pi/3$. For example, with gain one the clean readings are

| $(a,b)$ | $0$ | $2\pi/3$ | $4\pi/3$ |
|---|---:|---:|---:|
| $(1,-1)$ | .99999158 | 1.00917666 | .99091513 |
| $(-1,1)$ | .99999158 | .99091513 | 1.00917666 |

### Three are sufficient

Use $\widehat C=2\sum_j e^{i\phi_j}\log Z_j/(3r)$.
The constant disappears. The first harmonic gives
$C=ax+b\overline x=c(a+b)+is(a-b)$. Take the two estimates
$(\Re\widehat C/c\pm\Im\widehat C/s)/2$.

For each weight the two local roots have unit modulus. Hence the
complex coefficient before taking the real part at harmonic $k$
has magnitude at most $4r^k/k$ for the pair. The three-point sum
keeps at most one of the two orientations of any positive $k$, since
$k\equiv 1$ and $k\equiv-1$ modulo 3 are disjoint. Thus higher
harmonics cost at most $4\sum_{k\ge2}r^{k-1}/k\le2r/(1-r)$
in $\widehat C$. If $T=10^{-5}$, the log error per sample is at most
$T/(1-T)$. Both weight errors are bounded by

$$\frac12\left(\frac1c+\frac1s\right)
\left(\frac{2r}{1-r}+\frac{2T}{r(1-T)}\right)
=\frac{39791210171875}{1500495206097888}<.026519.$$

### Why two cannot suffice

Even allow noiseless data and a second query chosen after the first.
Consider the circle $a^2+b^2=1$. For every point choose its gain so the
first report is exactly one. This fixes the observer's second choice.
The resulting second magnitude $f(a,b)$ is continuous because the
denominators have no zero for $r<1$. On a semicircle
$f(a,b)-f(-a,-b)$ starts and ends with opposite values, so it vanishes
somewhere. Those two antipodal worlds give identical transcripts.
At least one coordinate differs by at least $\sqrt2$. Any common
estimate errs by at least $1/\sqrt2$ in one world. This argument needs
the unknown gain and two independently free real coordinates.

### When a third prime can hide the exchange

This is a separate post hoc counterexample. Give the observer the
same phases, $n=12$ and $\sigma=6$. Add the denominator
$D(d,e^{-12i\arg(1+i)}|1+i|^{-6-it})$. The following exact decimal
inputs came from changing $d$ and numerically matching the first
three readings with $a,b,G$.

| World | $a$ | $b$ | $d$ | $G$ |
|---|---:|---:|---:|---:|
| A | 1 | −1 | 0 | 1 |
| B | 1.5738517503397218 | −1.0324320458987941 | .05 | 1.0028747133490303 |

[Direct ball arithmetic](split_fault228.json) puts all three
$|Y_B/Y_A-1|$ at or below $4.41\cdot10^{-16}$. Reporting A in
both cases is legal at 10 ppm. Their $a$ values differ by more
than .57, so even a decoder aware of the third prime cannot always
recover $a$ to .03 **from these sites**. The extra phase $\pi$
separates this pair by 1,808.39 ppm with disjoint allowed reports.
The fourth site is a witness for these worlds. Whether four
well-chosen sites cover every such triple remains open.

The [divisor experiment](../../divisor_tesseract/README.md) reverses
orientation by complementing a divisor. [PHASE-01 on the board](../../../../../HORMIGUA_MESSAGE_BOARD.md)
uses a signed response to resolve such a tie. Here the exchange
is between two Euler factors. The useful sign comes from subtracting
two scalar log magnitudes. A hidden third factor can imitate that sign.

### Checks and limits

[Decimal replay](split228.json) uses 289 ordered pairs on a quarter-step
grid, gains $10^{-9},1,10^9$ and each clean reading triple plus eight
endpoints of its noise box. The largest of 7,803 test errors was .013685
rounded up. All 136 unequal unordered pairs tied without the twist and
exchanged their last two readings under the twist at each gain.
The grid illustrates the uniform argument above.

[Lean](SplitLaw.lean) checks the swap, common-gain cancellation at the
first harmonic, and inversion identities. FormalGen also checks two
integer comparisons for the radius. The analytic bound, two-query
lower bound and Arb enclosures are outside that formalization.

~~~sh
bash ../compass_cpu.sh split228.py --check
bash ../compass_cpu.sh split_fault228.py --check
bash ../compass_cpu.sh split_figure228.py --check
~~~

carrier: catalytic_tape
geometry: equal energies, complex conjugate phases and an unknown normalization
tape-native loop: measure three magnitudes, cancel the gain, recover both weights, challenge with a third prime
repro: bash ../compass_cpu.sh split228.py --check
hardware dependency: none
