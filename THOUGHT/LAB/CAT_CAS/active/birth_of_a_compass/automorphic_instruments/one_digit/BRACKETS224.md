# How close is the shared grid to the best possible observer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh brackets224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The best possible worst-case error on this instrument is
between .012458 and .029839.** The lower bound comes from
two different products that can send one identical set of
reports. The upper bound comes from an observer that works
on every product in the specified class. The upper endpoint
is less than 2.4 times the lower one.

### What is held fixed?

Use exactly the [shared grid](SHARED_LOG.md). Every algorithm
gets the same 31,678 positive magnitude readings of
$L(7/5+it)/L(5/2)$ with relative error less than $10^{-5}$
measured against each report. No additional coefficients
are supplied. Take the real degree-two Euler products and
growth envelope of that argument, including all targets.
The observer outputs 38 numbers. Its loss is the largest
absolute error on primes through 163.

Define $R$ to be the infimum over deterministic estimators
of the supremum of that loss over products and admissible
reports. The bounds below concern the **same** $R$. There
is no distribution over states or errors. This is an error
bound at a fixed query count. It does not prove the grid
has minimum size.

| Prime | Unavoidable error, at least | Guaranteed error, at most |
|---:|---:|---:|
| 127 | .008774 | .029839 |
| 139 | .009961 | .022869 |
| 163 | .012458 | .026154 |
| Simultaneous maximum over all 38 | .012458 | .029839 |

Bounds rounded outwards. The 127 upper bound is sensitive to
[interference from 128](HARMONIC224.png). The 163 lower
bound persists even if the other factors are known exactly.

### A lower bound independent of the filter

Hold all other factors fixed, for example with coefficient
zero and roots $+i,-i$. Vary only the real coefficient $x$
at prime $p$. Choose the same reports for all $x$ in a small
symmetric interval by using the magnitudes for $x=0$.
For $u=p^{-5/2}$ and $v=p^{-s}$, write
$w=u/(1+u^2)$ and $z=v/(1+v^2)$. With $F_x$ denoting the
normalized complex product,

$$ \frac{F_x}{F_0}=\frac{1-xw}{1-xz}. $$

If $\Re s\ge 7/5$, set $r=p^{-7/5}$ and $Z=r/(1-r^2)$.
Then $|w|\le u$ and $|z|\le Z$. For $|x|\le h<2$ and $hZ<1$,

$$\frac{\big||F_x|-|F_0|\big|}{|F_0|}
\le\left|\frac{F_x}{F_0}-1\right|
\le\frac{h(u+Z)}{1-hZ}.$$

Any $h<T/(u+(1+T)Z)$ therefore gives a common admissible
transcript for both $+h$ and $-h$. Each local polynomial
has roots on the unit circle. Both products satisfy the
growth assumption. The same construction works for any
number of complex readings on this half-plane. No estimate
from the common reports can be closer than $h$ to both
endpoints. At 163 the [explicit choice](brackets224.json)
is $h=.012458335878$. This example is in the larger
Euler-product class. Changing one coefficient independently
does not produce a pair of certified Maass eigenforms.

### The other direction

On the same grid, [the Fourier readout](shared_log.py)
controls all prime weights at once, including interference
from every omitted prime power. Its worst upper bound is
.029838683 rounded upward. That gives $R<.029839$.
The simulation is not needed for either inequality.

[LogBracket.lean](LogBracket.lean) checks the normalized
perturbation inequality under the stated absolute-value laws
and the endpoint obstruction. The [audit](brackets224.py)
checks 307 scalar inequalities through FormalGen, including
the power bounds at every prime, strict admissibility and
the final factor of 2.4. The reduction to the normalized
factor, specialization to complex inputs, Fourier analysis
and interpretation as minimax risk are on paper.

### Why compare the two bounds?

[Steven Strogatz's December 13 post](https://x.com/stevenstrogatz/status/2132131767465230677)
points to [Deninger](https://arxiv.org/pdf/2301.11643#page=7)
and [Eto](https://hexagonmath.org/pdf/2612.01637v1#page=2).
In the periodic-orbit analogy, $\log p$ is a length. Repeating
an orbit seven times gives $7\log p$. In the
[primon gas](https://arxiv.org/html/2502.02661v1) equation
(80) gives the oscillator frequency $\log p$. The log
magnitude on our grid contains $k\log p$ for every power.
This accounts for the small frequency difference
$\log(128/127)\approx.007843$ in the simulation. It does
not identify a physical orbit in a measured black hole.

Eto describes independent arithmetic and geometric constraints
on the same tensor information quantity. I borrowed the
strategy of bounding one quantity from both directions.
Here the quantity is estimation error. There is no application
of the Dedekind zeta theorem to the Maass family in this
argument. A next test could ask how much smaller the risk
becomes when both competing products must be genuine
automorphic states.

See [replay instructions](REPLAY224.md).

carrier: catalytic_tape
geometry: bracket one minimax risk by a common transcript and a constructive readout
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh brackets224.py --check
hardware dependency: none
