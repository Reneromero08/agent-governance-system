# Which extra prime could have made these readings?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh identify229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes

**A second return can turn a discrepancy into an identity.** At 10 ppm,
read the magnitudes at $0,T,9T$. If the only possible addition to
$2\pm i$ is one of $1+i,3,3+2i,3-2i$, the Compass can distinguish all
four and absence provided the last three have absolute weight at
least .233 when present. The weight on $1+i$ is unrestricted within
$[-2,2]$. With one more reading and a different schedule the sufficient
minimum falls to .081. Without a minimum some cases remain ambiguous
at every height.

![A return of zero can hide a factor. Distinct return directions separate three other factors.](RETURN229.png)

### Choosing a schedule before seeing the weights

Use the [common measurement model](RETURN229.md), $T=2\pi/\log\sqrt5$,
$n=12$, $\sigma=6$, a constant unknown gain, and real free weights.
Subtract the log report at zero from each log report at $jT$ to form
$D_j$. This cancels the gain and both target factors, including their
higher harmonics. Each difference has log error at most $2B=2/99999$.

[The search](identify229.py) kept the first return and tried all choices
of one or two more, up to turn 20. It compared upper bounds on the
required absolute weight, with no fitted weights or measured residuals
as inputs. The baseline at zero counts as a reading.

| Times divided by $T$ | Lower bound on the largest absolute true return of $1+i$ | Sufficient minimum on the weaker primes | Numerical cases passed |
|---|---:|---:|---:|
| 0, 1, 2 | .0090758 | .352 | 1,350 |
| 0, 1, 9 | .0079024 | .233 | 1,404 |
| 0, 1, 8, 19 | .0119368 | .081 | 2,856 |

The first row is the earliest comparison. The other rows minimize
the sufficient threshold among the eligible schedules of each size
in this search. Of 19 pairs, 12 cleared the first gate below. Of 171
triples, 150 cleared it. The [results](identify229.json) retain the
runner-up in each class. More time between measurements can improve
identification at equal query count. No claim of global optimality
follows from this finite search.

### First separate the ramified prime

Let $m_j=1-\cos(2\pi j\log 2/\log 5)$ and $d_j=16(m_j-2)/65$.
The log response $H_j$ of $1+i$ relative to the origin vanishes at
$d_j$. From the [quadratic identity](ReturnLaw.lean) for the difference
of two denominators, $F\le6561$, and
$|\log A-\log C|\ge |A-C|/\max(A,C)$ for positive $A,C$,

$$ |H_j(d)|\ge \frac{520}{6561}m_j|d-d_j|. $$

A single weight cannot be close to two separated zeros at once.
The triangle inequality gives

$$ \max(|H_j|,|H_k|)\ \ge\
\frac{520}{6561}\frac{16}{65}
\frac{m_jm_k|m_j-m_k|}{m_j+m_k}. $$

Keep a schedule if the largest such lower bound is above $.006+2B$.
Then an observed maximum above .006 identifies $1+i$ within this menu.
The other possible factors all stay below that threshold.

### How the direction gives the identity

For each weaker candidate $q$ set $r=|q|^{-6}$, $N(q)=|q|^2$ and

$$ v_j=r\left[\cos\left(12\arg q+2\pi j\frac{\log N(q)}{\log 5}\right)
                  -\cos(12\arg q)\right]. $$

A weight $x$ predicts a point near the line $xv$. Each higher
harmonic has absolute coefficient at most $2/k$ for harmonic $k$.
Summing from $k=2$ at both endpoints gives

$$ \|D-xv\|_\infty\le e_q=2B+2r^2/(1-r). $$

In particular $4r+e_q<.006$ even at $q=3$. Absence predicts the box
$\|D\|_\infty\le 2B$. For each candidate intersect the inequalities
$|D_j-xv_j|\le e_q$ with the promised weight range. Retain every
feasible answer and abstain if several remain. An empty set flags
inconsistency with the assumptions.

To exclude absence it suffices that $|x|>(e_q+2B)/\|v\|_\infty$.
For a rival with direction $w$ and allowance $e_{q'}$, multiply two
coordinates by $w_k,w_j$ and subtract. The rival's unknown weight
cancels. It cannot fit if

$$ |x|\max_{j<k}\frac{|v_jw_k-v_kw_j|}{|w_j|+|w_k|}
       > e_q+e_{q'}. $$

Use nonzero denominators. Taking the worst requirement over all
rivals gives the thresholds in the table, rounded upward. The
direction calculation uses 192-bit Arb enclosures. The 5,610 numerical
checks use direct complex factors, both target primes and a common
gain. They cover clean readings and all sign patterns of endpoint
errors, including both signs of the promised minimum. The analytic
bounds cover intermediate weights and errors.

### A limit on every possible schedule at this precision

Take $x=.005$ for any one of the three weaker primes. At any height
and any angular twist with $\sigma\ge6$, put
$u=.005/729+1/729^2$. Then $|1-xz+z^2-1|\le u$ for that factor.
Its relative change to the magnitude is at most
$u/(1-u)<8.741$ ppm. Every report from the clean absent world is
therefore allowed in all three additional worlds at 10 ppm.
Repeating the experiment cannot force a unique answer under these
adversarial error bounds. Different assumptions about noise could
change this conclusion.

Use the [replay instructions and formal scope](ANGULAR229.md).
Simultaneous extra primes require a different analysis. The
single-prime classifier does not apply to a full Euler product.

carrier: catalytic_tape
geometry: separation of return directions after canceling two factors and a common gain
tape-native loop: choose the heights from error bounds, difference the log reports, retain every compatible identity and test indistinguishable cases
repro: bash ../compass_cpu.sh identify229.py --check
hardware dependency: none
