# Study 255. A precision law for 73 matched directions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh frontier255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**Five angular channels reach the best integer precision depth for
every matched direction.** Four reach at most 72 of 73. The proof
allows the observer to wait as long as needed for each prime and
grants three exact pieces of information. The [archive experiment](STUDY255.md)
has to measure those quantities and pay for them.

![The five-channel construction and its seven-prime obstruction](CHANNELS255.png)

## What the observer gets

Take the split rational primes $p>5$ with $5p\le68^2$, so both the
prime and its product with the anchor fit the disk. There are 73,
from 13 to 881. Some other directions in the disk lack this match.
Write $\pi_p=a+ib$ with $a>b>0$, norm $p$, and $\pi_5=2+i$.
Allow angular orders $n=4,8,\ldots,128$. The model at real part
four is a **finite log spectrum**

$$
 y_n(t)=\sum_{r\in\mathcal R}\frac{L_{n,r}}{r^2}\cos(t\log r/2)+e_n(t),
 \qquad |e_n(t)|\le E_b=9.5\,10^{-6}2^{-b}.
$$

Here $b$ in $E_b$ is the uniform nonnegative integer depth.
The error can vary freely at each observation before centering.
The observer may choose any finite set of exact times. There is
no simulation tick, depth cap or averaging assumption.
Start with the 1,267 distinct ratios $(A^2+B^2)/5>1$ for integers
$A>B>0$ inside radius 68. Close under multiplication through
$D=68^2/5=924.8$. Including 1 for an arbitrary gain gives
3,288 ratios. The [enumeration](frontier255.py) checks the support.
Taking a logarithm of a finite wave generally produces higher
frequencies too. This cutoff is a model assumption.

Order the anchor weights $a_5>b_5$. For the target weights $(u,v)$
use that same orientation. Grant the observer exact values of

$$
 S=a_5+b_5,\quad Q=a_5^2+b_5^2,\quad
 R_0=(u-v)/X,\qquad X=\sqrt{2Q-S^2}>0 .
$$

This specifies the three lines $5,25,p/5$ to subtract. With
$c_n=\cos(n\arg\pi_5)$, $d_n=\cos(n\arg\pi_p)$, write the
[two transfer equations](transfer252.py) as

$$
 H_n=L_{n,p/5}=\frac{\sin(n\arg\pi_p)}{\sin(n\arg\pi_5)}R_0,
 \qquad G_n=L_{n,p}=d_n(u+v)-c_n S H_n .
$$

The denominators and $d_n$ are nonzero on this menu. The remaining
3,284 nuisance coefficients, including gain, are unrestricted.
Only the sum in $G_n$ links the unknowns of interest across channels.
Our claim concerns recovery given this orientation. It assumes
neither unique identification from an archive nor existence of a
corresponding eigenform for every coefficient vector.

## Sharp per-weight precision

For a nonempty set of allowed channels let $d_*=\max_n |d_n|$.
The smallest possible worst error per weight is

$$
 \rho_b = \frac{E_b p^2}{2d_*}.
$$

**Necessity.** Start at a common center for the two target weights.
In one world add $\rho_b$ to both weights and in the other subtract
it from both. Their difference, the known lines and every nuisance
stay fixed. At any time on any permitted channel the shift of a
reading is at most $2|d_n|\rho_b/p^2\le E_b$. Opposite errors return
the common center in both worlds, including before subtracting gain.
An adaptive observer receives identical replies at every step.
At least one of its two errors on a fixed coordinate is at least
$\rho_b$. This also covers randomized protocols required to work
for every seed.

**Attainment.** Choose a maximizing channel. After removing the
known lines, read the peaks $t_j=2\pi j/\log p$ and multiply each
sample by $(-1)^j$. The target becomes constant. Each other line
has response $\cos(\pi j(\log_p r-1))$. It could coincide with
the target for every $j$ only at an odd power of $p$. Since
$1\le r\le D<13^3$ and $r\ne p$, that cannot occur.

For each nuisance choose the distance $\delta\in(0,1]$ of
$\log_p r$ to the nearest odd integer. Put
$k=\lceil 1/(2\delta)\rceil$ and $c=\cos(\pi k\delta)$.
For $\delta>1/2$ we have $k=1$. Otherwise
$1/2\le k\delta<1/2+\delta\le1$. Thus $c\le0$ in both cases.
Use the symmetric nonnegative weights

$$
 w_0=-c/(1-c),\qquad w_{k}=w_{-k}=1/(2(1-c)).
$$

They sum to one and have zero response to this nuisance. Convolve
all these finite distributions. The responses multiply, so every
nuisance vanishes while the target remains at unit gain.
Combine the weights at opposite indices using evenness. Apply the
resulting weights deterministically to the signed samples at
nonnegative indices. Sampling random indices would lose the exact
cancellation. The constant nuisance forces the signed weights to
sum to zero. Centering after error therefore causes no extra loss.
Their absolute sum is one. Error in $G_n/p^2$ is at most $E_b$.
Converting the sum back to either weight gives exactly the stated
upper bound.

The [160-bit interval checks](frontier255.json) verify the choice
of $k$ for every nuisance and handle $1,p^2$ exactly when present.
The construction uses indices at most $\sum k$, which is 7,091 for
53 and at most 325,884 over all targets, attained at 541. The
largest individual $k$ is a necessary index for a nonnegative
peak rule because that cosine is strictly positive earlier.
Arbitrary sampling strategies may evade this restriction.

There is a shorter support in number of sites. Each index contributes
a vector of 3,284 nuisance responses and one mass coordinate.
If more than 3,285 indices have positive weight, a linear dependence
of these columns has coefficients of both signs because it preserves
mass. Move along it until some weight vanishes. Iterate to obtain
at most 3,285 sites with all cancellations intact. This proves
existence. It leaves the minimum number and span of the sites open.

### Two actual sparse constructions

For the [smaller dictionary](LIMITS254.md) of 154 ratios through
64, 151 free columns remain after the same grants. [Peak readers](peaks255.json)
give these verified choices at order 64.

| Prime | Old half-step minimum depth | Peak depth | Sites | Last peak index | Peak risk, rounded up |
|---:|---:|---:|---:|---:|---:|
| 53 | 19 | 0 | 151 | 1,513 | .026285 |
| 61 | 30 | 0 | 151 | 4,282 | .019937 |

A floating linear program suggested indices. For the square
matrix $M$ with frequencies as rows and selected demodulated times
as columns, the exact weights are $M^{-1}e_p$. [Arb at 192 bits](peaks255.py)
checks invertibility and strict positivity. Mass one and gain
cancellation follow from the target and constant rows. The allowed
time span changed. Searches for 61 at 1,535 and 1,600 candidate
indices returned no verified shorter choice. A longer exploratory
optimization was stopped after four minutes. This supplies no
minimality claim or measured wave grade for 61.

## Why five angular channels

Even a hypothetical $|d_n|=1$ cannot beat the smallest integer
$b\ge0$ with $E_b p^2/2\le .03$. Call a channel a hit if
$\rho_b\le .03$ there. Order zero is unavailable in this odd
sector. Each target may choose its own schedule at its own depth.
A single common observation at higher precision is outside this
counting problem.

| Channels available | Sets tested | Most targets at their minimum depth |
|---:|---:|---:|
| 1 | 32 | 42 |
| 2 | 496 | 61 |
| 3 | 4,960 | 68 |
| 4 | 35,960 | 72 |
| 5 | 201,376 | 73 |

Seventeen five-element sets cover all 73. One is
$\{4,16,44,52,112\}$. Every one contains 52. Only that order
reaches depth 4 at 317. At 733, order 64 requires depth 13,
beyond the archive's 11-bit menu, while order 4 needs 7.
The sums of per-target depths are 403 at order 64 and 331 at
the individual minima. Among single channels, minimizing maximum
depth first and total depth second gives order 96, maximum 9 and
sum 391. Those sums omit site counts and possible reuse.

The following seven rows already force five choices.

| Prime | All angular orders reaching its floor |
|---:|---|
| 317 | 52 |
| 157 | 44, 88 |
| 313 | 4, 76, 80, 84 |
| 449 | 28, 56, 84, 112 |
| 877 | 16, 32, 76, 92, 108, 124 |
| 613 | 4, 8, 12, 100, 104, 108, 112, 116, 120 |
| 101 | 4, 28, 32, 36, 60, 64, 68, 92, 96, 100, 120, 124, 128 |

The first two rows consume two choices and help none of the last
five. Suppose two more suffice. For 313, choosing 4 leaves the
disjoint rows 449 and 877. Choosing 76 leaves 449, 613 and 101
without a common choice. Choosing 80 helps only 313. Choosing
84 leaves 877, 613 and 101 without a common choice. That exhausts
the possibilities.

[Independent arithmetic](cover255.py) recomputes the rational
cosines by expanding Gaussian powers with binomial coefficients,
checks every eligible set against the recurrence, and binds the
seven rows to [Lean](PeakGrid.lean). The [search](cover255.json)
also checks that no six targets suffice to force five channels.
Replace any easier row by a contained harder one, then test subsets
of the remaining minimal rows against the sets missed by each
four-channel choice.

[Verification](verify255.py) checks 14 conditional Lean theorems
and eight exact rational transfers with linked FormalGen receipts.
Lean proves the hitting-set obstruction for the displayed lists and
algebraic implications used above. Enumeration, trigonometric
bounds, the finite-support argument and the archive inversion have
their own checks and arguments. See the [replay](STUDY255.md)
for the commands. The end-to-end cost of measuring the anchor and
contrast on other primes is still unknown.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh frontier255.py --check
hardware dependency: none
