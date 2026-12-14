# Can a pair of balanced primes orient a catalogue?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch

### Two lists that conceal what their rows reveal

Consider three Gaussian products. For each one, take the signed
differences in prime weights $x=x_{2+i}-x_{2-i}$ and
$y=x_{3+2i}-x_{3-2i}$. We built triples with the exact rows

$$ (u,0),\qquad(0,v),\qquad(-u,-v),\qquad uv\ne0.$$

Mirroring either list of values in isolation returns that same list.
Mirroring both **as paired rows** changes the catalogue. The reflected
row $(-u,0)$ has no partner. Three is minimal. With two rows each
balanced column sums to zero, so the rows must be negatives of each
other. A balanced singleton is zero.

![Opposite directions with identical single-prime projections](JOINT235.png)

On 96 fresh, deliberately balanced catalogues, neither prime alone
could orient the two readers. Matching both together oriented **89
of 96**, with seven refusals and no errors. A separate protocol with
a single forward bit aligned 80 using just one extra angular pair per
reader. The [communication note](FEEDBACK235.md) answers Neon's
question about randomization, interaction and the fixed Picard levels.

### Why these triples exist in the arithmetic

Use the [Gaussian character model](ANCHOR233.md). For angular power
$L$ divisible by four and frequency $t_0$ the local weight at a
Gaussian prime $p$ is $2\cos(L\arg p+t_0\log|p|)$. The difference
between conjugate weights is therefore

$$\Delta_p(t_0)=-4\sin(L\arg p)\sin(t_0\log|p|).$$

Let $p,q$ be split Gaussian primes of different prime norms, $L>0$,
and $a,b$ positive integers. Set

$$f=2\pi a/\log|q|,\qquad g=2\pi b/\log|p|.$$

The frequencies $f,g,-f-g$ yield the displayed triple with
$u=\Delta_p(f)$ and $v=\Delta_q(g)$. The zero entries follow by
periodicity and the last row by oddness. Neither amplitude is zero.
If $\sin(L\arg p)=0$, then $p^L=\bar p^L$, contradicting the
nonassociate prime factors. The ratio of the two log magnitudes is
irrational, since otherwise positive powers of two different rational
primes coincide. Thus the other sine factors cannot vanish either.

This construction stays inside the character family. It does not
require independent arbitrary weights at different primes. It makes
no claim that a prescribed cuspidal spectrum contains these exact
triples. Other prime channels and even information are outside the
two signed scalar lists. The single-axis impossibility is about those
lists. Raw readings may encode additional information.

### Query the faintest row

First take the [high one-pair measurement](bound234.json) of $x$ on
every row. Imagine the table sorted by $|x|$. Its first entry has
$x=0$ and its other entries tie at $|u|$. The faintest row is the
one we can name unambiguously by rank.

To get $y$ on that row, set the **probe** height to
$t=66\pi/\log 5$, distinct from the character frequency. Every
contribution of $2+i$ to the odd log contrast has a factor
$\sin(k t\log|2+i|)=\sin(33k\pi)=0$. This removes every power at
that pair for the exact model. It leaves a nonzero fundamental
response at $3+2i$. Other primes, higher powers, the infinite tail,
and instrument error still cost resolution. The [nested filters](bound235.py)
and [ball bounds](bound235.json) charge those costs by the
[earlier projection formula](ANCHOR233.md).

| Prefix | Alice adds $\lvert m\rvert$ | Bob adds $\lvert m\rvert$ | Alice $E_{Ay}$ | Bob $E_{By}$ | Sufficient $\lvert v\rvert$ above |
|---|---:|---:|---:|---:|---:|
| 1 | 93 | 157 | .160 | .198 | .556 |
| 2 | 77 | 74 | .118 | .085 | .288 |
| 3 | 125 | 80 | .094 | .063 | .220 |

Each site gives readings at $\pm4m$ with one common gain in the pair.
The prefixes reuse readings. Exact height and the earlier 10 ppm
relative error convention are assumed. No frequency drift allowance
is made here.

**One bit at a fixed depth.** Both readers measure $y$ on the
smallest estimated $|x|$ row. Alice sends that $y$ sign, breaking a tie
positively. Bob only decides if the gap between his smallest two
absolute $x$ values exceeds $2T_x$ and his estimated $|y|$ exceeds
$T_y$, where $T_i=E_{Ai}+E_{Bi}$. His first condition forces both
readers to choose the same row since its measured absolute value
can move by at most $T_x$ between readers. The second forces their
two $y$ signs to agree after correction. Applied to the triple, a
sufficient guarantee is

$$ |u|>2T_x+2E_{Bx}=.08770,\qquad |v|>E_{Ay}+2E_{By}.$$

In this scalar model with either perfect list individually symmetric,
each side needs some observation of the second coordinate to orient
on the class including reflections. Without Bob's second coordinate,
changing his frame and permuting his first list is invisible. Without
Alice's, reflect the whole catalogue and also reverse Bob. This
argument allows arbitrary messages from the side holding both lists.
It does not preclude using other raw channels or a supplied reference.

### Matching and the cost of missing a row link

For the adaptive rule, build an interval for each coordinate of each
row. Start unmeasured coordinates at $[-4,4]$. Intersect each new
prefix interval with its predecessors. For each possible orientation,
join Alice and Bob rows if both coordinate intervals overlap after
applying that sign to Bob. A frame fits precisely when its graph has
a perfect matching in this independent interval model. Necessity uses
the true pairing. Sufficiency chooses common coordinate values on
each matched edge. A fitted box need not come from a character.

If one frame survives, return it. If neither survives, flag a model
violation. If both survive, [the reader](read235.py) takes one more
angular pair on the selected rank in each list. Try up to three
prefixes there, then the next absolute rank. Row order can differ
between the readers. The matching check never assumes equal ranks
name the same product. The matching protocol exchanges interval
tables. Only the fixed-depth rule has a one-bit communication budget.

### How far from the mirror is far enough?

For true vectors $z_i$ of signed differences, put
$\|z\|_T=\max_j |z_j|/T_j$ with positive $T_j$ and define

$$D=\min_\pi \max_i \|z_i+z_{\pi(i)}\|_T.$$

With one independent estimate per coordinate per reader, the true
frame is always distinguishable from its opposite exactly when
$D>2$, against alternatives with arbitrary in-range coordinates.
For if the opposite fits, each matched sum of reports is bounded
by $T_j$. Restoring the two errors gives a true sum bounded by $2T_j$.
Conversely take an assignment attaining $D\le2$. In coordinate $j$
let $w=z_{ij}+z_{\pi(i)j}$. Starting with the true rows in the direct
frame, shift Alice's row $i$ by $-E_{Aj}w/(2T_j)$ and Bob's row
$\pi(i)$ by $-E_{Bj}w/(2T_j)$. These shifts are admissible and
keep the reports in range by convexity. Their matched sum is $w/2$,
so a second explanation fits. This converse is for rectangular
scalar errors. It does not realize prescribed errors inside an Euler
product or inside a restricted spectrum.

For the triangle let $A=|u|/T_x,\ B=|v|/T_y$. The six assignments
have costs $2\max(A,B)$ twice, $\max(A,B)$ twice, $2A$ and $2B$.
Hence

$$D=\min\{2A,2B,\max(A,B)\}.$$

This [retrospective check](distance235.json) gives 80, 83 and 86
guaranteed cases using the respective individual prefixes, even
before intersection with earlier intervals. At depth three this covers
four more cases than the sufficient one-bit margin. The adaptive reader can
answer on further favorable reports. At depth three the smallest
lower bound above the cutoff exceeds 2.063 and the largest upper
bound below it is under 1.400.

### Results and controls

The [plan](JOINT_PLAN235.md), filters, [producer](panel235.py) and
[decision code](blind235.py) were committed as 86ebbe662. Its hash
selected the new character frequencies and private permutations.
The producer sums over Gaussian integers without extracting local
factors. Angular powers begin at 9000, 9600 and 14400 for the three
separate panels. [Reports](panel235.json) and [predictions](blind235.json)
were sealed as b86dfde19 before [grading](grade235.py). Reproducible
procedural blinding uses a public seed.

| Method, out of 96 | Clean correct | Pressure correct | Guaranteed by fixed-row margin |
|---|---:|---:|---:|
| Either scalar list alone | 0 | 0 | — |
| One bit at prefix 1 | 80 | 79 | 75 |
| One bit at prefix 2 | 83 | 83 | 80 |
| One bit at prefix 3 | 85 | 84 | 82 |
| Adaptive matching | 89 | 88 | — |

Each success must work in both frames. All other entries were
refusals. Pressure moves the two log readings toward one another
by $9.49\cdot10^{-6}$ each, with crossings permitted. Including
the $3\cdot10^{-7}$ lattice log uncertainty still fits the 10 ppm
budget. This is one paired stress trial. For comparison the ungated
first-nonzero midpoint rule made 46 errors on the clean triples.

* **Cost.** After 576 common first-prime pairs, probing the faintest
  row first used 314 additional pairs across both readers, versus
  634 for the strongest. That saves 50.5% of additional probes or
  26.4% of total probes. Under pressure it took 334 versus 654.
  A full three-prefix scan of every row would cost 1,728 extra.
  [Exhaustive retrospective search](audit235.py) among all allowed
  prefix allocations on the successful cases gives 186 additional
  pairs versus 188 actually used. The weak-first rule attained the
  minimum on 87 of 89 successes. The seven refusals consumed 126.
  The minimum is a certificate cost after seeing the measurements,
  not a lower bound for every adaptive sensor.
* **Closed control.** Adding every mirror twin yielded all 96 refusals.
* **Association fault.** Move only Bob's second-prime readings cyclically
  between rows. Both marginal contrast lists stay the same. Now the
  ideal paired rows are $(u,v),(0,-v),(-u,0)$, exactly the reflected
  set. The same 89 clean decisions are all wrong. The pressure control
  gives 89 wrong and seven withheld. A reader restricted to the two
  scalar lists with these faulty associations can be given evidence
  perfectly consistent with the other frame. It needs an independent
  way to check the association.
* **The previous refusal.** [Group 15](retry234.json) now aligned after
  eight additional pairs. Its $y$ list alone suffices at full precision
  in these filters. This is a selected replay, separate from the 96.
* **Transfer.** On 48 further products, correct orientation gave 46
  of 48 signs at $4+i$ and 42 at $5+2i$. The other eight were withheld.
  The earlier additional 9.5 ppm robust criterion retained 81 of 96.
  A stale frame made all 88 issued clean answers wrong. Count each
  downstream question once. The same table is reused across calibrations.

### Reproduce

In this directory use the [Compass launcher](../compass_cpu.sh), a
managed disk-backed TMPDIR, Python with python-flint, NumPy, SciPy
and Matplotlib, and the Lab Lean 4.35.0 pin.

~~~bash
set -e
for step in bound panel blind grade edge audit distance verify figure
do
    bash ../compass_cpu.sh "${step}235.py" --check
done
bash ../compass_cpu.sh -m unittest test_235
~~~

[Tests](test_235.py) compare fresh log ratios with separate finite
Euler factors, solve small matching tasks by brute force, meter actual
log access, check transferred signs on both frames, verify the
association control and enumerate small public subsets.
[FormalGen](verify235.json) verifies 13 [Lean lemmas](Conversation.lean)
and 89 numerical comparisons. The [distance audit](distance235.py)
adds six comparisons. Numerical generation, interval bounds, topology,
the probabilistic argument and identification of the physical model
remain outside those kernel checks.

carrier: catalytic_tape
geometry: product differences as points whose projections are symmetric but whose incidence changes under reflection
tape-native loop: cancel the first split prime, read the selected second pair, intersect intervals and compare assignments
repro: bash ../compass_cpu.sh verify235.py --check
hardware dependency: none
