# Which readings can come from one state?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes

**An observation can rule out a direction without identifying the
rows. Two observations can rule out a direction that each permits,
even when they agree on exactly how to pair the rows.**

In the [previous experiment](JOINT235.md) we broke one link in the
measurement process. We rotated Bob's second column among three
products. All 89 decisions reversed. Both individual lists were
unchanged. A rule that treats the association as certain can therefore
get more certain about an incorrect answer.

In a replay, one new pair of angular readings per product ruled out
the faulty association in all 89 cases. It recovered the exact
assignment in 83 and resolved the direction in 86 by comparing the
remaining assignments with Alice. Projecting Alice's measurements
directly onto Bob's new probe resolved 88. An extra probe and a
stronger check recovered the last direction. This final example
guided the second protocol. It is a development result.

![The three cases where no single row can produce both readings](SUPPORT236.png)

### Why the extra answer matters

Use $s$ for relative orientation, $\pi$ for Bob's assignment of his
second column to his first, and $\lambda$ for the match to Alice.
Let $h=(s,\pi,\lambda)$ and let $w$ be the actual two prime contrasts
of every row, expressed in Alice's frame. Test each new unordered
projection $j$ by allowing its own permutation of readings. Let
$C_j(h,w)$ say those readings fit. For fixed $h$, there are two ways
to ask if both measurements are compatible.

$$
 \underbrace{\exists w\ \bigwedge_j C_j(h,w)}_{\text{one common state}}
 \quad\Longrightarrow\quad
 \underbrace{\bigwedge_j\exists w_j\ C_j(h,w_j)}_{\text{a state for each reading}} .
$$

The reverse implication fails. On the left, the same prime weights
must explain both readings. On the right, the weights can change
within their error bars between tests. Both methods have the same
data, error model, and discrete matches. This isolates what is lost
when we discard the continuous part of an explanation too early.

Zero surviving directions signals inconsistency. Two mean withhold.
One means issue that direction, conditional on the assumed model
and error bounds. This gives no unconditional protection if the
actual instrument has a failure mode outside the hypotheses.

### The last reversed case, by hand

In replay 38 (zero based), a single discrete explanation for the
reversed frame remains after both separate checks. Its two probe
assignments are forced. Use $x$ for the difference of conjugate
weights at $2+i$ and $Y=10^{12}y$ for the scaled difference at
$3+2i$. The common upper bound for one row and two measured lower
bounds in that frame give

$$
\begin{aligned}
 Y &\le -3115390037,\\
 Y-864501850484\,x &\ge 268072105,\\
 Y+27463985491171\,x &\ge -95698046002 .
\end{aligned}
$$

The first probe requires $x\le -0.003913770849\ldots$.
The second requires $x\ge -0.003371056833\ldots$.
There is a gap of 0.000542714. The [Lean contradiction](Association.lean)
uses the integers above. The finite search producing its premises is
separate. The [independent audit](witness236.py) intersects every
pair of boundary lines by Cramer's rule and checks the resulting
vertices with exact rational arithmetic.

### Second registration and fresh test

Before drawing fresh triples, [freeze the following rule](COMMON_PLAN236.md).
Take the first projection selected by the method below, then the
available slope of opposite sign with greatest absolute value. With
one sign left after the first, the second can be skipped. The
[experiment](repeat236.py) evaluates both anyway to compare rules on
identical data. Powers start at 17000 and 17500. One sample draws both
frequency integers as before. The deliberately faint sample fixes
the second integer at 128 so $|y|<.185$ on all rows. No selection on
success. These lists come from synthetic Gaussian characters.

| Correct / 96 | First | Second alone | Same pairing, separate values | Same pairing and values | Withheld at end |
|---|---:|---:|---:|---:|---:|
| Earlier fault, development | 88 | 81 | 88 | 89 | 7 |
| Fresh balanced | 83 | 75 | 85 | 86 | 10 |
| Fresh faint | 48 | 0 | 48 | 49 | 47 |
| Earlier fault, pressure | 86 | 80 | 86 | 86 | 10 |
| Fresh balanced, pressure | 82 | 75 | 84 | 84 | 12 |
| Fresh faint, pressure | 46 | 0 | 46 | 46 | 50 |

Every issued sign in these tests was correct in both conventions.
All true discrete assignments survived. The second probe by itself
settled **zero** fresh faint cases. In combination it settled one
extra case. The [two fresh exclusions](witness236.json) occurred in
balanced 75 and faint 74, with gaps 0.007508713 and 0.001495562.
In all three exclusions the selected settings were 1 and 7
(zero based). The extra gain over separate values disappeared
under the 9.49 ppm stress shift. The table shows a repeatable
failure mode with a small observed effect. It gives no estimate of
how often this occurs in a general spectral population.

Each first projection costs three pairs. Stopping when the first
already decides would use 312, 327 and 432 additional pairs on the
first three rows of the table, respectively, versus 576 for both
throughout. These counts start after gathering Alice's and Bob's
four base pairs each per product. The reported two-probe control
intersects Alice and Bob's boxes before testing projections, so its
first-probe column uses a stronger check than the original assignment
test.

For fixed assignments, intersect each corresponding pair of coordinate
boxes. Each mixed report adds a strip $l_j\le c_j x+y\le h_j$.
Include the $y$ bounds as the strip with $c_0=0$. A common $y$
exists for a given $x$ exactly when every lower bound lies below
every upper bound, or

$$ (c_k-c_j)x\le h_k-l_j\quad\text{for every }j,k. $$

The [solver](common236.py) intersects these half-lines with the
original $x$ interval by exact cross multiplication. It allows real
points between measurement ticks. The [second calculation](test_236.py)
independently checks both signs and all discrete hypothesis masks
on all 192 nominal fresh cases by polygon vertices.

### First registration and forecast of recoverability

The [original plan](LINK_PLAN236.md) asked if Bob can reconstruct his
own links **without seeing Alice**. Alice keeps intact rows. Bob has
two separately permuted lists of measurements for the differences
$x,y$ and six possible bijections. Each of his three second-coordinate
prefixes stays with the same entry. The third list comes directly
from a separate angular pair on each product. It too is shuffled.
Only the two readings inside a pair need share gain. We do not model
a fault that mixes different products inside this third measurement.

We retain the [earlier measurement model](ANCHOR233.md). With exact
height $t$, angular channels $\pm4m$ and $D=(\log Z_- -\log Z_+)/2$,
the scaled response $qD$ at a split prime $p$ has first-order
coefficient

$$ q |p|^{-6}\sin(t\log|p|)\sin(4m\arg p). $$

Set this coefficient near one for $3+2i$, keep the coefficient $c$
for $2+i$, and read $z=y+cx$. [The bound](bound236.py) charges the
two rounding biases, all other primes, higher powers, exterior tail,
10 ppm relative measurement error and final rounding. The eight
settings span slopes from about $-17.67$ to $27.46$. They were
chosen from model responses before sampling. We make no optimality
claim for that menu. Explicit costs and scales are in [the instrument
record](bound236.json).

For each possible bijection project its three interval boxes and
enlarge by the selected instrument error. Two bijections can give
the same unordered list exactly when their intervals can be matched
with three nonempty intersections, allowing endpoints. Necessity
follows by following the common readings. For sufficiency choose
a point in each overlap. Each projected interval is filled because
the linear map acts on a full rectangle, and the three rows are
independent in this **outer box model**. A collision in this model
need not come from actual Euler products.

Score each instrument by how many of the 15 pairs of bijections
cannot collide. Break ties by the worst signed separation then
menu order. A score of 15 certifies a unique association **before**
asking for the next list, provided the model is valid. With the
new readings, keep every compatible assignment. For sign, see if
the survivors match Alice under just one frame. Separately, compare
Alice's projected intervals with Bob's mixed list directly. That
control still uses Bob's two lists in choosing the setting.

| Nominal sample | Size | Guaranteed in advance | Links recovered | Best fixed links | Sign via links | Direct sign | Sign without links or new probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier fault | 96 | 76 | 83 | 79 | 86 | 88 | 0 |
| Fresh balanced in first study | 96 | 71 | 82 | 76 | 83 | 83 | 0 |
| Ordinary | 48 | 34 | 42 | 38 | 48 | 48 | 48 |
| Reconstructed Picard subsets | 220 | 128 | 190 | 170 | 220 | 220 | 220 |

The selected first probe beat every fixed choice on nominal link
recovery, including the smallest-cap setting (73/96 on fresh balanced).
Under pressure the selected probe tied the best fixed setting at
190/220 Picard assignments. The corresponding fresh balanced link
count was 82 versus 76. All advance guarantees held. Trusting shuffled
row positions would have issued 15 wrong directions on the 96 new
balanced triples and left 57 without a fit. [Full scores](grade236.json)
include each fixed choice and both stress conditions.

On Picard the additional measurement improves what we know about
row membership, **without adding a single direction**. The 220 masks
reuse the two branch views of six [numerically reconstructed levels](PICARD230.md).
They sample a Gaussian-integer model related to the
[near-singularity modular billiard](https://arxiv.org/pdf/2507.08788#page=10).
They are dependent combinations. No telescope data or physical
black-hole measurements are involved.

### Why choose the projection after seeing the two lists?

With exact distinct coordinates, the allowed support is contained
in a known finite grid. Each pair of distinct grid points can share
$y+cx$ for at most one finite slope. Avoid finitely many slopes and
the projection identifies every occupied cell. Repeated identical
values leave the labels interchangeable. This is a special case of
the known-support observation in [Fraiman, Moreno and Ransford](https://arxiv.org/abs/2201.07628).
Measurement uncertainty changes the problem to separating sets of
possible reports.

For a fixed $c\ne0$ chosen first, take the rows $(u,0),(0,-cu),(-u,cu)$
with $u\ne0$ small. The two coordinate lists and the mixed list
$\{cu,-cu,0\}$ are all unchanged by reflection. The actual rows
change. This is a counterexample for arbitrary point sets, with
no claim those exact ratios occur in a specific spectral catalogue.

### Reproduction

Read the [source comparison](CONNECTIONS236.md) for the relation
to possibility theory, data association and communication. The first
registration, readings and blind decisions were committed at
8ee56bf5c, 4dfe79b3a and 9585ac002. The second registration and
forecasts were committed at 77595b872 and 625ce33c3. Public deterministic
seeds provide procedural separation. They do not conceal the answers.

From here use a managed disk-backed TMPDIR, Python with python-flint,
NumPy, SciPy, Matplotlib, and the Lab Lean 4.35.0 pin.

~~~bash
set -e
for step in bound panel blind grade repeat confirm witness verify figure
do
    bash ../compass_cpu.sh "${step}236.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_236 test_235 test_234 test_233
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

[FormalGen verification](verify236.json) checks 12 Lean lemmas and 153
numerical comparisons. That scope includes the interval logic and
the integer contradiction above. The enumeration, numerical bounds,
measurement generator and automorphic interpretation rely on separate
code and assumptions. The directory audit applies to the existing
mechanism chain. [Independent tests](test_236.py) also compare all new
second-stage mixed readings to finite Euler factors.

carrier: catalytic_tape
geometry: two unordered coordinates and a third projection of the same three Gaussian products
tape-native loop: shuffle each list independently, keep all compatible assignments, check by new angular readings, restore and grade
repro: bash ../compass_cpu.sh verify236.py --check
hardware dependency: none
